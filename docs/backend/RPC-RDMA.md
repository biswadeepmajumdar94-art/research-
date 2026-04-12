# llama.cpp RPC with RDMA Transport

- [Background](#background)
- [How auto-negotiation works](#how-auto-negotiation-works)
- [OS](#os)
- [Hardware](#hardware)
- [Performance](#performance)
- [Building](#building)
- [Usage](#usage)
- [Environment variables](#environment-variables)
- [Troubleshooting](#troubleshooting)

## Background

The RPC backend enables distributed inference by offloading computation to
remote hosts over TCP. TCP works well in most setups, but the kernel
send/recv path adds per-message overhead that is especially visible on
token generation, where every token is a full round-trip between nodes.

RDMA (Remote Direct Memory Access) bypasses the kernel network stack and
lets NICs read and write registered memory directly. RoCEv2 (RDMA over
Converged Ethernet v2) brings RDMA to standard Ethernet with commodity NICs
from Mellanox/NVIDIA, Broadcom, and others.

On Linux, RDMA support is compiled into the RPC backend automatically when
`libibverbs` is available at build time (see [Building](#building)). At
runtime the transport is auto-negotiated during the existing HELLO
handshake: if both sides can probe an RDMA device, the connection upgrades
to RDMA transparently; otherwise it stays on TCP. No URI scheme, no CLI
flag, and — in normal operation — no environment variables.

## How auto-negotiation works

The upgrade is invisible from the user's perspective, but worth
understanding when debugging a setup:

1. Client opens a TCP connection to the server as usual.
2. Before sending `RPC_CMD_HELLO`, each side runs `rdma_probe()`: open an
   RDMA device, create a QP in RESET state, register send/receive buffers,
   and advertise the local QPN, PSN and GID as a 24-byte `rdma_caps` blob
   in the HELLO message.
3. Device selection is zero-config. `rdma_probe()` calls `getsockname()` on
   the TCP socket, projects the local address into a 16-byte RoCE GID
   shape (`::ffff:a.b.c.d` for IPv4; the address as-is for IPv6), walks
   every device via `ibv_get_device_list()`, and compares each GID table
   entry (from `ibv_query_gid_ex()`) against that target. **RoCEv2 is
   preferred over v1** so L3-routable deployments work out of the box; v1
   is used only if no v2 match exists, with a warning.
4. Once each side receives the peer's `rdma_caps`, it runs `rdma_activate()`:
   transition the QP `INIT → RTR → RTS`, pre-post the receive ring, and
   swap `fn_send`/`fn_recv` on the socket to the RDMA implementations.
5. All subsequent RPC traffic goes over RDMA. The TCP socket stays open
   and is used only for disconnect detection.

Any failure along the way (no device, no matching GID, HELLO says the
peer isn't RDMA-capable, `rdma_activate` fails) silently leaves the
connection on TCP.

## OS

| OS      | Status    | Notes                                               |
| ------- | --------- | --------------------------------------------------- |
| Linux   | Supported | Requires `rdma-core` / `libibverbs-dev`             |
| Windows | N/A       | RDMA code not compiled; TCP-only RPC works normally |
| macOS   | N/A       | RDMA code not compiled; TCP-only RPC works normally |

## Hardware

RDMA transport requires RoCEv2-capable NICs on both nodes. Tested:

| NIC                                    | Link speed | Status    |
| -------------------------------------- | ---------- | --------- |
| Mellanox ConnectX-4 Lx (MT27710) 25GbE | 25 Gbps    | Supported |
| Mellanox ConnectX-6 Lx (MT2894) 25GbE  | 25 Gbps    | Supported |

Other RoCEv2-capable NICs (ConnectX-5/7, Broadcom NetXtreme-E, etc.) should
work but are untested. Mixed NIC generations across nodes are fine — the
HELLO exchange only cares about QPN/PSN/GID.

## Performance

Two-node cluster: AMD Radeon 8060S (gfx1151) iGPUs, ConnectX-4 Lx /
ConnectX-6 Lx 25GbE, RoCEv2. Model: Qwen3-Coder-Next 80B Q8_K_XL, layer
split (`-sm layer -ts 1/1`) across both nodes, ROCm backend.

| Metric                     | TCP    | RDMA   | Improvement |
| -------------------------- | ------ | ------ | ----------- |
| Prompt processing (pp2048) | 651.48 | 678.42 | **+4.1%**   |
| Token generation (tg256)   | 30.19  | 32.16  | **+6.5%**   |

Token generation benefits most because each token is a full round-trip.
The exact delta depends on hardware, model size, split configuration, and
how compute-bound the workload is — on heavily compute-bound clusters the
network is no longer the bottleneck and RDMA provides mostly CPU-side
headroom rather than a top-line t/s improvement.

## Building

On Linux, RDMA is enabled automatically when `libibverbs` is found at
CMake configure time. Install the headers first:

```bash
# Debian / Ubuntu
sudo apt install libibverbs-dev rdma-core

# Fedora / RHEL
sudo dnf install libibverbs-devel rdma-core-devel
```

Then configure the RPC backend as usual — no extra flag is needed:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_RPC=ON
cmake --build build --target rpc-server llama-bench -j$(nproc)
```

CMake logs the decision during configuration:

```
-- Using RPC backend
--   RDMA transport enabled (auto-detected)
```

or, if `libibverbs` is missing:

```
--   RDMA transport disabled
```

### Controlling the option explicitly

| Flag                  | Effect                                                                                                      |
| --------------------- | ----------------------------------------------------------------------------------------------------------- |
| *(none)*              | Enabled if `libibverbs` is found, otherwise disabled. Default on Linux.                                     |
| `-DGGML_RPC_RDMA=ON`  | Force enable. `libibverbs` becomes a `REQUIRED` dependency — CMake fails if it's missing (useful in CI).    |
| `-DGGML_RPC_RDMA=OFF` | Force disable even when `libibverbs` is present. Produces a TCP-only binary with no RDMA code or linkage.   |

On Windows and macOS, `GGML_RPC_RDMA` is forced off — the option has no
effect and no RDMA code is compiled.

## Usage

Start the server on the worker node:

```bash
bin/rpc-server -H 0.0.0.0 -p 50052 -c
```

Run an RPC-enabled client on the driver node:

```bash
bin/llama-bench --rpc <server>:50052 -m model.gguf -p 2048 -n 256
```

No env vars are required on either side. If both nodes have a
RoCEv2-capable device whose GID table contains an entry for the local TCP
address, the connection upgrades to RDMA during HELLO. The server log
confirms the upgrade on each side:

```
RDMA probed:   dev=mlx5_0 gid=5 RoCEv2 qpn=328 inline=316
RDMA activated: qpn=328->488 mtu=1024 rx_depth=24
```

When RDMA is not available (no hardware, peer built without `libibverbs`
support, or `rdma_probe` can't match any GID), the connection silently
stays on TCP — no user action required.

## Environment variables

These are debug overrides; in normal operation they are unset.

| Variable        | Effect                                                                                                                                                    |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GGML_RDMA_DEV` | Restrict `rdma_probe` to the named device (e.g. `mlx5_0`). Set to `disabled` to force TCP even when RDMA would succeed.                                    |
| `GGML_RDMA_GID` | Pin the GID table index, skipping the IPv4/v6 scan. Use when multiple GIDs match the same address (e.g. both a v1 and a v2 entry) and you want to pick.    |

Set them only when the auto-detect path can't resolve your topology — most
often when a Linux bridge puts the bridge IP on an interface whose GID
table doesn't mirror it into the expected slot.

## Troubleshooting

### Confirm the RDMA stack is available

```bash
ibv_devices    # list RDMA devices (names used by the verbs API)
ibv_devinfo    # port state, link layer, active_mtu
```

Both nodes should show at least one device, and the relevant port should
report `PORT_ACTIVE` and `Ethernet` link layer.

### Inspect the GID table

```bash
DEV=$(ibv_devices | awk 'NR>2 {print $1; exit}')
for i in /sys/class/infiniband/$DEV/ports/1/gids/*; do
  idx=$(basename "$i")
  gid=$(cat "$i")
  type=$(cat "${i%/*}/gid_attrs/types/$idx" 2>/dev/null)
  [[ "$gid" != 0000:* ]] && echo "GID $idx: $gid ($type)"
done
```

For zero-config operation you need at least one entry whose value matches
your TCP interface address, expressed as `::ffff:a.b.c.d` for IPv4.
`rdma_probe` will prefer a `RoCE v2` entry if both `RoCE v1` and `RoCE v2`
map to the same address.

### RDMA not activating

- Check that `libibverbs` is actually loaded by the binary:
  `ldd bin/rpc-server | grep ibverbs`. If it isn't, the build was
  configured without `libibverbs` — install `libibverbs-dev` /
  `rdma-core` and reconfigure, or pass `-DGGML_RPC_RDMA=ON` to turn the
  missing dependency into a hard CMake error instead of a silent skip.
- Verify the chosen port is up: `ibv_devinfo | grep -E 'port|state|link_layer'`.
- If the NIC is bridged into a Linux bridge, the bridge IP may not appear
  in the expected GID slot. Set `GGML_RDMA_DEV` / `GGML_RDMA_GID` to pin
  the device and index manually.
- Enable debug logging with `GGML_RPC_DEBUG=1` to see probe/activate
  messages from both sides.
- If the probe log shows `RoCEv1` and you expected `RoCEv2`, verify the
  NIC firmware and kernel driver advertise a RoCEv2 GID for your address —
  some drivers need `options ib_core ...` or per-port sysfs toggles.
