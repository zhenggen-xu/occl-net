# CX-8 dual-plane failover: baseline tests

Part 2 of the series (see [README.md](README.md) for motivation and the test plan). This page records the healthy-fabric baseline that every failover test is compared against (test T0), and the exact setup used to run it.

## 1. Setup

| Item | Value |
|---|---|
| Hosts | `server A` (rank 0), `server B` (rank 1); 8x B300 each, 16 GPUs total |
| Fabric | Arista leaf/spine, 2 rails, 1 plane; 16x CX-8 400G ports per host (`ib0..ib15`) |
| Software | torch 2.13.0+cu130, CUDA 13.0, driver 580.159.04; NCCL 2.29.7 loaded by the venv (torch reports 2.28.9 as its build-time version) or 2.30.7 (via `LD_PRELOAD`) |
| Launcher | `torchrun --nnodes 2 --nproc-per-node 8`, one process per GPU, `dist.all_reduce`, bf16 |

Base NCCL environment on both nodes:

```
NCCL_SOCKET_IFNAME=bond0
NCCL_IB_HCA="=ib0,ib1,...,ib15"          # CX-8 RoCE ports; excludes the down CX-7 ib16-19
NCCL_IB_GID_INDEX=3                       # RoCEv2 IPv4-mapped GID
NCCL_IB_TC=106                            # lossless traffic class (DSCP 26)
NCCL_IB_QPS_PER_CONNECTION=4              # ~+20% busbw on this RoCE fabric (better ECMP spread)
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET   # WARN for the failover timing tests
```

NCCL 2.30.7 was installed side by side (`pip install --no-deps --target`, newest on the internal index) so the venv is untouched. To use it: `LD_PRELOAD=<dir>/nvidia/nccl/lib/libnccl.so.2`; the log must print `NCCL version 2.30.7+cuda13.3`.

## 2. Size sweep (all_reduce, 16 GPUs, busbw)

| Size | busbw (GB/s), NCCL 2.29.7 |
|---|---|
| 1 MiB | 24.2 |
| 64 MiB | 310.3 |
| 512 MiB | 733.1 |
| 1 GiB | 810.0 |
| 4 GiB | 871.2 |
| 8 GiB | 875.4 |

NCCL 2.30.7 (same test): 797.6 GB/s at 1 GiB and 875.3 GB/s at 8 GiB, so no regression from the newer NCCL used for the failover feature.

## 3. Timestamped loop used by the failover tests

The failover tests run a continuous allreduce loop so that stall and recovery are visible in time:

- 256 MiB bf16 tensor per GPU, `dist.all_reduce` + `cuda.synchronize` in a loop for 110-240 s.
- Rank 0 prints one line every 2 s with iterations and busbw, and a wrapper prefixes each log line with a UTC timestamp (millisecond resolution), so switch commands can be aligned to throughput.
- `busbw = size / time * 2 * (n-1) / n` with n = 16.

| Configuration | Healthy loop busbw |
|---|---|
| `NCCL_IB_QPS_PER_CONNECTION=4` | ~580-585 GB/s |
| `NCCL_IB_QPS_PER_CONNECTION=1` | ~595-603 GB/s |

QP count barely matters for failover detection time (see the ACL page), so 4 QPs stays the default.

## 4. Notes for reproducing

- **Log level:** use `NCCL_DEBUG=WARN` for timing tests. `INFO` produces 250k+ lines during a failover and may perturb timing.
- **GID index shift:** after port flaps, the RoCEv2 IPv4 GID of a port can move (we saw `ib1` go from index 3 to 4). A fixed `NCCL_IB_GID_INDEX=3` then fails at connect with `ibv_modify_qp failed with 61`. Workaround used by the tests: unset it and set `NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET`. Restoring the original index needs root.
- **`/dev/shm` hygiene:** `/dev/shm` is 512M and killed jobs leak `nccl-*` files, which later cause "No space left on device". Delete the leftovers before every run.
- **Clean-state check before each run:** no leftover torchrun/python processes, no GPU compute apps, no `nccl-*` files in `/dev/shm`, all `ib*` operstate up and switch ports `connected`. Other tenants' jobs on the same hosts invalidate results (we discarded runs that overlapped a foreign benchmark).
- **Detection-time formula** used throughout: `4.096 us x 2^IB_TIMEOUT x (RETRY_CNT + 1)`; defaults 20 and 7 give ~34 s. Update 2026-12-01: measured on CX-8, a try takes `7.17 us x 2^max(IB_TIMEOUT, 16)` (at least 0.47 s), so 20/7 = 60 s per QP. See the README, section 10.
- **OCCL-NET** (update 2026-12-01): with the OCCL-NET plugin and Full NIC Backup, the healthy loop busbw is about 600 GB/s (+3%). See the README, section 10.
