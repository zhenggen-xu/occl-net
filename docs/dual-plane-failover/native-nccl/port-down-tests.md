# CX-8 dual-plane failover: switch port-down tests

Part 4 of the series (see [README.md](README.md) for the plan and [acl-blackhole-tests.md](acl-blackhole-tests.md) for the black-hole tests). Here the fault is a real **link down**: `shutdown` of the host-facing Arista port(s). The expectation was that a link event would let NCCL fail over faster than the retry timers. Runs use `NCCL_IB_TIMEOUT/RETRY_CNT` of **16/7** and **20/7 (default)**, on a **single port** and on **all odd ports**, with the fault on the server A side and on the server B side.

## 1. Setup

| Item | Value |
|---|---|
| Hosts | `server A` (rank 0), `server B` (rank 1); 8x B300, 16x CX-8 400G ports each |
| Software | CUDA 13.0, driver 580.159.04, NCCL 2.30.7 (`LD_PRELOAD`) |
| Workload | 16-GPU bf16 allreduce loop, 256 MiB, 2 s busbw samples with UTC timestamps; healthy ~580 GB/s |
| NCCL env | Base env from the baseline page, plus `NCCL_IB_RESILIENCY_PORT_FAILOVER=1 NCCL_IB_RESILIENCY_PORT_RECOVERY=0 NCCL_DEBUG=WARN NCCL_IB_QPS_PER_CONNECTION=4`, `NCCL_IB_TIMEOUT/RETRY_CNT` = 16/7 or 20/7, RoCEv2 GID selected by `NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET` |
| Faulted ports | Single port: `Et5/5` on `leaf A1` (server A ib1) or `leaf B1` (server B ib1). All odd ports: `Et5/5,6/5,7/5,8/5` on both leaves of the host (8 ports) |

Fault injection (on the leaf, job running; ~40 s after start the ports go down, ~40 s later they come back):

```
configure
interface Ethernet5/5          ! or Ethernet5/5,6/5,7/5,8/5
   shutdown
...
interface Ethernet5/5
   no shutdown
```

Recovery is **off** (`PORT_RECOVERY=0`) in all runs, so there is no fail-back after the ports return; the point is detection and degraded operation. Each run started only after both hosts were verified clean (no leftover processes, GPU apps or `/dev/shm/nccl-*` files, `ib*` up, all switch ports `connected`).

## 2. Results

"Stall" = shutdown to the first sample back at >= 80% of the post-failover rate. "First failover" = first `Device 1 marked as failed` in the NCCL log. "Port event" = first local `port error(10)` async event on the faulted host.

| Fault | Timeout / retry | Port event | First failover | Stall | After failover | Outcome |
|---|---|---|---|---|---|---|
| Server A ib1 | 16 / 7 | +2 s | +6 s | ~17 s | ~538 GB/s (-7%) | OK |
| Server B ib1 | 16 / 7 | +2 s | +6 s | ~16 s | ~539 GB/s (-7%) | OK |
| Server A all odd | 16 / 7 | +2 s | +6 s | ~25 s | ~502 GB/s (-14%) | **aborted** (`cudaErrorContained`, ~87 s after the fault) |
| Server B all odd | 16 / 7 | +2 s | +6 s | ~20 s | ~504 GB/s (-14%) | OK |
| Server A ib1 | 20 / 7 | +2 s | +67 s | ~200 s | not measured | completed |
| Server B ib1 | 20 / 7 | +2 s | +69 s | ~200 s | not measured | **job failed** (`ncclRemoteError`, ~+200 s) |
| Server A all odd | 20 / 7 | +2 s | +69 s | >200 s | n/a | **hung**: only 277 of 512 communicators flagged by +133 s; killed by the 600 s timeout |
| Server B all odd | 20 / 7 | +2 s | +68 s | ~200 s | not measured | completed |

Failover waves for 20/7: first at ~+67-69 s, a second at ~+133-138 s, completion at ~+200 s (the same multi-stage pattern as in the ACL tests). For 16/7 the failed-device marking spans ~+6 s to +10-18 s.

## 3. Findings

1. **Link-down is not faster than the ACL black hole.** The faulted host's NIC raises a `port error(10)` event within ~2 s, but NCCL logs it as "non-fatal async event" (followed by "GID table changed") and does not act on it. NCCL's failover is driven only by QP completion errors, so it still waits for the retry timers. Stalls with 16/7 (16-25 s) are in line with the ACL results (~19 s all-odd).
2. **The remote side is symmetric.** The faulted host sees the local port event; the peer sees no event at all (its link and leaf port stay up) and detects the failure through retry exhaustion alone, at the same ~+6 s with 16/7. Results are the same with the fault on server A or server B, so for NCCL it does not matter which side loses the link: each side fails over on its own errors.
3. **The default 20/7 is not usable.** First failover at ~+68 s and a stall of ~200 s; one of four runs hung and one failed with `ncclRemoteError`. A 10-minute PyTorch/NCCL watchdog would not trigger, but anything tighter (job scheduler health checks, application timeouts) would.
4. **16/7 keeps the stall to 16-25 s** and leaves ~93% (one port) or ~86% (all odd ports) of the throughput, the same as the ACL case.
5. **One abort with recovery off.** The server A all-odd 16/7 run aborted with `cudaErrorContained` ("Invalid access of peer GPU memory over nvlink") about 87 s after the fault, while the links were still down. The earlier ACL runs with recovery off were clean (3/3), so this was unexpected. It is not root-caused; the repeat runs on the next page check whether it recurs.
6. **Update 2026-12-01: the link-up side is slowed by spanning tree.** After `no shutdown`, the leaf kept the server port in discarding for 20.3 s (MSTP, non-edge access port). It is now fixed and saved with `spanning-tree portfast` + `bpduguard` on all server ports (README, section 10).

## 4. Practical notes

- With all ports of a leaf set going down, the CLI session took much longer to return (98 s in one run, 9 min in another) even though the port event reached the host within ~2 s; the timeline above is aligned to the time the command was issued, not to when the CLI returned.
- With recovery off, the job stays on the sibling ports after the links come back; restart at a checkpoint to restore full bandwidth.
- Use `NCCL_DEBUG=WARN`. Do not leave switch ports shut: `no shutdown` was run after every test, and the test changes were never saved. (The spanning-tree edge-port fix of 2026-12-01 is the one saved change.)
- The +6 s (16/7) and +67 s (20/7) first failovers match the measured CX-8 retry timer: the port event at +2 s, then 8 tries × 0.47 s or × 7.5 s (README, section 10).

## 5. Recommendation

Same as the ACL page: `NCCL_IB_RESILIENCY_PORT_FAILOVER=1 NCCL_IB_RESILIENCY_PORT_RECOVERY=0 NCCL_IB_TIMEOUT=16 NCCL_IB_RETRY_CNT=4..7`. Do not rely on link events for fast failover: NCCL ignores them, so the retry timers are what bound the stall for both link-down and black-hole faults. Update 2026-12-01: OCCL-NET with our health-probe PRs acts on the port event on both sides and loses 0.4-0.5 s of traffic per link-down at the default 20/7 (README, section 10).
