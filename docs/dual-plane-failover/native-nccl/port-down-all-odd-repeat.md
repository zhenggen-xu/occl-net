# All-odd port-down repeat (16/7)

Test T9. In the [port-down tests](port-down-tests.md), the all-odd shutdown at 16/7 with the fault on
Server A aborted with `cudaErrorContained` about 87 s after the fault. This page repeats that case
to see whether the abort recurs.

## Setup

Same as the port-down page: 2 nodes x 8 B300, NCCL 2.30.7, `all_reduce` busbw loop, 4 QPs per connection.

```
NCCL_IB_RESILIENCY_PORT_FAILOVER=1
NCCL_IB_RESILIENCY_PORT_RECOVERY=0
NCCL_IB_TIMEOUT=16
NCCL_IB_RETRY_CNT=7
NCCL_DEBUG=WARN
```

Fault: `shutdown` on all odd ports (`Et*/5`) of the two leaves serving the faulted host, held for the rest
of the run (~110 s), then `no shutdown`. Hosts and ports were verified clean before every run
(no stale processes, no `/dev/shm/nccl-*`, all links up).

## Results

| Run | Faulted side | Fault (UTC) | First failover | Stall | busbw before | busbw after | Outcome |
|---|---|---|---|---|---|---|---|
| 1 | Server A | 05:11:22 | +5.8 s | 24.5 s | 585 GB/s | 504 GB/s (-14%) | **Aborted** `cudaErrorContained` at +87 s |
| 2 | Server A | 05:15:39 | +5.7 s | 28.6 s | 584 GB/s | 503 GB/s (-14%) | **Aborted** `cudaErrorContained` at +86 s |
| 3 | Server A | 05:19:58 | +5.6 s | 20.2 s | 582 GB/s | 503 GB/s (-14%) | OK (rc=0) |
| 4 | Server B | 05:24:09 | +5.6 s | 24.4 s | 579 GB/s | 504 GB/s (-13%) | OK (rc=0) |
| 5 | Server B | 05:28:21 | +5.8 s | 24.5 s | 582 GB/s | 504 GB/s (-13%) | OK (rc=0) |

Including the earlier run (server A, 01:00 UTC, aborted), the fault on server A aborted 3 of 4 times; the fault on
Server B aborted 0 of 3 (with the earlier server B run).

## Findings

- Failover itself is repeatable: first failover at ~+6 s, 1024 "marked as failed" lines per run
  (both ranks), stall 20-29 s, and a stable ~503 GB/s afterwards on the surviving even ports.
- The abort recurs, and only when the faulted host is server A. It fires at a very consistent
  +86-87 s after the fault, long after failover completed, while the links are still down.
- The host kernel log shows NVLink errors at the exact abort second on server A only:

  ```
  NVRM: Xid ... 145, RLW_RXPIPE Nonfatal XC0 ... Link 13
  NVRM: Xid ... 137, RLW_RXPIPE interrupt hit on link 13 ...: PRIV Error
  NVRM: Xid ... 94,  Contained: SM (0x1). RST: No, D-RST: No
  ```

  Xid 94/137/145 bursts on server A line up with every abort (22:58, 23:50, 01:00, 05:12:50, 05:17:06 UTC; the
  same Xid signature also appears on 19:13 and 22:58 on both hosts during earlier recovery-on and
  hang/kill runs). Server B has no Xids after 22:58 UTC.
- So the abort is a GPU/NVLink-side contained error (Xid 94 on SM), not an NCCL or IB timeout.
  It is not caused by the failover logic alone: runs 3-5 failover identically and survive.
  What differs on server A is not yet known (candidates: NVLink/NVSwitch error state on that node, a
  GPU-side access to memory of a peer after a QP error, or a timing race at the ~86 s mark).

## Recommendation / follow-ups

- Do not treat "failover succeeded" as "job survives" for the all-odd case on server A; plan for a
  checkpoint restart after a plane failure.
- Raise with NVIDIA: Xid 145/137 (RLW_RXPIPE, NVLink links 3/12/13) followed by Xid 94 on server A,
  ~86 s after losing all odd ports, with NCCL 2.30.7 and driver 580.159.04.
- Check NVLink/NVSwitch health on server A (`nvidia-smi nvlink -s`, `dcgmi diag`) and compare with server B.
- Try the same test with `NCCL_P2P_DISABLE`-style isolation or fewer ranks to see whether NVLink traffic is
  involved, and on a third node if available.

## Update 2026-12-01

- **Timing.** The first failover at +5.6-5.8 s is the port event (+~2 s) plus 8 tries × 0.47 s (16/7 on CX-8, measured; README, section 10). The stall values start at the switch command and include the rollout of the 8 shutdowns, about 0.5-1 s per interface.
- **Fabric fix.** The ports now carry `spanning-tree portfast` + `bpduguard` (saved), so after `no shutdown` they forward at once instead of 20.3 s later.
