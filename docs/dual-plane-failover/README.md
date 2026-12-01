# Dual-plane RoCE failover on ConnectX-8: native NCCL and OCCL-NET

This folder documents failover testing on a 2-server NVIDIA B300 / ConnectX-8 RoCE testbed with an emulated dual-plane fabric. It covers:

- native NCCL 2.30.7 software port failover;
- an analysis of the OCCL-NET plugin (this repository);
- the fixes and health-probe features developed in this fork.

Server and switch names are anonymized throughout:
- **Servers:** server A and server B, each with 8x B300 and 8x ConnectX-8. Each 800G port is split 2x400G, giving 16 RoCEv2 ports (`ib0..ib15`).
- **Leaves:** server A connects to leaf A1 and leaf A2, server B to leaf B1 and leaf B2, four NICs per leaf, behind 2 spines (Arista 7060X6, EOS 4.36).
- **Planes:** the fabric is 2 rails x 1 plane. A dual-plane design is emulated with the even ports as plane A and the odd ports as plane B.

## Contents

| Document | What it covers |
|---|---|
| [native-nccl/README.md](native-nccl/README.md) | Motivation, server facts, solution options, decisions, detection model, test plan, and the 2026-12-01 update (ConnectX-8 timer floor, spanning tree, OCCL-NET results) |
| [native-nccl/baseline.md](native-nccl/baseline.md) | Healthy-fabric baseline and the test harness |
| [native-nccl/acl-blackhole-tests.md](native-nccl/acl-blackhole-tests.md) | NCCL software failover under an ACL black hole: timeout sweep, root causes, recovery issues, guidance |
| [native-nccl/port-down-tests.md](native-nccl/port-down-tests.md) | Switch port-down (link-down) tests |
| [native-nccl/port-down-all-odd-repeat.md](native-nccl/port-down-all-odd-repeat.md) | Repeat of the all-odd-ports port-down case |
| [native-nccl/working-notes/test-plan-and-log.md](native-nccl/working-notes/test-plan-and-log.md) | The original working plan and run log (FW query, HW multiplane options, every run) |
| [native-nccl/working-notes/acl-test-report.md](native-nccl/working-notes/acl-test-report.md) | Early ACL test report, including questions for the switch vendor |
| [occl-net/overview.md](occl-net/overview.md) | OCCL-NET: what it solves, how it works (failover, Full NIC Backup, congestion-aware steering), benefits, gaps, RCCL compatibility, our PRs |
| [occl-net/test-log.md](occl-net/test-log.md) | Full OCCL-NET test log: install, results, source analysis, fixes and the health-probe runs |
| [occl-net/health-probe-design.md](occl-net/health-probe-design.md) | Design of the health probes (#5) and follow-ups A (#7), B (#8), C (#9), with the timing model |

## Key results

All at the default `NCCL_IB_TIMEOUT/RETRY_CNT` 20/7, fault held 60 s on server A:

| Fault | Native NCCL 2.30.7 (stall from the switch command) | OCCL-NET 1.1.4 + #1/#2 (lost from the fault onset) | **OCCL-NET + #1, #2, #5, #7, #8, #9** (lost from the fault onset) |
|---|---|---|---|
| ACL black hole, 1 port | >200 s | 203 s | **1.1 s** |
| ACL black hole, 8 odd ports | >200 s | 189 s | **0.9 s** |
| Link down, 1 port | ~200 s | 210 s | **0.5 s** |
| Link down, 8 odd ports | ~200 s or a hang | 207 s | **0.4 s** |

- The last column uses `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE=1`, a 200 ms probe interval and `NCCL_IB_RESILIENCY_PORT_FAILOVER_PROBE_DELAY=200`. Fail-back takes 1 s after an ACL is removed and 3.4 s after a link-up.
- Healthy bus bandwidth: 584 GB/s with native NCCL, about 600 GB/s with OCCL-NET.
- For the 8-port faults, OCCL-NET numbers are given from the last port's onset, because the switch applies the change one interface at a time.

Two platform findings apply to any RoCE stack on this hardware:
- **ConnectX-8 retry timer.** Each RC retry takes 7.17 µs × 2^max(timeout, 16): at least about 0.47 s for any timeout ≤ 16, and 60 s per QP at 20/7.
- **Spanning tree on the leaf server ports.** MSTP held non-edge access ports in discarding for 20 s after every link-up. Fix: `spanning-tree portfast` + `spanning-tree bpduguard enable` on server-facing ports.

## Pull requests in this fork

| PR | Change |
|---|---|
| [#1](https://github.com/zhenggen-xu/occl-net/pull/1) | Re-resolve the RoCE GID index before the QP rejoin RTR |
| [#2](https://github.com/zhenggen-xu/occl-net/pull/2) | `OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS` and a link-up settle gate |
| [#5](https://github.com/zhenggen-xu/occl-net/pull/5) | Health probes for timeout-independent failure detection |
| [#7](https://github.com/zhenggen-xu/occl-net/pull/7) | Apply a health-probe DOWN before posting, not only on test |
| [#8](https://github.com/zhenggen-xu/occl-net/pull/8) | Share each side's path view through the health probes |
| [#9](https://github.com/zhenggen-xu/occl-net/pull/9) | Count health probes past a deadline as failed |

All of them are merged into the `test` branch, which is the code that was tested on hardware.
