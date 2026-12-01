# RoCE ACL blackhole / NCCL port-failover test report (2026-11-19)

## 1. Environment
| Item | Value |
|---|---|
| Hosts | Server A, server B (2 nodes, 8 GPUs each, 16 GPUs total) |
| GPU | NVIDIA B300 SXM6, driver 580.159.04, CUDA 13.0 (torch 2.13.0+cu130) |
| NIC | 16x ConnectX-8 400G ports per host (ib0..ib15), FW 40.48.1000, OFED-internal-26.01-1.0.0 |
| OS / kernel | Azure Linux 3.0, 6.6.143.1-1.azl3 |
| NCCL | 2.30.7 (LD_PRELOAD; torch bundles 2.28.9) |
| Switches | Arista DCS-7060X6-64PE-F, EOS 4.36.1F. Leaves A1 (ib0-7) and A2 (ib8-15) for server A; `leaf B1/B2` for server B |
| Port config | host ports `Ethernet5/1,5/5,6/1,6/5,7/1,7/5,8/1,8/5` (and same on leaf A2), 400g-4, mtu 9100, L2 `switchport access vlan 100`, `qos trust dscp`, `service-profile ai-scheduler`, ECN on uc-tx-queue 3 |
| Mapping (LLDP) | ibEven = `Et*/1`, ibOdd = `Et*/5`; both ports of a NIC on the same leaf. Fabric is 2 rails, 1 plane (not HW multiplane) |

## 2. Workload
- torchrun, 2 nodes x 8 procs, bf16 `all_reduce` loop, 256 MiB, 16 GPUs. Healthy ~580 GB/s busbw. busbw printed every 2 s with UTC timestamps.
- NCCL: `NCCL_IB_HCA` = all 16 ports, `NCCL_IB_TC=106`, `NCCL_IB_QPS_PER_CONNECTION=4`, RoCEv2 IPv4 GID.
- NCCL software port failover: `NCCL_IB_RESILIENCY_PORT_FAILOVER=1`, `NCCL_IB_RESILIENCY_PORT_RECOVERY=0|1`, `NCCL_IB_TIMEOUT` / `NCCL_IB_RETRY_CNT` varied.

### 2a. Full NCCL settings used
Base (all runs):
```
NCCL_IB_HCA="=ib0,ib1,...,ib15"   NCCL_IB_TC=106   NCCL_IB_QPS_PER_CONNECTION=4
NCCL_IB_GID_INDEX=3 (or unset + NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET after GID shift)
NCCL_SOCKET_IFNAME=bond0   NCCL_DEBUG=WARN (INFO only for debug runs)
NCCL_IB_RESILIENCY_PORT_FAILOVER=1
NCCL_IB_RESILIENCY_PORT_RECOVERY=0|1
NCCL_IB_TIMEOUT=<T>  NCCL_IB_RETRY_CNT=<R>      # swept, see tables
```
Recovery-on runs only: `NCCL_IB_RESILIENCY_PORT_RECOVERY_ALIVE_MSG_BATCH_SIZE=10` and `NCCL_IB_RESILIENCY_PORT_RECOVERY_ATTEMPTS_MAX=100`.
NCCL defaults for reference: `NCCL_IB_TIMEOUT=20`, `NCCL_IB_RETRY_CNT=7`, recovery batch size 5, attempts max 5 (2.30.7), alive-msg timeout 4000 ms, ack timeout 5000 ms, probe delay 10 ms.
RC retry detection time = 4.096 us x 2^T x (R+1).

## 3. Fault injection (what the switch did)
Over SSH, with traffic running, on the leaf host-facing port(s):
```
ip access-list BH-ROCE
   10 deny udp any any eq 4791
   20 permit ip any any
interface Ethernet5/5            ! all-odd test: Ethernet5/5,6/5,7/5,8/5 on BOTH leaf A1 and leaf A2
   ip access-group BH-ROCE in
   ip access-group BH-ROCE out
```
Removed with `no ip access-group ... in/out` and `no ip access-list BH-ROCE`. The link stays up (no LOS), so the host sees a black hole: RoCEv2 packets are dropped in both directions, so QPs hit `IBV_WC_RETRY_EXC_ERR`. Config was never saved. A port `shutdown` was also tested once (first test).

## 4. Results
Single port (server A ib1, Et5/5), 16/4, 4 QPs: stall ~7-11 s, then ~531 GB/s (-7%).

All odd ports of server A (8 ports, both leaves), ACL held 40-50 s:

| IB_TIMEOUT/RETRY | Recovery | Stall | Degraded busbw | Outcome |
|---|---|---|---|---|
| 16/4 | off | ~12 s | ~504 GB/s (-14%) | stable, no fail-back |
| 16/7 | off | ~19 s | ~504 | stable, no fail-back |
| 16/4 | on | ~10 s | ~500 | fail-back to ~548 ~7 s after ACL removed |
| 18/4 | on | ~40 s | ~500 | fail-back; CUDA abort ~46 s later |
| 17/4, 16/7 | on | none | - | job hung, never resumed |

### Timing vs NCCL timeout settings (single port, ACL, 4 QPs unless noted)
| IB_TIMEOUT / RETRY | Theory (4.096us x 2^T x (R+1)) | Observed stall until traffic resumes |
|---|---|---|
| 14 / 7 | 0.5 s | ~7-9 s (1 QP: ~17 s) |
| 16 / 4 | 1.3 s | ~7-14 s (1 QP: ~12 s; all-odd: ~10-12 s) |
| 16 / 7 | 2.1 s | all-odd: ~19 s |
| 17 / 4 | 2.7 s | all-odd: hung (recovery on) |
| 18 / 4 | 5.4 s | all-odd: ~40 s |
| 18 / 7 | 8.6 s | ~48-51 s |
| **20 / 7 (NCCL default)** | **34 s** | **>200 s: no failover while the ACL was held 200 s; stalled until ACL removal** |

The NCCL default is not practical for failover: detection alone is ~34 s per QP (60 s measured on CX-8, section 7) and communicators fail over in several sequential stages, so the job is stalled for minutes (or until the fault clears), far past typical collective/watchdog timeouts. Observed stall is ~5-8x the theoretical time, explained by the CX-8 per-try floor (section 7) plus 2-3 failover waves. To keep failover under 30 s use `IB_TIMEOUT=16` with `RETRY_CNT=4..7` (10-19 s); validate under production load for false positives.

Default `NCCL_IB_TIMEOUT=20/RETRY=7`: no failover within 200 s of ACL.
Other: double failure (both ports of one NIC) aborts the job (NCCL supports one failed device per comm).

## 5. Message to the switch vendor (Arista)
> We are black-holing RoCEv2 on EOS 4.36.1F (DCS-7060X6-64PE-F) host-facing 400G ports with an IPv4 ACL (`deny udp any any eq 4791`, applied in and out) while 16-GPU NCCL all_reduce traffic runs (2 hosts, 16x ConnectX-8 400G, DSCP 26 / TC 106, ECN on uc-tx-queue 3, `service-profile ai-scheduler`, L2 access VLAN 100).
> Observed: the link stays up and RoCE QPs on the affected ports hit retry-exceeded about 3-4 s after the ACL is committed (timeout=16, retry=4; theoretical 1.3 s). We would like you to verify:
> 1. That the ACL applies immediately and to all RoCEv2 flows on the port (including in-flight/queued packets), and whether an ACL commit via CLI causes any brief forwarding disruption on *other* ports or on the same port (we see ~6 s to commit on 4 ports per leaf).
> 2. Whether an ingress+egress ACL on L2 ports affects PFC/ECN/lossless queue behaviour (e.g. PFC pause frames, queue drops, ECN marks) in the 20-60 s while the ACL is active, and whether `show` counters (`show interfaces counters`, `show qos interfaces ... `, `show priority-flow-control counters`) show any drops or pause storms on peer ports.
> 3. The recommended way to simulate a plane/rail failure on this platform (ACL vs `shutdown` vs `link-down` vs `errdisable`), since `shutdown` produced a different (longer) NCCL stall than the ACL.
> 4. Whether any EOS feature (e.g. link-state propagation on loss of path, `ai-scheduler` profile behaviour, fast fail-detection such as BFD/LFS) could signal the loss to the host faster than the NIC retry timers.
> Test timestamps (UTC): single-port ACL 20:14:35-20:16:11; all-odd ACL 23:34:03-23:34:51 (16/4), 23:38:22-23:39:07, 23:48:49-23:49:45, 23:52:24-23:53:09, 23:58:31-23:59:17, 00:02:05-00:02:51 on leaf A1 and leaf A2, Et5/5,6/5,7/5,8/5.

Update 12-01 on the vendor questions:
- Q1: per-interface ACL programming time, measured from the host side, is about 1.2-1.4 s per interface (8 ports over 10.6 s on 2 leaves).
- Q3: a `shutdown` is also slowed after `no shutdown` by spanning tree. The server ports were MSTP non-edge ports and stayed in discarding for 20.3 s after link-up; now fixed with `portfast` + `bpduguard` (section 7).

## 6. Caveats
- Not HW multiplane / not Spectrum-X. Results are for NCCL 2.30.7 software resiliency on this 2-rail, 1-plane fabric.
- Recovery (fail-back) had asymmetric detection hangs and two `cudaErrorContained` aborts; recommendation: failover only (`PORT_RECOVERY=0`).
- Raw logs: `$WORKDIR/results/loop_*_rank*.log` on both hosts. Full details: [test-plan-and-log.md](test-plan-and-log.md).

## 7. Update 2026-12-01

- **ConnectX-8 retry timer (measured 12-01).** An RDMA READ to a non-existent QP was timed until `RETRY_EXC`. Each try takes **7.17 µs × 2^max(`NCCL_IB_TIMEOUT`, 16)**: at least 0.47 s for any timeout ≤ 16, and 1.75× the nominal value above 16. A QP errors after (`RETRY_CNT` + 1) tries:

  | `NCCL_IB_TIMEOUT` / `RETRY_CNT` | Nominal | CX-8 actual, per QP |
  |---|---|---|
  | 14 / 7 | 0.5 s | 3.75 s |
  | 16 / 4 | 1.3 s | 2.35 s |
  | 16 / 7 | 2.1 s | 3.75 s |
  | 18 / 7 | 8.6 s | 15 s |
  | 20 / 7 (default) | 34 s | **60 s** |

  - This, plus failover happening in 2-3 per-connection waves, explains the "~5-8x the formula" stalls.
  - Timeouts below 16 cannot speed up detection on this NIC.
- **How the stalls here were measured.** The stall numbers in this document start at the switch command, so they include the switch apply time (about 2 s for one port; multi-port changes roll out one interface at a time, about 1.2-1.4 s per interface for ACLs) and the 2 s sampling. The OCCL tests ([test-log.md](../../occl-net/test-log.md), section 13.1) measure from the data-plane fault onset instead; re-basing the native runs the same way would lower each number by roughly 1-4 s.
- **Spanning tree on the leaf server ports.** The ports were MSTP non-edge access ports, so after every link-up the leaf kept them in discarding for 20.3 s. That was the "~20-25 s host RoCE path re-convergence" seen after port-down tests, and it delays any recovery or fail-back after a link-up.
  - `spanning-tree portfast` + `bpduguard enable` is now configured and saved on all 48 server ports of the 4 leaves (`leaf A1/A2`, `leaf B1/B2`; 0 BPDUs had been received).
  - Fail-back after a link-up now takes about 3-5 s.
- **OCCL-NET alternative.** With OCCL-NET 1.1.4 plus our PRs (GID fix, rejoin delay, health probes and follow-ups A-C; `zhenggen-xu/occl-net` #1, #2, #5, #7-#9), at the **default** 20/7 a black hole or link-down on one port or all odd ports costs **0.4-1.1 s** of traffic, with clean fail-back.
  - Details: [overview.md](../../occl-net/overview.md) and [test-log.md](../../occl-net/test-log.md).
  - Health-probe design: [health-probe-design.md](../../occl-net/health-probe-design.md)
