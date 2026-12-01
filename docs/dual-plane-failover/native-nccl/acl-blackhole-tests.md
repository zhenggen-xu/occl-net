# CX-8 dual-plane failover: ACL black-hole tests

Part 3 of the series (see [README.md](README.md) for the plan and [baseline.md](baseline.md) for the healthy numbers). A switch ACL drops RoCEv2 on host-facing leaf ports while the link stays up, which is what a routing/fabric fault looks like to the NIC. We measure how NCCL 2.30.7 software port failover behaves, how long the stall is for different `NCCL_IB_TIMEOUT`/`NCCL_IB_RETRY_CNT`, why it is longer than the formula, why fail-back was not clean, and what to set in production.

## 1. Setup

| Item | Value |
|---|---|
| Hosts | `server A`, `server B`; 8x B300, 16x CX-8 400G ports each, FW 40.48.1000, OFED internal 26.01 |
| Software | CUDA 13.0 (torch 2.13.0+cu130), driver 580.159.04, NCCL **2.30.7** via `LD_PRELOAD` |
| Workload | 16-GPU bf16 allreduce loop, 256 MiB, 2 s UTC-timestamped busbw samples; healthy ~580 GB/s |
| Switches | Arista DCS-7060X6-64PE-F, EOS 4.36.1F, leaves `leaf A1/A2` (server A) and `leaf B1/B2` (server B) |
| Mapping (LLDP) | `ibEven` = `Et*/1`, `ibOdd` = `Et*/5`; both ports of a NIC on one leaf. 2 rails, 1 plane |

NCCL settings (all runs):

```
NCCL_IB_HCA="=ib0,...,ib15"  NCCL_IB_TC=106  NCCL_IB_QPS_PER_CONNECTION=4
NCCL_IB_GID_INDEX=3 (or unset + NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET after a GID shift)
NCCL_SOCKET_IFNAME=bond0  NCCL_DEBUG=WARN
NCCL_IB_RESILIENCY_PORT_FAILOVER=1
NCCL_IB_RESILIENCY_PORT_RECOVERY=0|1
NCCL_IB_TIMEOUT=<T>  NCCL_IB_RETRY_CNT=<R>
# recovery-on runs only:
NCCL_IB_RESILIENCY_PORT_RECOVERY_ALIVE_MSG_BATCH_SIZE=10
NCCL_IB_RESILIENCY_PORT_RECOVERY_ATTEMPTS_MAX=100
```

NCCL 2.30.7 defaults for reference: `IB_TIMEOUT=20`, `IB_RETRY_CNT=7`, recovery alive-message batch size 5, attempts max 5 (20 in master), alive-msg timeout 4000 ms, ack timeout 5000 ms, probe delay 10 ms. RC retry detection time = `4.096 us x 2^T x (R+1)`.

## 2. Fault injection

Over SSH to the leaf, with the job running:

```
ip access-list BH-ROCE
   10 deny udp any any eq 4791
   20 permit ip any any
interface Ethernet5/5          ! single port: server A ib1.  All-odd: Ethernet5/5,6/5,7/5,8/5 on BOTH leaves
   ip access-group BH-ROCE in
   ip access-group BH-ROCE out
```

Removed with `no ip access-group ...` and `no ip access-list BH-ROCE`. The link stays up (no loss of signal), so the host sees a black hole: RoCEv2 packets are dropped in both directions and the QPs end with `IBV_WC_RETRY_EXC_ERR`. The switch config was never saved (`write memory` not run), and committing the ACL on 4 ports per leaf takes ~6 s.

## 3. Results: one port (server A ib1, `Et5/5`)

Timeout sweep (4 QPs unless noted; recovery on in the early runs; theory = `4.096 us x 2^T x (R+1)`):

| IB_TIMEOUT / RETRY | Theory | Observed stall until traffic resumes on the sibling port |
|---|---|---|
| 14 / 7 | 0.5 s | ~7-9 s (1 QP: ~17 s) |
| 16 / 4 | 1.3 s | ~7-14 s (1 QP: ~12 s) |
| 18 / 7 | 8.6 s | ~48-51 s (1 QP: ~51 s) |
| **20 / 7 (NCCL default)** | **34 s** | **>200 s: no failover while the ACL was held 200 s; resumed only after the ACL was removed** |

- After failover the job runs at ~525-540 GB/s (**-7%**): the failed port's traffic is carried by its sibling port.
- With 1 QP per connection (healthy ~595-603 GB/s) the stall is similar and the degraded rate is ~540-550 GB/s (-8%): QP count barely changes detection time because the timers run in parallel.
- Early reference runs: a `shutdown` of `Et5/5` (62 s) stalled ~133 s; the default-timeout ACL (136 s) stalled for the whole ACL duration, then "Marking device 1 as recovered"; the same ACL with 16/4 stalled only ~12-14 s and ran degraded while the ACL was still active.

## 4. Results: all odd ports of server A (8 ports, both leaves)

ACL held 40-50 s, 4 QPs, WARN logging:

| IB_TIMEOUT / RETRY | Recovery | Stall | Degraded busbw | Outcome |
|---|---|---|---|---|
| 16 / 4 | off | ~12 s | ~504 GB/s (-14%) | stable, rc=0, no fail-back |
| 16 / 7 | off | ~19 s | ~504 GB/s | stable, rc=0, no fail-back |
| 16 / 4 | on | ~10 s | ~500 GB/s | fail-back to ~548 GB/s ~7 s after ACL removed, rc=0 |
| 18 / 4 | on | ~40 s | ~500 GB/s | fail-back to ~557 GB/s; CUDA abort (`cudaErrorContained`) ~46 s later |
| 17 / 4 (INFO to file) | on | none | - | **hung**, killed by the 600 s timeout |
| 16 / 7 | on | none | - | **hung** (>4 min), killed |

- Losing all odd ports leaves 8 of 16 ports but costs only ~14% busbw (not 50%): this 2-node allreduce is not purely NIC-bound.
- Stall is ~8x the theoretical time (16/4: ~10-12 s vs 1.3 s; 16/7: ~19 s vs 2.1 s; 18/4: ~40 s vs 5.4 s).

## 5. Other cases

- **Double failure** (both ports of one NIC, `Et5/1` + `Et5/5`, 16/4): the job **aborts** (rc=1, SIGABRT, ~78 s after the fault). NCCL supports one failed device per communicator ("No support for more than a single failed device", `p2p_resiliency.cc`).
- **Remote-side (receive-side) failure:** the sender gets no local event, and its QPs only fail by retry exhaustion. This is covered by the server B-side runs on the [port-down page](port-down-tests.md); the ACL tests above were injected on the server A leaves only.

## 6. Why failover takes longer than the timeout formula

Timestamped clean reruns (no foreign GPU load), 16/4, 4 QPs, ACL on `Et5/5`:

| Run | Fault | First error / "marked as failed" | Resume (degraded ~530 GB/s) |
|---|---|---|---|
| fb3 (WARN) | 22:45:40 | 22:45:44 (+4 s) | 22:45:47-49 (+7-9 s) |
| fb6 (WARN) | 22:56:51 | ~+3-4 s | 22:56:58-59 (+7-8 s) |
| fb7 (WARN) | 23:00:31 | ~+3-4 s | 23:00:41-42 (+10-11 s) |

1. **HW detection is ~2-3x the formula** (1.3 s theory gives 3-4 s to the first error). The InfiniBand local ACK timeout is only a lower bound; hardware may take several times longer. Update 2026-12-01: CX-8 was measured at 7.17 µs × 2^max(T, 16) per try, so 16/4 = 2.35 s, plus about 2 s of ACL commit in the measured time (section 11).
2. **Errors arrive in waves, and failover is per communicator.** Each rank has 32 send and 32 receive communicators. They start their own retry timers when they first transmit, so detection stacks in sequential stages (65k completions in the first second, then smaller waves 3-6 s later). Total stall = HW detection + several sequential timeout stages + QP replacement + 10 ms probe + replay. With the default 20/7 (34 s x 2-3 per stage x ~3 stages) this exceeds 200 s, which is why the default never failed over during the ACL.
3. **NCCL's own logic is cheap.** The per-request probe (RDMA Read) takes milliseconds, and every tracked failed request was probed and cleared (118/118 and 121/121). The cost is waiting for errors, not handling them.
4. **Heavy logging makes it worse.** `NCCL_DEBUG=INFO` produced 250k+ log lines through a pipe, and two of three INFO runs hung after the fault while WARN runs did not. Use WARN for timing tests (not proven to be the sole cause).
5. **Local link events are ignored.** NCCL's detection is completion errors only (`IBV_WC_RETRY_EXC_ERR`, `WR_FLUSH_ERR`); async port events are logged as non-fatal (see the port-down page).

## 7. Why fail-back was not 100%, and how to fix it

1. **Recovery gives up after ~20 s.** The receiver counts one failed attempt per `ALIVE_MSG_TIMEOUT` (4 s) and `NCCL_IB_RESILIENCY_PORT_RECOVERY_ATTEMPTS_MAX` defaults to 5 in 2.30.7 (20 in master). After 5 attempts: "Marking device 1 as permanently failed ... will not be attempted to be recovered any more". Our early runs held the fault 60-200 s, so the port was always permanently failed and the job stayed degraded for the rest of the run. **Fix:** set `ATTEMPTS_MAX` to cover the longest outage you want to auto-recover from (attempts take ~4-5 s each; 100 is ~8 min).
2. **The default alive-message batch can never complete the handshake.** The receiver requires `nInOrderMsgsReceived > ALIVE_MSG_SEQUENCE_SIZE` (5), i.e. 6 in-order messages, but the sender's batch (`ALIVE_MSG_BATCH_SIZE`) is 5. Each restarted batch arrives as 1 out-of-order message (the receiver expects id 0 after a restart) plus 4 in-order, so the counter never exceeds 5, even on a healthy link. **Fix:** `NCCL_IB_RESILIENCY_PORT_RECOVERY_ALIVE_MSG_BATCH_SIZE=10` (max). This looks like a default-config bug worth reporting to NVIDIA (batch size must be > sequence size + 1).
3. **With both fixes, fail-back works** on a single port (fb6/fb7, 30 s ACL): degraded ~531 GB/s ~7-10 s after the fault; after the ACL was removed, all 64 communicators logged "Marking device 1 as recovered" ~6 s later, with a brief dip to ~507-519 GB/s and ~571 GB/s ~14 s after removal.

### Reliability caveats with recovery on

- **Asymmetric detection hangs.** A receiver only learns about a failure if it sees an error itself. In the 16/7 all-odd hang, rank 1 flagged all 512 communicators but rank 0 only ~64 of 256 receive communicators; in 17/4 the server A receive communicators never entered recovery, so server B senders burned 100 attempts with no ACK, marked the device permanently failed, and the job idled.
- **`cudaErrorContained` aborts** ("Invalid access of peer GPU memory over nvlink") ~40-46 s after fail-back in fb6 and the 18/4 run; fb7 with an identical config was clean. Not root-caused (needs the `dmesg` Xid, which needs root).
- Overall with recovery on: 2 hangs and 3 aborts across the runs tested; 0 problems in the 3 all-odd runs with recovery off.

## 8. Production guidance (this fabric, NCCL 2.30.7)

- **Recommended: failover only.**

  ```
  NCCL_IB_RESILIENCY_PORT_FAILOVER=1 NCCL_IB_RESILIENCY_PORT_RECOVERY=0
  NCCL_IB_TIMEOUT=16 NCCL_IB_RETRY_CNT=4   # use 7 for margin
  NCCL_DEBUG=WARN
  ```

  Expected stall 10-19 s (under a 30 s budget), then ~-7% (one port) / ~-14% (all odd). Restore the plane and restart the job at the next checkpoint to get full bandwidth back.
- **Stay under 30 s:** `IB_TIMEOUT` <= 16-17 with `RETRY_CNT` 4-7. 18 gives ~40 s, and the default 20 never completes in useful time. `RETRY_CNT` must be 0-7. Timeout 16 is ~0.47 s per try on CX-8 (measured; nominally 0.27 s), so validate under real load for false positives (congestion/PFC pauses can look like failures).
- **Batch size and attempts only matter if recovery is on.** If you enable it: `ALIVE_MSG_BATCH_SIZE=10` is required, `ATTEMPTS_MAX` should cover the longest outage to auto-recover from, and test first given the hang/abort rate above:

  ```
  NCCL_IB_RESILIENCY_PORT_FAILOVER=1 NCCL_IB_RESILIENCY_PORT_RECOVERY=1 NCCL_IB_TIMEOUT=16 NCCL_IB_RETRY_CNT=4
  NCCL_IB_RESILIENCY_PORT_RECOVERY_ALIVE_MSG_BATCH_SIZE=10 NCCL_IB_RESILIENCY_PORT_RECOVERY_ATTEMPTS_MAX=100
  ```

- **Do not rely on automatic fail-back** until NVIDIA fixes the asymmetric detection and confirms the `cudaErrorContained` crashes.
- Public values for reference: NCCL default 20 (14 before 2.14, 18 in 2.14-2.22); non-failover production configs commonly use 22; NCCL issue #2567 (2.32.3, B300/CX-8) tests failover with 14/7. No vendor-specific failover guidance was found.

## 9. How to improve later

- Re-test with newer NCCL (2.32+; master's `ATTEMPTS_MAX` default is 20) and report the batch-size/sequence-size default and the asymmetric detection to NVIDIA.
- Re-run with the `dmesg` Xid captured (needs root) to root-cause `cudaErrorContained`.
- Check switch counters (ACL drops, PFC pause, ECN) during an ACL window, and ask Arista whether switch-side detection (link-state propagation, BFD) could signal the loss faster than the NIC retry timers.
- Evaluate HW multiplane with NVIDIA (open questions in the README) as a lower-latency alternative to software failover.
- Done 2026-12-01: OCCL-NET with our health-probe PRs detects black holes in about 0.6 s at the default 20/7 (section 11).

## 10. Caveats

- Not HW multiplane and not Spectrum-X: results are for NCCL 2.30.7 software resiliency on a 2-rail, 1-plane Arista fabric.
- One 2-node workload at 256 MiB, idle fabric. Timing under production load and congestion is untested.
- Raw logs: `loop_*_rank*.log` under `$WORKDIR/results/` on both hosts.

## 11. Update 2026-12-01

**ConnectX-8 retry timer (measured).** An RDMA READ to a non-existent QP was timed until `RETRY_EXC`. Each try takes **7.17 µs × 2^max(`NCCL_IB_TIMEOUT`, 16)**: at least 0.47 s for any timeout ≤ 16, and 1.75x the nominal value above 16. A QP errors after (`RETRY_CNT` + 1) tries:

| `NCCL_IB_TIMEOUT` / `RETRY_CNT` | Nominal | CX-8 actual, per QP |
|---|---|---|
| 14 / 7 | 0.5 s | 3.75 s |
| 16 / 4 | 1.3 s | 2.35 s |
| 16 / 7 | 2.1 s | 3.75 s |
| 18 / 7 | 8.6 s | 15 s |
| 20 / 7 (default) | 34 s | **60 s** |

- This matches the port-down timeline: the port event at +2 s, then the first failover about 4 s later at 16/7 and at about +67 s at 20/7.
- Together with the 2-3 per-communicator failover waves, it explains the "several times the formula" stalls.
- Timeouts below 16 cannot speed up detection on this NIC.

**How the stalls in this series were measured.** They start at the switch command, so they include the switch apply time and the 2 s sampling:
- about 2 s for one port;
- multi-port changes roll out one interface at a time: about 1.2-1.4 s per interface for ACLs, about 0.5-1 s for shutdowns.

Measured from the data-plane fault onset (the host's `PORT_ERR`, or the moment the all-reduce stops), each number would be roughly 1-4 s lower.

**OCCL-NET result.** With Oracle's OCCL-NET 1.1.4 network plugin plus our PRs, at the **default** `NCCL_IB_TIMEOUT/RETRY_CNT` 20/7:

| Fault | Traffic lost (from the fault onset) |
|---|---|
| ACL, 1 port | 1.1 s |
| ACL, all 8 odd ports | 0.9 s (from the last port) |
| Link-down, 1 port | 0.5 s |
| Link-down, all 8 odd ports | 0.4 s (from the last port) |

- Fail-back is clean: 1 s after an ACL is removed, 3.4 s after a link-up.
- Healthy busbw is about 600 GB/s, +3% over native NCCL.
- The PRs are a GID fix, a rejoin delay, health probes with a shared path view and a probe deadline.
- Sources: [OCCL-NET overview](../occl-net/overview.md), [health-probe design](../occl-net/health-probe-design.md), PRs [#1](https://github.com/zhenggen-xu/occl-net/pull/1), [#2](https://github.com/zhenggen-xu/occl-net/pull/2), [#5](https://github.com/zhenggen-xu/occl-net/pull/5), [#7](https://github.com/zhenggen-xu/occl-net/pull/7), [#8](https://github.com/zhenggen-xu/occl-net/pull/8), [#9](https://github.com/zhenggen-xu/occl-net/pull/9) on `zhenggen-xu/occl-net`.
