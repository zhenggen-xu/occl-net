# CX-8 dual-plane failover test plan: server A / server B

## 1. Current state (collected 2026-11-18)

| Item | Value |
|---|---|
| GPUs | 8x NVIDIA B300 per node |
| RoCE backend NICs | `ib0..ib15`, 16 ports at 400G, RoCE (Ethernet link layer), MTU 9000 |
| CX-8 FW | 40.48.1000 (board NVD0000000072) |
| CX-7 `ib16..19` | 100G, excluded from NCCL; `mlx5_0`/`mlx5_2` are FW 28.49.1014 |
| Driver | MLNX_OFED internal 26.01-1.0.0, kernel 6.6.143 (azl3) |
| NIC layout | Each CX-8 is one PCI device with 2 functions. `ib0`=f3:00.0 and `ib1`=f3:00.1, `ib2`=e3:00.0 and `ib3`=e3:00.1, and so on. Each is a separate 400G netdev and IB device. |
| IPs | `ib0..7` in one /24 (even and odd ports interleaved); `ib8..15` in another /24 (one subnet per leaf) |
| NCCL | 2.29.7 loaded by the venv (torch reports 2.28.9 as its build-time version). 2.30.7 installed side by side, see section 2a. |
| NCCL env | `NCCL_IB_GID_INDEX=3`, `NCCL_IB_TC=106`, `NCCL_IB_QPS_PER_CONNECTION=4`, `NCCL_IB_HCA` = ib0..ib15 (`nccl_env.sh`) |
| Tools | `mlxconfig`/`mlxlink` are installed but need sudo. Perftest and nccl-tests are not installed. |

**Observations**
- NCCL fuses the two ports of each NIC into one virtual device (`NET/IB/16..23`, `NCCL_IB_MERGE_NICS=1` by default). It is used as 8 merged devices, 2 ports each.
- Today's "2 rail, 1 plane" topology means `ibEven` and `ibOdd` of one NIC are independent 400G ports. Nothing in HW maps one to the other.
- FW details were queried with sudo; see section 1a.

## 1a. FW query results (server A and server B identical, checked on 0000:f3:00.0/.1)

Device is ConnectX8 (NVD0000000072), FW 40.48.1000 (released 11.2.2026), MFT 4.35.0-159. Links are 400G 4x with RS-FEC.

| mlxconfig param | Current | Meaning |
|---|---|---|
| `NUM_OF_PLANES_P1` / `P2` | 1 / 0 | Multiplane is not enabled. 0 = port not planarized; 1 is documented as "reserved". |
| `LOAD_BALANCE_MODE_P1/P2` | TRANSPORT(2) | Options: NO_BALANCING(1), TRANSPORT(2), PACKET_STEERING(3). Only relevant once planes are configured. |
| `MULTI_PORT_VHCA_EN` | False | The PF does not report the multi-port-vhca capability (needed for LAG/multiport). |
| `LAG_RESOURCE_ALLOCATION` | DEVICE_DEFAULT | Alternatives: PRE_ALLOCATION (preallocate resources so LAG can be activated at any time) and PRE_ALLOCATION_QA (adds Queue Affinity LAG). |
| `ROCE_ADAPTIVE_ROUTING_EN` | False | Adaptive routing for RDMA QPs disabled. |
| `MULTIPATH_DSCP` | DEVICE_DEFAULT | |
| `NUM_OF_PF` | 2 | 2 PFs (`ib0` and `ib1` = f3:00.0/.1), PORT_OWNER=True on both. |
| `LINK_TYPE_P1/P2`, `ROCE_CONTROL` | ETH, ROCE_ENABLE | |
| `KEEP_ETH_LINK_UP_P1/P2` | True | |
| `SRIOV_EN` / `NUM_OF_VFS` | True / 16 | |

## 1b. HW failover options: decision

**Yes, the FW exposes the knobs, but nothing is enabled today.** Decision: **multiplane only.**
- **HW LAG: ruled out.** It would merge the two ports into one bonded device, but our design needs dedicated ports with their own IPs.
- **RoCE adaptive routing (`ROCE_ADAPTIVE_ROUTING_EN`): ruled out.** It needs Spectrum switches with AR support and is not plane failover anyway.
- **Multiplane: to be tested.** One logical port spans N planes. The NIC load-balances across the planes (`LOAD_BALANCE_MODE`: `NO_BALANCING`=1, `TRANSPORT`=2, `PACKET_STEERING`=3), and a plane failure is handled in the NIC.

### Multiplane configuration (to be verified with NVIDIA before applying; nothing has been applied)
Per NIC, on both hosts:
```
sudo mlxconfig -d <bdf> set NUM_OF_PLANES_P1=<N> LOAD_BALANCE_MODE_P1=TRANSPORT   # same for _P2 if the second port is planarized
sudo mlxfwreset -d <bdf> reset      # or power cycle; verify with: sudo mlxconfig -d <bdf> q NUM_OF_PLANES_P1 LOAD_BALANCE_MODE_P1
```
Current values: `NUM_OF_PLANES_P1=1`, `P2=0`, `LOAD_BALANCE_MODE=TRANSPORT`. The FW help says 0 = port not planarized and 1 = reserved, so the valid value for 2 planes is probably 2 (confirmed by public NVIDIA examples, section 1c). The `P1` vs `P2` mapping on this B300 SKU is unconfirmed.

**Open questions for NVIDIA:**
1. For a CX-8 with 2x400G, is a plane a physical port, or are the 2 planes carved out of one 800G port? Which port does `NUM_OF_PLANES_P1=2` refer to?
2. What does the OS see after enabling (one RoCE device or two, how many netdevs, how many IPs/GIDs)?
3. Minimum FW/OFED/NCCL versions (FW 40.48.1000, OFED 26.01, NCCL 2.29.7 today). Does NCCL need any setting beyond `NCCL_IB_HCA`?
4. How does the NIC detect a black-holed plane (link up, packets dropped), and what are the timers? Is it per `TRANSPORT` or only per `PACKET_STEERING`?
5. Is this supported on non-Spectrum (our) switches? The fabric needs addressing/routing per plane.
## 1c. Public research findings (2026-11-18)

Public information is thin; sources are GitHub (kernel, NVIDIA/Mellanox repos, NCCL), and the docs.nvidia.com pages were not reachable. "Verified" means seen in a public source; "inferred" is not stated anywhere.

**Verified**
- **Recipe for a CX-8 "2 planes/PFs, hwplb" profile** (`Mellanox/nic-configuration-operator`, `docs/dospcx-legacy-parameter-mapping.md`):
  - `NUM_OF_PF=2`, `NUM_OF_PLANES_P1=2`
  - `LAG_RESOURCE_ALLOCATION=1` (PRE_ALLOCATION)
  - `ROCE_ADAPTIVE_ROUTING_EN=1`
  - `SRIOV_EN=1`, `NUM_OF_VFS=1`, `USER_PROGRAMMABLE_CC=1`, `TX_SCHEDULER_LOCALITY_MODE=2`
  - `LOAD_BALANCE_MODE_P1=2` is "transport".
- NVIDIA's DOCA platform guide also uses `NUM_OF_PLANES_P1=2` with `LOAD_BALANCE_MODE_P1=2` (for CX9/BF4 with 2 hardware planes). No public source mentions 4 planes.
- The kernel mlx5 driver reads `num_plane` from the vport context, gated by the `multiplane` capability bit. Early FW (x.40.1000 to x.42.1000) misreported `num_plane=1`; this is a Dec 2024 kernel fix. That fits our `NUM_OF_PLANES_P1=1` reading and means the value 1 is not a real configuration.
- **NCCL has its own IB failover, in software:** `NCCL_IB_RESILIENCY_PORT_FAILOVER`, `NCCL_IB_RESILIENCY_PORT_RECOVERY`, `..._ACK_TIMEOUT`, `..._ATTEMPTS_MAX` and `NCCL_IB_MQP_RETRY_CNT`. NCCL issue #2554 (CX8, NCCL 2.32.3, 2 planes, RoCE) reports that a switch-port flap was survived once, with failover then recovery. A second flap failed with ENOMEM and the endpoint stayed disabled.
- **Public test method:** shut the switch ports facing the CX8 and run `all_reduce_perf` (NCCL #2554).

**Not public / inferred**
- What `MULTI_PORT_VHCA_EN` and `MULTIPATH_DSCP` do.
- Whether an FW reset or reboot is required. Inferred: yes, like any NV-config parameter.
- How the NIC detects a black-holed (link-up) plane, and the difference between transport and packet-steering modes.
- Whether non-Spectrum (generic ECMP) switches work. The public profile pairs the setup with `ROCE_ADAPTIVE_ROUTING_EN=1` and a Spectrum-X fabric.
- The Ethernet/RoCE device layout after enabling. The kernel multiplane code is mostly InfiniBand-centric.

**Impact on this plan**
1. Candidate config for T2 is the public recipe above: `NUM_OF_PLANES_P1=2`, `LAG_RESOURCE_ALLOCATION=PRE_ALLOCATION`, `LOAD_BALANCE_MODE_P1=TRANSPORT`. Whether it needs `ROCE_ADAPTIVE_ROUTING_EN=1` is an open decision, because we ruled out AR. Ask NVIDIA whether multiplane works without it. The LAG setting here is only a resource pre-allocation, not a bond.
2. **Failover may come from NCCL rather than the NIC.** Add a test with the resiliency variables on top of our current 2-rail setup, with no FW change. It could meet the "continue at half bandwidth" goal sooner. Check which NCCL version added it, since we ran 2.29.7 and the public report is on 2.32.3.
3. Include a double-flap test (T4 twice), since that is the known failure mode in #2554.
4. Prepare a versions upgrade path: NCCL 2.32+ (and possibly newer FW/OFED).

Sources:
- https://github.com/Mellanox/nic-configuration-operator/blob/main/docs/dospcx-legacy-parameter-mapping.md
- https://github.com/NVIDIA/doca-platform/blob/public-main/docs/public/user-guides/zero-trust/use-cases/weave-bf4/README.md
- https://github.com/torvalds/linux/blob/master/drivers/infiniband/hw/mlx5/main.c
- https://github.com/torvalds/linux/commit/45d339fefaa3dcd237038769e0d34584fb867390
- https://github.com/NVIDIA/nccl/issues/2554
- https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html

## 2. Baseline (done, 16 GPUs, 2 nodes, `torchrun` all_reduce, bf16)

Script: `bash $WORKDIR/run_allreduce.sh <rank>` with `TAG=baseline`. Logs are in `$WORKDIR/results/allreduce_2n_baseline_rank{0,1}.log`.

| Size | busbw GB/s |
|---|---|
| 1 MiB | 24.2 |
| 64 MiB | 310.3 |
| 512 MiB | 733.1 |
| 1 GiB | 810.0 |
| 4 GiB | 871.2 |
| 8 GiB | 875.4 |

## 2a. Newer NCCL (installed 2026-11-18)

- Newest on the internal package mirror: 2.30.7 (also 2.30.4, 2.29.7, 2.28.9). The 2.32.x from the public report isn't there.
- Installed with `--no-deps --target` into `$WORKDIR/nccl-2.30.7` on both hosts. The existing venv is untouched.
- 2.30.7 contains `NCCL_IB_RESILIENCY_PORT_FAILOVER` (and `..._MAX_ATTEMPTS`), so the feature exists in this version. Whether it is robust (the public bug was on 2.32.3) is untested.
- To use it, set `LD_PRELOAD=$WORKDIR/nccl-2.30.7/nvidia/nccl/lib/libnccl.so.2`. The log must show `NCCL version 2.30.7+cuda13.3`.
- Baseline with 2.30.7 (same test, tag `nccl2307`): 797.6 GB/s at 1 GiB and 875.3 GB/s at 8 GiB. This matches 2.29.7 (810 and 875.4), so there is no regression. Logs: `results/allreduce_2n_nccl2307_rank{0,1}.log`.

## 3. How failure detection works

- **Local link down:** the driver reports a port event.
- **Remote/receive-side failure, or fabric/plane routing failure:** the link stays up on the sender, no ACKs come back, and the QP retransmits up to `retry_cnt`, then errors with `RETRY_EXC`. Without multiplane there is no failover, and NCCL 2.28 aborts the communicator.
- **NCCL knobs that matter:**
  - `NCCL_IB_TIMEOUT` (timeout = 4.096us x 2^N) and `NCCL_IB_RETRY_CNT` (max 7).
  - `NCCL_IB_QPS_PER_CONNECTION` (4 today).
  - `NCCL_IB_MERGE_NICS`.
  - `NCCL_IB_RETURN_ASYNC_EVENTS`.

## 4. Test plan: multiplane with a switch ACL as the failure injection

**Expectation, and its limits.** The ACL black-holes one plane while the host links stay up, as a real routing fault would. You assumed NCCL continues at half the bandwidth. That is the goal, but it is **not guaranteed**:
- It holds only if the NIC itself moves traffic off the failed plane (multiplane enabled and working).
- Today (no multiplane) the same ACL on one rail should make the job stall and then abort, which is also a useful negative result.
- After the failure, expect a stall of roughly the transport timeout x retries while it is detected. That time is the key number to measure. If the NIC does not detect the black hole, `NCCL_IB_TIMEOUT`/`RETRY_CNT` will be the limit.

**Steps** (maintenance window, one NIC pair first; keep `NCCL_DEBUG=INFO`, run the 8 GiB all_reduce loop for about 5 min):

| # | Test | Method | Expect |
|---|---|---|---|
| T0 | Baseline | Section 2 (done) | About 875 GB/s busbw |
| T1 | Negative control: ACL on a rail, no multiplane | The network team adds an ACL on the leaf port(s) of `ib1` (odd rail) on server A (and/or its peers) dropping RoCE (UDP 4791) from that port | The job stalls, then aborts after the timeout x retries. Record the time to error. |
| T2 | Enable multiplane on one NIC pair (both hosts), reboot or reset FW | Section 1b config | Check the OS view and re-run T0 for the same busbw (or the changed baseline) |
| T3 | Plane failure by ACL | ACL on one plane's leaf port(s) while the job runs | Job continues; busbw drops toward about 50% for that NIC's traffic; record the stall time |
| T4 | Remove the ACL | Delete the ACL | Bandwidth recovers (does the NIC return the plane to service? how fast?) |
| T5 | Receive-side failure | Apply the ACL only for traffic toward server B's port (the one-way drop) | Sender fails over; also check if the reverse direction behaves the same |
| T6 | Local link down | `sudo ip link set ibX down` (or `mlxlink --port_state DN`) | Fast failover on the local port event |
| T7 | Tuning | Repeat T3 with different `NCCL_IB_TIMEOUT`, `RETRY_CNT`, `LOAD_BALANCE_MODE` (`TRANSPORT` vs `PACKET_STEERING`) | Find the shortest stall without false positives |

**Monitoring during tests:**
- `rdma stat show`, `ethtool -S ibX | grep -E "out_of_sequence|timeout|retry|local_ack"`, `dmesg -T | grep mlx5`.
- `/sys/class/infiniband/ibX/ports/1/hw_counters/*` and `$WORKDIR/rdma_counters.sh`.
- Per-port switch counters (ACL drops, PFC/ECN).

**Rollback:** remove the ACL, then restore the old values with `mlxconfig set NUM_OF_PLANES_P1=1 NUM_OF_PLANES_P2=0 LOAD_BALANCE_MODE_P1=TRANSPORT` followed by an FW reset. Record the original values before changing (section 1a).

## 4a. Executed failover tests (existing 2-rail/1-plane setup, NCCL 2.30.7 software resiliency)
Not HW multiplane. Env: `NCCL_IB_RESILIENCY_PORT_FAILOVER=1`, `NCCL_IB_RESILIENCY_PORT_RECOVERY=1`. 16 GPUs, allreduce loop at 256 MiB, healthy ~580 GB/s busbw.
Fault injected on leaf `leaf A1`, Et5/5 (LLDP: server A ib1; ib0=Et5/1, ib2/3=Et6/1,6/5, ib4/5=Et7/1,7/5, ib6/7=Et8/1,8/5; both ports of a NIC on the same leaf).

| Test | Fault | Result |
|---|---|---|
| Switch port shutdown (`fo_swshut4`) | `shutdown` Et5/5 for ~62s | Full stall ~133s (longer than the fault), then resumes at ~532 GB/s (~-8%), no fail-back. NCCL: "Device 1 marked as failed". Job survived (rc=0). |
| ACL blackhole (`fo_acl3`) | `deny udp any any eq 4791` in+out on Et5/5 for ~136s (04:19:57-04:22:13) | Full stall for the whole ACL duration (~138s, until ACL removed), then "Marking device 1 as recovered"; resumes at ~527-550 GB/s (~-6..9%). Job survived. |

| ACL blackhole, tuned (`fo_acl_t16c`) | Same ACL applied 18:29:24-18:31:00 UTC with `NCCL_IB_TIMEOUT=16 NCCL_IB_RETRY_CNT=4` | Stall only ~12-14s (vs ~138s), then runs at ~525-538 GB/s (~-8%) *while the ACL is still active*. Job survived; no fail-back to ~580 after ACL removal. |

Why the default-timeout ACL run stalled so long: with default `NCCL_IB_TIMEOUT=20`/`RETRY_CNT=7` each QP needs ~34s to report retry-exceeded, and recovery runs in several rounds, so failover only completes after minutes. Lowering the timeouts makes NCCL fail over to the sibling port quickly, which is the expected "slower throughput but continues" behavior. Risk: false failures under congestion; 16/4 worked on an idle fabric only.

Timeout sweep (ACL blackhole on Et5/5, NCCL 2.30.7 failover+recovery; theory = 4.096us*2^T*(R+1)):

| IB_TIMEOUT / RETRY | Theory | Observed stall until failover |
|---|---|---|
| 14 / 7 | 0.5 s | ~7-9 s |
| 16 / 4 | 1.3 s | ~12-14 s |
| 18 / 7 | 8.6 s | ~48 s |
| 20 / 7 (default) | 34 s | >200 s (no failover while ACL held 200s; resumed only after ACL removal) |

Observed is consistently ~5x+ the formula (IB spec: the local ACK timeout is a lower bound; HW may take up to ~4x longer; NCCL docs also say ~30 s). **Update 12-01:** measured on this CX-8, a try takes 7.17 µs × 2^max(T, 16): 14/7 = 3.75 s, 16/4 = 2.35 s, 18/7 = 15 s, 20/7 = 60 s per QP (section 6). Failover is per communicator and driven by completion errors, so per-QP timers are parallel but each must expire (8 attempts) before NCCL sees IBV_WC_RETRY_EXC_ERR. Public values: default 20 (14 before 2.14, 18 in 2.14-2.22); MLPerf/Oracle/CoreWeave/Azure/AWS use 22 (non-failover); NCCL issue #2567 (2.32.3, B300/CX-8) tests failover with 14/7. No vendor guidance specific to failover. Practical: 16-18 with RETRY 7 for failover on this fabric; validate under load for false positives. RETRY_CNT must be 0-7.

1 QP per connection (`NCCL_IB_QPS_PER_CONNECTION=1`, healthy ~595-603 GB/s; same ACL on Et5/5): 16/4 -> ~12 s stall; 14/7 -> ~17 s; 18/7 -> ~51 s. Degraded ~540-550 GB/s (~-8%), no fail-back after ACL removal. QP count barely changes detection time (timers run in parallel), as expected.

Double failure (both ports of one NIC, Et5/1 + Et5/5, 16/4): job ABORTED (rc=1, SIGABRT, ~78 s after the fault; busbw ~11 GB/s before abort). Matches the code: "No support for more than a single failed device" per communicator (p2p_resiliency.cc).

Code notes (NVIDIA/nccl src/transport/net_ib/p2p_resiliency*.cc): detection = IBV_WC_RETRY_EXC_ERR / WR_FLUSH_ERR only (no async link events); probe = RDMA Read on a healthy device after PROBE_DELAY (10 ms) to see which messages the receiver got, then replay on existing QPs of the surviving device; recovery = alive-message handshake over the failed device (batch 5, 500 ms, 20 attempts), then QPs are restored per communicator. Fail-back was not observed in the early runs; explained in 4c (recovery gives up after 5 attempts and default batch/sequence sizes can never complete the handshake). Note: master sources (/tmp copy) differ from installed 2.30.7 (e.g. ATTEMPTS_MAX 20 vs 5).

### 4b. Root cause: why failover takes longer than the timeout formula (timestamped runs, 2026-11-19)
Clean reruns (no foreign GPU load), 16/4, 4 QPs, ACL on Et5/5. Fault -> first IBV_WC_RETRY_EXC_ERR -> traffic resumes:

| Run | Fault | First error / "marked as failed" | Resume (degraded ~530 GB/s) |
|---|---|---|---|
| fb3 (WARN) | 22:45:40 | 22:45:44 (+4 s) | 22:45:47-49 (+7-9 s) |
| fb6 (WARN) | 22:56:51 | ~+3-4 s | 22:56:58-:59 (+7-8 s) |
| fb7 (WARN) | 23:00:31 | ~+3-4 s | 23:00:41-42 (+10-11 s) |

- HW detection is ~2-3x the formula (1.3 s theory -> 3-4 s). The ACK timeout is only a lower bound in HW. (Update 12-01: CX-8 actually takes 2.35 s for 16/4, and the 3-4 s also includes the ACL commit time; section 6.)
- Errors then arrive in waves (65k completions in the first second, then smaller waves 3-6 s later). Failover is per communicator (32 send + 32 recv comms per rank here) and driven by completion errors. Communicators/directions that only start sending after upstream data arrives start their own timeout later. Total stall = detection + several sequential timeout stages + QP replacement + 10 ms probe + replay. With the default 20/7 (34 s x 2-3 per stage x ~3 stages) this exceeds 200 s, which is why the default never failed over during the ACL.
- Per-failed-request handling is cheap (probe RDMA Read ~ms; every tracked failed request was probed and cleared, 118/118 and 121/121). The cost is in waiting for errors, not in the NCCL logic.
- Heavy `NCCL_DEBUG=INFO` makes it worse: 250k+ log lines through a pipe. Two of three INFO runs (fb2, fb5) hung after the fault with no resume, while WARN runs did not. Use WARN for timing tests; treat INFO hangs as a logging artifact (not proven).

### 4c. Root cause: why fail-back was not clean
1. **Recovery gives up after ~20 s.** Recovery runs while the fault is still present. The receiver counts one failed attempt per `ALIVE_MSG_TIMEOUT` (4 s) and `NCCL_IB_RESILIENCY_PORT_RECOVERY_ATTEMPTS_MAX` defaults to 5 in 2.30.7 (20 in master). After 5 attempts: "Marking device 1 as permanently failed" and "will not be attempted to be recovered any more". In fb4 (batch 10, fault 15 s) this happened at 22:48:44, only ~2 s after the ACL was removed (22:48:42). Our earlier runs held the fault 60-200 s, so the port was always permanently failed and never came back. Throughput stays ~535 GB/s for the rest of the job.
2. **Default alive-message settings can never succeed.** The receiver requires `nInOrderMsgsReceived > ALIVE_MSG_SEQUENCE_SIZE` (5), i.e. 6 in-order messages. The sender posts a batch of `ALIVE_MSG_BATCH_SIZE` = 5. Observed in fb2: each batch arrives as 1 out-of-order message (receiver expects id 0 after a restart) + 4 in-order (nInOrder=1..4), so the counter never exceeds 5. The handshake therefore fails even on a healthy link (fb2: messages 10-14 and 15-19 received after the ACL was removed at 22:40:48, never accepted). Fix: `NCCL_IB_RESILIENCY_PORT_RECOVERY_ALIVE_MSG_BATCH_SIZE=10` (max). This is a default-config issue/likely bug worth reporting to NVIDIA (batch size must be > sequence size + 1).
3. With both fixed (`BATCH_SIZE=10`, `ATTEMPTS_MAX=100`) fail-back works (fb6, fb7; WARN, 30 s ACL):
   - fault -> degraded ~531 GB/s after ~7-10 s;
   - ACL removed (23:01:04) -> all 64 comms "Marking device 1 as recovered" ~6 s later, brief dip to ~507-519 GB/s, back to ~571 GB/s at ~14 s after the ACL was removed (23:01:18).
   - Caveat: fb6 aborted ~40 s after fail-back with `cudaErrorContained` ("Invalid access of peer GPU memory over nvlink", SIGABRT on ranks 2/3/7 and 8/14); fb7 (identical config) completed cleanly (rc=0). Not reproduced; possibly a replay/restore race. Needs more runs, plus `dmesg` Xid on both hosts (needs sudo).

### 4d. All odd ports failed (2026-11-19 23:30-00:05 UTC)
Scope note: sections 4a-4c failed ONE port (server A ib1, Et5/5). 4d fails all 8 odd ports of server A (`Et5/5,6/5,7/5,8/5` on both `leaf A1` and `leaf A2`; ACL `deny udp any any eq 4791` in+out, applied in parallel; ~6 s to commit). 4 QPs, WARN logging, ACL held 40-50 s, 16 GPUs.

| Run | Recovery | Stall (fault -> resume) | Degraded busbw | Outcome |
|---|---|---|---|---|
| 16/4 | on (batch 10, attempts 100) | ~10 s | ~500 GB/s (-14%) | resumed; fail-back to ~548 GB/s ~7 s after ACL off; rc=0 |
| 17/4 (INFO to file) | on | none | - | HUNG, killed by 600 s timeout (rc=124) |
| 18/4 | on | ~40 s | ~500 | resumed; fail-back to ~557; aborted ~46 s later with `cudaErrorContained` |
| 16/7 | on | none | - | HUNG (>4 min), killed |
| 16/4 | off | ~12 s | ~504 (-14%) | stable, rc=0, no fail-back |
| 16/7 | off | ~19 s | ~504 | stable, rc=0, no fail-back |

Findings:
- Losing all odd ports leaves 8 of 16 ports but only -14% busbw (not -50%); this 2-node allreduce is not purely NIC-bound.
- Hangs with recovery on: detection is asymmetric. In the 16/7 hang, rank1 flagged all 512 comms but rank0 flagged only 64 of 256 receive comms; in 17/4 the 407 receive comms never entered recovery, so 408 senders burned 100 attempts with no ACK and marked the device permanently failed while the job sat idle. Receivers only learn of a failure if they themselves see an error.
- Fail-back (recovery on) is unreliable: 2 hangs, 1 CUDA abort (plus the fb6 abort in 4c) out of 6 runs with recovery; 0 problems in the 3 no-recovery runs (single-port fb3/fb4 also clean).
- Stall vs timeout (all-odd, 4 QPs): 16/4 (theory 1.3 s) ~10-12 s; 16/7 (2.1 s) ~19 s; 18/4 (5.4 s) ~40 s. Observed ~= 8x theory.

### 4e. Production guidance (this fabric, NCCL 2.30.7)
- Failover only (recommended): `NCCL_IB_RESILIENCY_PORT_FAILOVER=1 NCCL_IB_RESILIENCY_PORT_RECOVERY=0 NCCL_IB_TIMEOUT=16 NCCL_IB_RETRY_CNT=4..7`, `NCCL_DEBUG=WARN`. Expected stall 10-20 s (<30 s budget), then ~-14% (all odd) / ~-7% (one port). Restore the plane, then restart the job at the next checkpoint to get full bandwidth.
- Keep `RETRY_CNT` 4-7 and `IB_TIMEOUT` <= 16-17 to stay under 30 s; 18 gives ~40 s, default 20 never completes in useful time. Validate under real load for false positives (timeout 16 = 0.47 s per try on CX-8, measured; nominal 0.27 s).
- `ALIVE_MSG_BATCH_SIZE` / `ATTEMPTS_MAX` only matter if recovery is enabled. If you do enable it: `BATCH_SIZE=10` is required (the default 5 cannot complete the handshake) and `ATTEMPTS_MAX` should cover the longest outage you want to auto-recover from (attempts take ~4-5 s each; 100 = ~8 min); but test it first, see the hang/abort rate above.
- Do not rely on automatic fail-back until NVIDIA fixes the asymmetric detection and confirms the `cudaErrorContained` crashes.

Recommended env for failover + fail-back on this fabric (validate under load; see 4d - fail-back unreliable):
`NCCL_IB_RESILIENCY_PORT_FAILOVER=1 NCCL_IB_RESILIENCY_PORT_RECOVERY=1 NCCL_IB_TIMEOUT=16 NCCL_IB_RETRY_CNT=4 NCCL_IB_RESILIENCY_PORT_RECOVERY_ALIVE_MSG_BATCH_SIZE=10 NCCL_IB_RESILIENCY_PORT_RECOVERY_ATTEMPTS_MAX=100` (and `NCCL_DEBUG=WARN`).

Conclusions:
- NCCL 2.30.7 software failover keeps the job alive across a plane/port failure, but it is NOT seamless: with default timeouts no traffic for >2 min; with 16/4 a ~7-11 s stall, then ~92% bandwidth (the failed port's traffic is carried by its sibling port; the rail is lost, not half the bandwidth).
- The stall is dominated by per-communicator timeout stages (see 4b); it is tunable via `NCCL_IB_TIMEOUT`/`RETRY_CNT`.
- Fail-back works only with the two recovery settings in 4c.
- Heavy log spam (`ncclIbResiliencyHandleCompletionErrorReceiver`, >260k lines).
- Remote/receive-side failure and a blackhole on the peer (server B on `leaf B1`) not yet tested.

Gotchas:
- After the port flaps, ib1's RoCEv2 IPv4 GID moved from index 3 to 4 on server A. Fixed `NCCL_IB_GID_INDEX=3` then fails at connect (`ibv_modify_qp failed with 61`). Workaround: unset it and use `NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET` (`AUTO_GID=1` in `run_loop.sh`). Restoring index 3 needs sudo.
- `/dev/shm` is 512M; killed jobs leak `nccl-*` files and cause "No space left on device".
- The test ACLs and shutdowns were never saved. Update 12-01: `spanning-tree portfast` + `bpduguard` is now saved on all server ports of the 4 leaves (section 6).

## 5. Open items
- Confirm with NVIDIA/network team the exact multiplane recipe for the B300 CX-8 SKU (section 1a), including the 2-ports-vs-planes mapping and the minimum FW/OFED/NCCL versions.
- Confirm with the network team how the planes are cabled and whether the fabric can be wired as 2 planes. Confirm whether the SM or switches need configuration.
- Install perftest (`ib_write_bw`) for per-port microbenchmarks, if needed.

## 6. Update 2026-12-01: timer floor, spanning tree, measurement method, OCCL-NET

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
