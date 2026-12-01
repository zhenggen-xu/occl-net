# OCCL-NET plugin on the CX-8 dual-plane simulation (server A / server B)

Date: 2026-11-30 / 12-01. Status: installed and baselined; ACL black-hole and link-down tests run with the stock OCCL-NET 1.1.4 build; root cause found in the source; a fix written, unit-tested and validated on hardware; validation at the **default `NCCL_IB_TIMEOUT/RETRY_CNT` = 20/7** done (section 6). OCCL failover should not depend on tuned transport timeouts, so 20/7 is the reference configuration; the 16/7 runs in section 9 were the investigation. **Update 12-01: health probes (PR #3, GitHub #5) and follow-ups A-C (#7, #8, #9) implemented and validated at 20/7: 0.4-1.1 s of traffic lost per fault (section 13).** All results in section 13 are measured from the data-plane fault onset, excluding the switch apply time.

## 1. TL;DR

- OCCL-NET **1.1.4** (Oracle's NCCL net plugin) installs and loads cleanly under NCCL 2.30.7 on both hosts. Healthy busbw is **~600 GB/s**, about +3% over native NCCL (584 GB/s).
- **The stock 1.1.4 build does not survive a plane failure in our setup.** Failover to the sibling port itself works. Two bugs in its recovery ("rejoin"/fail-back) logic break it:
  1. **Black hole (link up, traffic dropped, e.g. a routing or ACL failure):** about 1 s after failover the failed QP is put back on the broken port. Rejoin checks only the local port state and a handshake over the *healthy* port, so it fails again after a full retry timeout, in a loop. Traffic is ~0 for the whole fault, and some cases hang.
  2. **Link down then up (RoCE):** after the link returns, the kernel re-adds the RoCEv2 GID at a different GID-table index (3 -> 4 and back). The plugin reuses the cached index, so every rejoin fails (ENODATA). The device is then left on failover permanently (no fail-back, ~-10% for the rest of the job).
  
  A third issue appeared once 2 was fixed. Right after link-up, the rejoin RTR blocks the proxy thread for ~22 s in `ibv_modify_qp` ETIMEDOUT retries while the host RoCE path re-converges, stalling traffic on the healthy ports too.
- **No NCCL/OCCL environment variable fixes this.** All variables the docs require were set (`NCCL_NET_FORCE_MERGE`, `NCCL_IB_QPS_PER_CONNECTION=1`, `NCCL_IB_RESILIENCY_PORT_FAILOVER=1`, `OCI_FRM_ENABLE=1`, the same build on both ranks). `PROBE_DELAY` also sets the rejoin interval, but raising it delays every failover by the same amount. Pairing the two ports of each NIC is fine for plane failover.
- **Fix:** two upstream-style PRs on `zhenggen-xu/occl-net` (section 8).
  - PR 1: re-resolve the RoCE GID index before the rejoin RTR.
  - PR 2: a new opt-in `OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS`, plus a link-up settle gate driven by the port-active event.
  
  The full unit-test suite passes (405 tests, 4 new). At 16/7 the patched plugin fails over with -11% to -15% busbw, holds stable during the fault, and fails back cleanly in all four fault types (section 9). At the default 20/7, every fault loses 179-210 s of traffic with either build, because detection depends on the transport timeout (section 6).
- **Health probes fix detection (section 13).** PR #3 plus follow-ups A (apply on post), B (shared path view) and C (probe deadline), with a 200 ms probe interval and a 200 ms `PROBE_DELAY`, at the default 20/7:

  | Fault | Traffic lost |
  |---|---|
  | ACL, 1 port | **1.1 s** |
  | ACL, 8 odd ports | **0.9 s** (from the last port) |
  | Link-down, 1 port | **0.5 s** |
  | Link-down, 8 odd ports | **0.4 s** (from the last port) |

  Fail-back takes 1 s after an ACL is removed and 3.4 s after a link-up. With PR #3 at its defaults the loss was 7.8-9.9 s.
- **ConnectX-8 timer floor.** Each RC retry takes at least 0.47 s for any `timeout` ≤ 16 (7.17 µs × 2^max(t, 16)). So 20/7 = 60 s per QP, and a 14/3 health probe = 1.88 s (section 13.2).
- **Fabric finding.** MSTP held each leaf server port in discarding for 20.3 s after link-up, which caused the 22-25 s fail-back delays. `spanning-tree portfast` + `bpduguard` cut fail-back to 3.3-5.5 s. It is now configured and **saved** on all 48 server ports of the 4 leaves (section 13.5).
- Side note: 1 of the early plugin runs aborted at teardown with `cudaErrorContained` (Xid 145/137/94 on server A) with no fault injected, the same signature seen with native NCCL.

## 2. OCCL-NET background

- OCCL-NET is Oracle's open-source NCCL/RCCL **network plugin** (`liboccl-net-ib.so`), loaded with `NCCL_NET_PLUGIN`. It keeps the application's NCCL. Source: https://github.com/oracle-samples/occl-net. Docs: https://docs.oracle.com/en-us/iaas/Content/Compute/References/hpc-occl-plugin.htm
- It is built for OCI's multi-planar GPU clusters. Features:
  - cross-plane congestion management (CIM/FRM steering, `OCI_FRM_ENABLE`);
  - automatic QP/device failover with probe, replay and rejoin (`NCCL_IB_RESILIENCY_PORT_FAILOVER`);
  - **Full NIC Backup**: `NCCL_NET_FORCE_MERGE` groups devices into GPU-local aliases with pre-connected warm standby QPs on the other members.
- Requirements: NCCL >= 2.24.3 for Full NIC Backup (up to 8 members per group on 2.30+). The plugin exports NET ABI v6-v12. The supported failure model is sequential, one-sided N-1 failures with reachable peer paths.
- It uses its own resiliency code (`src/transport/net_ib/p2p_resiliency.cc`), not NCCL's `PORT_RECOVERY`/`ALIVE_MSG_*`. Failure detection is still driven by RC transport retries (`NCCL_IB_TIMEOUT`/`NCCL_IB_RETRY_CNT`). Port async events are logged as "non-fatal" and do not trigger failover.

## 3. Test environment

| Item | Value |
|---|---|
| Hosts | Server A (rank 0), server B (rank 1): 8x B300, 8x CX-8 with each 800G port split 2x400G = 16 RoCE ports (`ib0..15`), FW 40.48.1000, DOCA/OFED 26.01 |
| Software | CUDA 13.0, torch 2.13.0+cu130, driver 580.159.04, NCCL 2.30.7 (`LD_PRELOAD`), OCCL-NET 1.1.4 (stock prebuilt) and PR build (section 8) |
| Fabric | Arista DCS-7060X6-64PE-F leaves, EOS 4.36.1F, 2 leaves per host (NIC1-4 / NIC5-8). Even ports (`ib0,2,..`) on `Et*/1`, odd ports on `Et*/5`; 2 rails, 1 plane. Even ports are treated as "plane A" and odd as "plane B". |
| Workload | 16-GPU bf16 allreduce loop (2 nodes x 8 GPUs), 256 MiB, busbw sampled every 2 s |
| Note | Both hosts are Kubernetes nodes (kubelet, volcano-vgpu-device-plugin). `/dev/shm` is only 512 MB, so each run starts by killing leftovers and removing `/dev/shm/nccl-*`. |

## 4. Installation and build

1. Prebuilt v1.1.4 (amd64):
   ```
   curl --fail --location --output liboccl-net-ib.so \
     'https://objectstorage.us-phoenix-1.oraclecloud.com/n/ax8lpwectatc/b/occl/o/net-plugin%2Famd64%2F1.1.4%2Fliboccl-net-ib.so'
   strings liboccl-net-ib.so | grep -F 'occl-net-ib version '     # occl-net-ib version 1.1.4
   ```
   Copied to `$WORKDIR/occl/` on both hosts (same sha256). `ldd` resolves every library.
2. Server B had lost `$WORKDIR` (host re-imaged as a k8s node). It was restored by copying the 18 GB venv, the NCCL 2.30.7 libs and the scripts from server A over host-to-host HTTP (~6 GB/s).
3. Build from source (for the fix). The hosts have no cmake, system CUDA toolkit, git or internet access:
   - Install the cmake 4.4.5 wheel (downloaded on the laptop) with `pip install --target occl/pytools`.
   - Use the CUDA 13 headers from the venv (`site-packages/nvidia/cu13`).
   - Copy googletest from the laptop into `third-party/googletest` for the unit tests.
   - Build:
     ```
     cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=<venv>/lib/python3.12/site-packages/nvidia/cu13 [-DOCCL_NET_IB_ENABLE_TESTS=ON]
     cmake --build build --target occl-net-ib-plugin [net_ib_unit_tests] -j 24
     ```
   - Output: `build/lib/liboccl-net-ib.so`, installed as `occl/liboccl-net-ib-pr.so` on both hosts (md5 `f5977632...`).
4. Enable per job (same on every rank): `NCCL_NET_PLUGIN=<path> NCCL_NET=IB`. Confirm in INFO: `Successfully loaded external network plugin`, `Using network IB`, 16 `NET/IB: [n] ibX` records, and (merge) `Made 8 GPU-local aliases for forced merge` / `Force-merge negotiated activeWidth=2 Q=1 logicalQps=2 physicalQps=4`. The `ncclCollNetPlugin_v*` dlsym failures and `Resiliency requires pre-posted receive work requests` are expected.

## 5. Configurations

Common: `NCCL_IB_HCA="=ib0,...,ib15" NCCL_IB_TC=106 NCCL_SOCKET_IFNAME=bond0`, RoCEv2 GID auto-selected, `NCCL_NET_PLUGIN=... NCCL_NET=IB NCCL_IB_RESILIENCY_PORT_FAILOVER=1 OCI_FRM_ENABLE=1`, `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET` (fault runs).

| Mode | Settings |
|---|---|
| Plain (default profile) | `NCCL_IB_QPS_PER_CONNECTION=4`; NCCL still builds 2-port virtual devices (`ib0+ib1`), since `NCCL_IB_MERGE_NICS` defaults to 1 in the code |
| **Full NIC Backup** (used for all fault tests) | `NCCL_IB_QPS_PER_CONNECTION=1 NCCL_NET_FORCE_MERGE="ib0,ib1;ib2,ib3;...;ib14,ib15"`, which groups the two ports of each NIC (plane A + plane B) |
| Timeouts | **20/7 = NCCL default** (`NCCL_IB_TIMEOUT`/`RETRY_CNT` unset) for the reference runs; 16/7 for the investigation runs |
| PR build | plus `OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS=120000` at 20/7 (must exceed the failure-detection time; 30000-60000 at 16/7) |

Faults on the server A leaves (`leaf A1/A2`), applied once traffic is flowing (about 20 s in) and removed after the hold:

| Fault | How |
|---|---|
| ACL black hole, one port | ACL `BH-ROCE` (`deny udp any any eq 4791`, `permit ip any any`) in+out on `Et5/5` (server A ib1) |
| ACL black hole, all odd | same on `Et5/5,6/5,7/5,8/5` of both leaves (8 ports) |
| Link down, one port | `shutdown` / `no shutdown` on `Et5/5` |
| Link down, all odd | `shutdown` on the 8 odd ports |

Metrics:
- **Stall** (sections 6, 9, 10) = fault start until the first sample at >= 80% of the degraded rate (the same definition as the native docs). This includes the switch apply time and the 2 s sampling granularity.
- **Lost** (section 13, and the re-based values below) = traffic lost from the data-plane fault onset, in equivalent seconds at zero throughput. The switch apply time is excluded; see section 13.1.
- **During fault** = average busbw while degraded.
- **Fail-back** = whether traffic returns to the primary ports after the fault is removed (`primaryFailback=1` records), and the longest sample gap at that point.

## 6. Results at the default 20/7 (reference)

Baseline (no fault, defaults):

| Run | Mode | busbw avg (GB/s) | Notes |
|---|---|---|---|
| `ctl_noplug` | native NCCL 2.30.7, no plugin | 584.1 | rc=0 |
| `base0` / `base1` | OCCL plain | 603.5 / 602.5 | `base0` rank 0 rc=1 from a teardown `cudaErrorContained` abort after the run completed |
| `merge0` | OCCL Full NIC Backup | 598.9 | rc=0 |

Fault runs (Full NIC Backup, 20/7, fault held 150 s):

"Detection waves" = when devices were marked failed (count), relative to fault start. "Stall" = fault start to traffic back at >= 80% of the degraded rate.

| Run | Fault (hold) | Build | Detection waves | Stall | After traffic resumed | Fail-back / end state |
|---|---|---|---|---|---|---|
| `occl_pr207_acl1` | ACL ib1 (150 s) | PR #1+#2, rejoin delay 120 s | +64 s (41), +132 s (14), +201 s (9) | **209 s** (resumed 54 s after ACL removal) | 571 GB/s (-4%) | clean, in 3 waves (+51, +101, +169 s after removal), 606 GB/s; teardown abort on server B (`cudaErrorContained`), so rc=124 |
| `occl_st207_acl1` | ACL ib1 (100 s) | stock 1.1.4 | +66 s (44) | **183 s** (resumed 78 s after removal) | 597 GB/s | 7 fail-backs **during** the fault (flapping), then full speed |
| `occl_pr207_aclall` | ACL 8 odd ports (100 s) | PR #1+#2 | +56 s (47) | **193 s** (resumed 68 s after removal) | 597 GB/s | 6 fail-backs, full speed |
| `occl_st207_sd1` | link-down ib1 (100 s) | stock 1.1.4 | +134 s (48), +203 s (16) | **209 s** | 532 GB/s (-10%) | **no fail-back**: 1920 RTR ENODATA, 128 exhausted (GID drift); 539 GB/s (-9%) to the end |
| `occl_pr207_sdall` | link-down 8 odd ports (100 s) | PR #1+#2, rejoin delay 120 s | +62 s (27), +130 s (373), +199 s (112) | **209 s** | 510 GB/s (-14%) | 288 QPs failed back (397 `GID index moved`) 145 s after the links returned, at the end of the run |

Conclusion at the default 20/7:
- **OCCL failover is not useful at default timeouts, with or without the fixes.** Detection comes only from RC retry exhaustion, in per-connection waves about 65-70 s apart. Every fault stalled traffic for 3-3.5 minutes, longer than the fault itself, the same as native NCCL at 20/7 (~200 s).
- The fixes change only what happens afterwards: no flapping during the fault, and no permanent loss after a link flap.
- To shorten the outage you need either a lower `NCCL_IB_TIMEOUT` (16/7 gives 10-26 s lost) or timeout-independent detection: PR #3 and follow-ups A-C (0.4-1.1 s lost, section 13).
- Re-based from the data-plane onset (section 13.1):

  | Run | Lost |
  |---|---|
  | `occl_st207_acl1` | 179 s |
  | `occl_pr207_acl1` | 203 s |
  | `occl_pr207_aclall` | 189 s (from the first port) |
  | `occl_st207_sd1` | 210 s |
  | `occl_pr207_sdall` | 207 s (from the last port) |

Other runs: `occl_pr207_sd1` and the stock all-odd runs were dropped to save time. At 16/7 the stock all-odd ACL run hung until the 600 s kill.

## 7. Source-code analysis: why stock failover does not hold

Repo `oracle-samples/occl-net` at `c6ef856` (1.1.4). Evidence comes from `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=NET` runs.

### 7.1 How it works (Full NIC Backup)

- Each connection has `Q` logical lanes. Each lane has a pre-connected QP on every group member (`physicalQps = lanes x members`), all in RTS from the start.
- There is one "probing" QP per device (local dev i to remote dev i) for control RDMA reads.
- On an error CQE (`RETRY_EXC_ERR`/`WR_FLUSH_ERR`), `ncclIbResiliencyHandleCompletionError` runs three steps:
  1. marks the device failed;
  2. `ReplaceQps` moves each affected lane to its next path ("Replacing logical lane ...");
  3. the sender probes the failed request (RDMA read of the receiver's completion record after `PROBE_DELAY`) and replays missing chunks on the new QP.
- In the background, `TryRejoinQps` runs every `PROBE_DELAY` (1 s) in three steps:
  1. `ibv_query_port() == ACTIVE`, then `RESET->INIT->ECE->RTR->RTS` and an RQ refill; publish local-ready;
  2. an RDMA read of the peer's ready mask over a **probing QP on a healthy device**;
  3. activate once both sides are ready. On the lane's primary path this moves traffic back (`primaryFailback=1`).

### 7.2 Finding 1: the "not traffic-ready" WARN is noise

`ReplaceQps` starts its candidate search at the lane's path 0, which is the failed QP itself, and logs `WARN Cannot replace QP ... (devState=1, qpState=0) is not traffic-ready` before taking the next candidate. `qpState=0` is `ncclIbResiliencyQpStateOk`, not IBV RESET, and `devState=1` is `Error`.

In the INFO run, `Cannot replace` = 229 and `Replacing logical lane` = 229, one-to-one, with 0 `Could not find a replacement`. The replacement itself works.

### 7.3 Finding 2: fail-back flapping on a black hole (root cause of the "no failover" stall)

The rejoin gate checks the local port (still ACTIVE under an ACL), the local QP transitions (which need no packets), and the peer-ready read, which goes over the *other*, healthy device. Nothing exercises the rejoined path before it is activated. So about 1 s after failover the black-holed QP becomes primary again, the next transfer hangs for a full retry timeout, and the device is marked failed again.

The INFO run at 16/7 shows the cycle every ~5 s for the whole fault: 229 failures, 458 rebuilds and 229 `primaryFailback=1`. With 64 connections per rank, some connection is always inside a timeout window, so the collective makes almost no progress.

The interval cannot be tuned separately (`ncclIbResiliencyQpRejoinCooldownNs()` returns `PROBE_DELAY`; the source comment says "User requested no extra tuning knobs"). There is no flap limit either: successful re-activation resets `failCount` to 0. At 20/7 every cycle costs a full ~35-70 s detection.

### 7.4 Finding 3: RoCE GID-index drift blocks fail-back after link-down

While the port is down, `Local port is not active` correctly holds the rejoin. After link-up, the RoCEv2 IPv4 GID came back at index 4 instead of 3 (`/sys/class/infiniband/ib1/ports/1/gids/3` became zeros). On the next flap it moved back from 4 to 3.

The plugin keeps `gidInfo.localGidIndex` from connection setup (`connect.cc`). Rejoin therefore fails with `ibv_modify_qp failed with 61 No data available ... local GID index 3, local GID ::` 16 times, then logs `Rejoin step RTR exhausted retry budget ... Leaving the QP on failover permanently` / `Device 1 moved to permanent error state`.

### 7.5 Finding 4: rejoin RTR right after link-up blocks the progress thread

With Finding 3 fixed, the first RTR after link-up returned `ETIMEDOUT` for ~22 s. A ping from ib1's address to the peer (logged every 0.2 s) showed the IP path coming back **~21-26 s after the host saw the port active**. The likely cause is RoCE route and neighbor resolution, but the cause is inferred.

The `ibv_modify_qp` wrapper retries ETIMEDOUT up to `NCCL_IB_MQP_RETRY_CNT`=34 times with a linearly growing sleep. It does this **synchronously on the proxy progress thread**, so traffic on the surviving ports also stopped: a 23 s busbw gap.

### 7.6 Plain mode

The plain run (striped geometry, 4 QPs x 2 devices, no standby paths) showed the same ~5 s flapping. It then stopped logging at ~+27 s and hung for good. This was not root-caused (it needs a TRACE build). Full NIC Backup is the mode Oracle documents for backup paths.

### 7.7 Environment variables: is something missing?

No. The INFO logs confirm the expected alias and negotiation records.

| Variable (source default) | Effect here |
|---|---|
| `NCCL_IB_RESILIENCY_PORT_FAILOVER` (1) | Already on. |
| `..._PORT_FAILOVER_MAX_ATTEMPTS` (1) | Only limits retries of a failed probe read. Probes did not fail. No effect. |
| `..._PORT_FAILOVER_PROBE_DELAY` (1000 ms) | Also the rejoin interval. Raising it stops the flapping, but it delays every failover replay by the same amount. Not usable. |
| `NCCL_IB_RETURN_ASYNC_EVENTS` (1) | Already on. Port events are logged as non-fatal only. |
| `NCCL_IB_MERGE_NICS` (**1 in code**; the README says 0) | Doc bug. 0 disables forced groups. |
| `NCCL_IB_MQP_RETRY_CNT` / `_SLEEP_MSEC` / `_ALL` (34 / 100 ms / 0) | Undocumented. These drive the blocking retries of Finding 4. |
| `NCCL_IB_TIMEOUT` / `NCCL_IB_RETRY_CNT` (20 / 7) | Set the detection time only. |

On grouping: the docs' "a second port on the failed physical NIC is not an independent backup" is about whole-NIC failures. For plane (port or fabric) failures the same-NIC even/odd pair is a valid backup, and failover onto it works.

Why it works for Oracle (inference): their documented fault model is NIC or link loss, where the port leaves ACTIVE and the rejoin gate holds. A silent black hole is the case the rejoin logic does not cover, and the GID drift may not occur on their RoCE/IB setups.

## 8. Fix and PRs

Opened against `zhenggen-xu/occl-net` (`main` = upstream `c6ef856`). The two PRs are independent, merge cleanly in either order, and are signed off per the repo's CONTRIBUTING (OCA).

| PR | Change | Versioning |
|---|---|---|
| [PR #1](https://github.com/zhenggen-xu/occl-net/pull/1): `fix(resiliency): re-resolve RoCE GID index before QP rejoin RTR` | New `occlIbResiliencyRefreshLocalGidIndex()`. Before the rejoin RTR on RoCE, re-run `ncclIbGetGidIndex()` and adopt the new index only if it still holds the connected GID. A lookup error is counted as a rejoin failure at a new `GID` stage. Unit test `QpRejoinRefreshesMovedRoceGidIndex` (moved, unchanged, different GID, lookup/query errors, IB skip). Troubleshooting row. | patch |
| [PR #2](https://github.com/zhenggen-xu/occl-net/pull/2): `feat(resiliency): add OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS and wait for link-up to settle` | (a) New opt-in env var (unset = old behavior): the minimum interval between rejoin attempts; peer-ready polling stays on `PROBE_DELAY`. (b) `ncclIbDev::portActiveNs`, written by the async-event thread on `IBV_EVENT_PORT_ACTIVE`; rejoin waits until the port has been active for the same delay. README "Rejoin timing" section, troubleshooting rows, and unit tests `LoadsRejoinDelayParameter`, `QpRejoinDelayAndLinkUpSettle`, `AsyncThreadRecordsPortActiveTime`. | minor (new opt-in variable) |

Health-probe PRs (section 13), stacked on PR #2:

| PR | Change |
|---|---|
| [#5](https://github.com/zhenggen-xu/occl-net/pull/5) PR #3: health probes | Dedicated RC probe QPs per device and connection, a health thread, forced failover on DOWN, rejoin gated on UP, responder repair after a link flap |
| [#7](https://github.com/zhenggen-xu/occl-net/pull/7) A: apply on post | `ncclIbIsend`/`ncclIbIrecv` apply a pending DOWN before posting (apply lag up to 7.5 s, now 0.5 s) |
| [#8](https://github.com/zhenggen-xu/occl-net/pull/8) B: shared path view | Each probe reads the peer's view of every path (port-down bit, failure streak). The peer of a link-down acts in about 0.03 s instead of about 5.7 s, and fail-back needs both sides to agree |
| [#9](https://github.com/zhenggen-xu/occl-net/pull/9) C: probe deadline | `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_DEADLINE_MS` (default 250): an outstanding probe counts as failed after the deadline and once per interval after that. Black-hole detection drops from 5.7 s to 0.6 s |

- All of them are merged into the `test` branch (#3, #4, #6, #10, #11, #12). The `test` tree is identical to the tree tested on hardware.
- Design doc: [health-probe-design.md](health-probe-design.md)

Unit tests (built on server A):
- PR 1 alone: `p2p_resiliency` 68/68, `common` 30/30.
- PR 2 alone: 69/69 and 31/31.
- Both: **all 29 unit-test binaries, 405 tests, pass**.
- PR #1 + #2 + #5 + #7 + #8 + #9: **30 binaries, 426 tests, pass**.

The patch went through 3 iterations on hardware:
- **rj:** rejoin-delay knob that also slowed peer-ready polling, plus the GID fix.
- **rj2:** settle gate by polling `ibv_query_port` every 100 ms. Rejected: with ~500 failed QPs per process this cut busbw during an all-odd link-down from ~510 to ~150 GB/s, because query_port on RoCE goes to firmware.
- **rj3 / final:** event-driven `portActiveNs`. Peer-ready pacing is decoupled; otherwise a QP whose peer was not ready at the first read failed back one full delay late, which happened to 2 QPs at 16/7.

Recommended setting with the fix: `OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS` well above the failure-detection time. At 20/7 detection is ~35-70 s, so use 120000; at 16/7, use 30000-60000. During a long black hole, each rejoin attempt costs one detection stall, so the stalled fraction is about detect / (detect + delay). Fail-back follows the delay after the path recovers.

## 9. Investigation runs at 16/7 (history)

Stock 1.1.4 (ACL, fault ~+40 s; WARN logs):

| Run | Fault / hold | Result |
|---|---|---|
| plain, 1 port | ib1 / 50 s | marked failed ~+4 s, flapping, then a **permanent hang** even after ACL removal; killed after ~4 min |
| merge, 1 port | ib1 / 50 s | flapping every ~5 s (Finding 2), so ~0 GB/s for the whole ACL; full speed ~5 s after removal |
| merge, 1 port | ib1 / 100 s | same, 108 s stall; rc=0 |
| merge, all odd | 8 ports / 60 s | stall, **never recovered** after removal; killed at 600 s (rc=124) |
| merge, link-down 1 port (`occl_sd1_m_info`) | ib1 / 50 s | stall 13.0 s, then 519 GB/s (-13%); **no fail-back** (RTR ENODATA x16, permanent); 534 GB/s (-10%) to the end |

Patched builds (merge, INFO logs; fault applied once traffic flows):

| Run | Build / rejoin delay | Fault (hold) | Stall | During fault | Fail-back | After |
|---|---|---|---|---|---|---|
| `occl_rj_acl1_m` | rj / 60 s | ACL ib1 (50 s) | 14.9 s, single failover | 521 (-11%), stable | clean, max gap 2 s | 579 |
| `occl_rj_aclall_m2` | rj / 60 s | ACL 8 odd (45 s) | 30.3 s (includes ~13 s ACL rollout on 2 leaves) | 509 (-15%), no flapping | clean, max gap 2 s | 598 |
| `occl_rj_sd1_m` | rj / 1 s (default) | link-down ib1 (50 s) | 13.4 s | 510 (-12%) | works (`GID index moved 4 -> 3`), but a **23 s stall** (Finding 4) | 570 |
| `occl_rj2_sd1_d30` | rj2 / 30 s | link-down ib1 (50 s) | 13.8 s | 506 (-15%; polling dip after +30 s) | clean, max gap 2 s | 602 |
| `occl_rj2_sdall_d30` | rj2 / 30 s | link-down 8 odd (50 s) | 19.0 s | **375 (-37%)**: polling dip, which is why rj2 was rejected | clean | 604 |
| `occl_rj3_sdall_d30` | rj3 / 30 s | link-down 8 odd (50 s) | 23.2 s | 504 (-15%), stable | clean: 512 fail-backs, 0 `modify_qp` failures; ~10 s partial dip | 603 |

Notes:
- `occl_acl1_m_info` (stock, INFO) was not a valid failover measurement: INFO init took ~95 s, so the ACL was applied before traffic started. It was used only for the event counts in Findings 1 and 2. `run.sh` now waits for 8 busbw samples before injecting a fault.
- One `occl_rj_aclall_m` attempt was invalid because the laptop lost VPN and the switch commands never ran (switches verified clean afterwards).

## 10. Comparison with native NCCL 2.30.7 (no plugin)

Native numbers come from the native NCCL docs ([acl-blackhole-tests.md](../native-nccl/acl-blackhole-tests.md), [port-down-tests.md](../native-nccl/port-down-tests.md), [port-down-all-odd-repeat.md](../native-nccl/port-down-all-odd-repeat.md)). Native used `PORT_FAILOVER=1`, `PORT_RECOVERY=0` and 4 QPs.

| Case | Native NCCL 2.30.7 | OCCL 1.1.4 stock | OCCL + PR #1/#2 | OCCL + all PRs (#1, #2, #5, #7-#9), 20/7, 200/200 (lost from onset) |
|---|---|---|---|---|
| Healthy busbw | 584 GB/s | ~600 GB/s (+3%) | ~600 GB/s | 590-602 GB/s |
| ACL, 1 port, 16/7 | stall 7-14 s (4 QPs), -7%; 1 QP ~12-17 s | flapping: ~0 GB/s for the whole fault | stall 14.9 s, -11%, clean fail-back | **1.1 s** (at 20/7), -11%, fail-back 1 s |
| ACL, 8 odd ports, 16/7 | ~19 s, -14% (recovery off); hung with recovery on | hang, killed at 600 s | 30 s (includes 13 s of ACL rollout), -15%, clean fail-back | **0.9 s** from the last port (at 20/7), -15% |
| Link-down, 1 port, 16/7 | ~16-17 s, -7% (recovery off) | 13 s, -13%, **no fail-back** (GID drift) | 13.4-13.8 s, -12% to -15%, fail-back OK (clean with the settle gate) | **0.5 s** (at 20/7), -11%, fail-back 3.4 s after link-up |
| Link-down, 8 odd ports, 16/7 | ~20-25 s, -14%; one teardown abort | not run | 23 s, -15%, clean fail-back | **0.4 s** from the last port (at 20/7), -14%, fail-back 3.3 s |
| Any fault at default 20/7 | first failover +67 s, stall ~200 s, one `ncclRemoteError`, one hang | stall 183-209 s; ACL: flapping; link-down: no fail-back | stall 193-209 s; clean fail-back | 0.4-1.1 s |
| Fail-back after repair | unreliable with `PORT_RECOVERY=1` (hangs/aborts), so it is run off and the job restarted | broken (flapping or permanent) | clean in all runs | clean in all runs; both sides agree before failing back |

Without health probes, the same transport timeout bounds failure detection for both stacks, and OCCL's advantages are the small throughput gain and reliable return to full bandwidth (with the fixes). With PR #3 and follow-ups A-C, detection no longer depends on `NCCL_IB_TIMEOUT`: 0.4-1.1 s of traffic is lost at the default 20/7. The native NCCL column was measured from the switch command (stall definition), so it includes the switch apply time.

Related: a full OCCL overview (problems, design, congestion-aware steering, benefits, gaps, RCCL compatibility) is in [overview.md](overview.md).

## 11. Open items

1. Upstream the PRs (#1, #2, #5, #7, #8, #9) to `oracle-samples/occl-net` (needs the OCA). Also report the `NCCL_IB_MERGE_NICS` README default bug and the plain-mode hang.
2. Decide the health-probe defaults: the tested 200 ms interval and 200 ms `PROBE_DELAY` versus the current 500 ms and 1 s (design doc, open question 1).
3. Done on the 4 leaves (48 server ports, saved; 13.5). Also add `spanning-tree portfast` + `bpduguard` to the leaf configuration template so new and rebuilt leaves get it.
4. Optional: UD heartbeats shared per port pair (design doc, section 11) for simpler recovery and ECMP coverage.
5. Root-cause the plain-mode hang with a TRACE build.
6. Investigate the sporadic teardown abort on server A (Xid 145/137/94; also seen with native NCCL).

## 12. Logs and files

- Host logs: `$WORKDIR/results/loop_occl_*_rank{0,1}.log`. Local copies are in `/tmp/w/lg`.
- Helper scripts in `/tmp/w`:
  - `run.sh` (fault types `1`, `all`, `s1`, `sall`), `batch207.sh`;
  - `st.py` (stall/throughput/event metrics), `an.py`;
  - `env_*.sh`, `sw.exp`.
- Patch: `/tmp/w/occl/occl-rejoin.patch`. PR branches: `/tmp/occl-fork` (`zxu/occl-rejoin-gid-index`, `zxu/occl-rejoin-delay-settle`).
- PR build on the hosts: `$WORKDIR/occl/liboccl-net-ib-pr.so`. Source trees and builds: `$WORKDIR/occl/prsrc/{a,b,c}`.
- Switch ACLs and shutdowns are removed after every run. The switch config was never saved.

## 13. Health probes: PR #3 and follow-ups A-C at the default 20/7

### 13.1 Measurement (switch apply time excluded)

**Onset markers**
- **Link-down:** the host's `IBV_EVENT_PORT_ERR`. It arrives within 0.15 s of the leaf's `LINEPROTO-5-UPDOWN` log. Hosts and leaves are NTP-synced, and the two hosts agree to 0.1 ms.
- **ACL:** the moment the all-reduce stopped completing iterations. Each busbw line is printed at an iteration completion, so the edges of a stall are exact to about 1 ms. ACLs leave no host or leaf log.
- **Later ports of a multi-port ACL:** each port's first health DOWN minus the detection delay calibrated on the first port.

**Leaf rollout.** The leaf applies a change one interface at a time:
- ACL in+out: about 1.2-1.4 s per interface (8 ports over 10.6 s on the 2 leaves);
- shutdown: about 0.5-1 s per interface (8 ports over 4-5 s).

Multi-port results are given from the last port's onset.

**Metrics**
- **Lost:** the sum over the 2 s windows of (window length - iterations x degraded iteration time), from the onset. It is the equivalent number of seconds at zero throughput.
- **First resume:** the end of the stalled window.
- **Recovered:** the end of the last impaired window.
- **Fail-back:** timed from `PORT_ACTIVE` for link-down, or from health UP for an ACL (the ACL removal time is not observable).
- Tool: `/tmp/w/st3.py TAG {acl|sd}`.

### 13.2 ConnectX-8 retransmission timer (measured)

Measured with `/tmp/w/tl/tmo.c`: an RDMA READ from server A ib1 to a non-existent QPN on server B ib1 (the peer NIC drops it silently), timed until `IBV_WC_RETRY_EXC_ERR`. FW 40.48, `local_ca_ack_delay` 16.

| `timeout` | Nominal per try | Measured per try |
|---|---|---|
| 8, 10, 12, 13, 14, 15, 16 | 1 ms - 268 ms | 0.47 s (±0.067) |
| 17 | 0.54 s | 0.94 s |
| 18 | 1.07 s | 1.88 s |
| 20 | 4.29 s | 7.5 s |

- Fit: T_try = 7.17 µs × 2^max(timeout, 16). A QP fails after (retry + 1) × T_try.
- Data QPs at 20/7: **60 s**. At 16/7: 3.75 s.
- Health probe at 14/3: **1.88 s**. With N = 3 failures, that is about 5.6 s; lowering the probe timeout cannot help.

### 13.3 Results

The leaf ports were made spanning-tree edge ports after the `pr3c` runs (13.5). "200/200" = 200 ms probe interval and 200 ms `PROBE_DELAY`.

| Run | Build, settings | Fault | DOWN after onset | Lost | Recovered | During fault | Fail-back |
|---|---|---|---|---|---|---|---|
| `pr3c_acl1` | PR #3, defaults | ACL ib1 | +5.8 s / +5.7 s (server A/server B) | 9.9 s | +9.9 s | -11% | 2.3 s after UP |
| `pr3c_aclall` | PR #3, defaults | ACL 8 odd | +5.7-5.9 s per port | 8.7 s from the last port (19.3 s over the 10.6 s rollout) | +8.7 s | -14% | 12.3 s (removal rollout) |
| `pr3c_sd1` | PR #3, defaults | link-down ib1 | local +0.00 s, peer +5.7 s | 8.5 s | +9.5 s | -10% | **25.1 s** after link-up |
| `pr3c_sdall` | PR #3, defaults | link-down 8 odd | local ≤ 0.05 s, peer +4.9-5.9 s | 7.8 s from the last port (12.8 s over 5 s) | +8.8 s | -14% | **25.4 s** after the last link-up |
| `pr3d_sd1` | PR #3, defaults, portfast | link-down ib1 | as `pr3c` | 8.6 s | +9.6 s | -10% | **5.1 s** |
| `pr3d_sdall` | PR #3, defaults, portfast | link-down 8 odd | as `pr3c` | 8.8 s from the last port | +9.8 s | -15% | **5.5 s** |
| `pr3t_acl1` | PR #3, 200/200, portfast | ACL ib1 | +5.7 s | 6.8 s | +6.8 s | -11% | 1.1 s after UP |
| `pr3t_sd1` | PR #3, 200/200, portfast | link-down ib1 | local +0.00 s, peer +5.7 s | 6.7 s | +6.7 s | -11% | 3.4 s |
| **`prc_acl1`** | PR #3 + A + B + C, 200/200, deadline 250 ms, portfast | ACL ib1 | **+0.6 s** on both | **1.1 s** | +1.1 s | -11% | 1.0 s after UP |
| **`prc_aclall`** | same | ACL 8 odd | **+0.5 s** per port | **0.9 s** from the last port (4.2 s over the 10.6 s rollout) | +0.9 s | -15% | 11.0 s (removal rollout) |
| **`prc_sd1`** | same | link-down ib1 | local +0.01 s, **peer +0.03 s** | **0.5 s** | +1.0 s | -11% | 3.4 s |
| **`prc_sdall`** | same | link-down 8 odd | local ≤ 0.01 s, peer +0.02-0.04 s | **0.4 s** from the last port (3.7 s over 4.1 s) | +0.4 s | -14% | 3.3 s |

- **DOWN-to-forced-failover apply lag** (p90 / max):
  - `pr3c`: up to 7.0 / 7.5 s on the link-down side, and 1.8-2.3 / 3.2 s in black holes;
  - `pr3t`: 0.75 / 1.0 s;
  - `prc`: 0.3-0.45 / 0.5 s.
- **Who declared the paths DOWN in `prc_sdall`:**
  - server A: 384 by its own port down, 92 by deadline misses, 36 by "peer reports its probes failing";
  - server B: 368 by "peer reports its port down", 120 by deadline misses, 24 by "peer reports its probes failing";
  - on 2 ports the deadline declared DOWN 0.2-0.4 s before the host's `PORT_ERR`.
- **Healthy busbw:** 590-602 GB/s in all builds.
- **Safeguards:** no run hit the all-devices-DOWN guard or the per-minute cap. Every path came back UP and failed back on both hosts.

### 13.4 Timing math

The full derivation is in the design doc, section 6.

**Detection** (I = interval, N = 3, D = deadline):
- PR #3: U(0, I) + N × 4 × 0.47 s ≈ 5.6-6.1 s.
- With C: U(0, I) + D + (N - 1) × I ≈ 0.65-0.85 s at I = 0.2 s.
- Local link-down: `PORT_ERR` + one tick.
- Peer of a link-down, with B: ≤ I + one tick.

**Stall** ≈ the latest per-connection failover (later side's DOWN + apply lag) + the replay (`PROBE_DELAY`, plus CTS round trips). Example, `pr3c_acl1`:
- first DOWN +5.7 s, last DOWN +6.9 s;
- last forced failover +9.0 s;
- traffic resumes +9.9 s.

With A-C: DOWN +0.6 s, last failover +1.0 s, resume +1.1 s.

**Fail-back**
- After an ACL is removed: ≤ 0.47 s (the outstanding probe's retransmission) + (N - 1) × I + rejoin cadence + peer-ready read, giving 1-2.3 s.
- After a link-up: leaf forwarding (20.3 s without portfast), then the requester rebuild (2 s back-off) + N × I + rejoin, giving 3.3-5.5 s with portfast.

### 13.5 Spanning tree on the leaf server ports

**Finding**
- `Et5/5` (and the other server ports) on `leaf A1/A2` are `switchport access vlan 100` under `spanning-tree mode mstp`, with no portfast.
- After every link-up the leaf kept the port in **discarding for 20.3 s**, then auto-detected it as an edge port. Example: `LINEPROTO up 05:40:46.784`, `discarding -> learning -> forwarding 05:41:07.059/.061`.
- During that window the host could not resolve the next hop, so RTRs returned ETIMEDOUT. This was the "~22 s host RoCE re-convergence" seen in findings 4 and in PR #2.
- VLAN 100 has only server ports and the SVI, no trunks, and 0 BPDUs received. STP is still the only loop protection for it, though: each NIC has both of its ports in it, and no storm-control is configured.

**Change.**
- 12-01 ~06:22 UTC: applied in the running-config on `Et5/5`, `Et6/5`, `Et7/5`, `Et8/5` of `leaf A1/A2` (the test ports).
- 12-01 ~07:35 UTC: extended to **all 12 server access ports (VLAN 100: `Et1/1`-`Et4/1`, `Et5/1`-`Et8/5`) on all 4 leaves**, `leaf A1/A2` and `leaf B1/B2`, and **saved**:

```
interface Ethernet5/5            ! likewise Et1/1-4/1 and Et5/1-8/5 on all 4 leaves
   spanning-tree portfast        ! shown as "spanning-tree portfast edge"
   spanning-tree bpduguard enable
```

- **Before applying:** all 48 ports showed 0 BPDUs received (`show spanning-tree counters`), so bpduguard cannot trip on them.
- **Verified:** all 48 ports show `P2p Edge (portfast)` and forwarding, and none is err-disabled.
- **How it was saved (only these lines).** The running-configs also held another team's unsaved monitoring changes (an EOS daemon, an sFlow destination and a control-plane ACL). A `write memory` would have persisted those too, so instead:
  1. backed up `flash:startup-config` to `flash:startup-config.bak-pre-stp-20261201`;
  2. downloaded it and inserted the two lines at the end of the 12 server-port stanzas (+24 lines per leaf);
  3. uploaded it and ran `copy flash:startup-config.stp-new startup-config`.
  
  Afterwards `show running-config diffs` shows no spanning-tree lines on any leaf; only the other team's changes remain unsaved.
- `errdisable recovery cause bpduguard` (60 s) was already configured. `Et65` on leaf A1 is err-disabled for `interface-speed`; that predates this work.
- Effect: fail-back after link-up dropped from 25.1-25.4 s to 5.1-5.5 s (PR #3 defaults) and to 3.3-3.4 s (200/200).
- Recommendation: put `portfast` + `bpduguard` in the leaf template for all server-facing ports (even `Et*/1` ones too). Do not use `spanning-tree mode none` or `bpdufilter`.

### 13.6 Logs and tools

- Logs: `/tmp/w/lg/occl_{pr3c,pr3d,pr3t,prc}_{acl1,aclall,sd1,sdall}_{r0,r1}.log` and `.out`, plus `batch_pr3c.log`, `batch_pr3d.log`, `batch_prc.log`.
- Plugins on both hosts:
  - `$WORKDIR/occl/liboccl-net-ib-pr3.so` (PR #1 + #2 + #3, md5 `e0755134...`);
  - `liboccl-net-ib-prc.so` (PR #1 + #2 + #3 + A-C, md5 `db3b1a86...`, built from the tree now in `test`).
- Environments:
  - `env_pr3_207.sh` (PR #3 defaults);
  - `env_pr3t_207.sh` (+ 200/200);
  - `env_prc_207.sh` (prc plugin, 200/200, deadline 250).
- Scripts:
  - `run_pr3.sh`, `batch_pr3{c,d}.sh`, `batch_prc.sh`;
  - analyzers `st3.py` (onset-based) and `sum_pr3.sh` (old definition);
  - `tl/tmo.c` (timer measurement);
  - `stp_on.txt` and `chk_stp*.txt` (switch change and checks).

