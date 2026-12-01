# CX-8 dual-plane failover on the RoCE backend: motivation, options and test plan

**Scope:** can we get multi-plane (dual-plane) failover behavior on the GPU RoCE backend **with today's cabling**, by treating the two 400G ports of each ConnectX-8 NIC as two planes? This page covers the motivation, the current server facts, the candidate solutions and the decisions we made for Arista-based fabrics, and the detailed test plan. Results live in the companion pages listed at the end.

**Test hosts:** `server A`, `server B` (8x B300 each). **Fabric:** Arista leaf switches (`leaf A1/A2` for server A, `leaf B1/B2` for server B).

---

## 1. Motivation

- Each CX-8 NIC exposes **2x400G ports** (breakout of the 800G NIC). Today they are cabled as **2 rails, 1 plane**: `ibEven` and `ibOdd` of one NIC are independent 400G ports with their own IPs, and nothing maps one to the other.
- We want to know what happens to a training job when **one "plane" fails** and whether the job can continue at reduced bandwidth rather than abort. Targets:
  1. Simulate two planes without re-cabling: `ibX` with X even = plane A, X odd = plane B.
  2. Cover **local failure** (link down on the sender), **receive-side/remote failure** (the peer's port or its leaf), and **fabric routing failure** (link up, packets silently dropped, "black hole").
  3. Measure stall time, degraded bandwidth and recovery, and find the NCCL/FW settings needed.
- A failure that keeps the link up (ACL, routing fault, bad ECMP next hop) is the hard case: no link event reaches the host, so detection depends on timers.

## 2. Current server facts (collected 2026-11-18, identical on both hosts)

| Item | Value |
|---|---|
| GPUs | 8x NVIDIA B300 SXM6 per node, driver 580.159.04, CUDA 13.0 |
| RoCE backend NICs | `ib0..ib15`: 16 ports at 400G (Ethernet link layer, RoCEv2), MTU 9000 on host, 9100 on switch |
| CX-8 FW | 40.48.1000 (board NVD0000000072), MFT 4.35.0-159, OFED internal 26.01-1.0.0 |
| Other devices | `mlx5_0`/`mlx5_2` are CX-7 (FW 28.49.1014); `ib16..19` are 100G CX-7, down and excluded from NCCL |
| OS | Azure Linux 3.0, kernel 6.6.143 |
| NIC layout | Each CX-8 is one PCI device with 2 functions: `ib0`=f3:00.0, `ib1`=f3:00.1, `ib2`=e3:00.0, `ib3`=e3:00.1, ... Each function is a separate 400G netdev and IB device. |
| IPs | `ib0..7` in one /24, `ib8..15` in another /24 (one subnet per leaf) |
| NCCL | 2.29.7 loaded by the torch 2.13.0+cu130 venv (torch reports 2.28.9 as its build-time version); 2.30.7 installed side by side (`LD_PRELOAD`) because it contains the software port-failover feature |
| Baseline NCCL env | `NCCL_IB_GID_INDEX=3`, `NCCL_IB_TC=106` (DSCP 26), `NCCL_IB_QPS_PER_CONNECTION=4`, `NCCL_IB_HCA` = `ib0..ib15` |

**Switch side** (Arista DCS-7060X6-64PE-F, EOS 4.36.1F): host-facing ports are 400g-4, mtu 9100, `switchport access vlan 100`, `qos trust dscp`, `service-profile ai-scheduler`, ECN on uc-tx-queue 3. LLDP mapping: `ibEven` = `Et*/1`, `ibOdd` = `Et*/5` (ports `Et5..8`); both ports of one NIC land on the same leaf. Server A ib0-7 are on `leaf A1` and ib8-15 on `leaf A2`; server B is the same layout on `leaf B1/B2`.

**NCCL behavior:** NCCL fuses the two ports of each NIC into one virtual device by default (`NCCL_IB_MERGE_NICS=1`), so each rank sees 8 merged devices with 2 ports each.

### FW (mlxconfig) state

| Parameter | Current | Meaning |
|---|---|---|
| `NUM_OF_PLANES_P1` / `P2` | 1 / 0 | Multiplane not enabled (0 = not planarized; 1 is documented as reserved) |
| `NUM_OF_PF` | 2 | 2 PFs per NIC, both `PORT_OWNER=True` |
| `LOAD_BALANCE_MODE_P1/P2` | TRANSPORT (2) | Options: NO_BALANCING (1), TRANSPORT (2), PACKET_STEERING (3); only relevant with planes |
| `MULTI_PORT_VHCA_EN` | False | No multi-port vhca capability (needed for LAG/multiport) |
| `LAG_RESOURCE_ALLOCATION` | DEVICE_DEFAULT | Alternatives: PRE_ALLOCATION, PRE_ALLOCATION_QA |
| `ROCE_ADAPTIVE_ROUTING_EN` | False | RDMA adaptive routing disabled |
| `SRIOV_EN` / `NUM_OF_VFS` | True / 16 | |
| `LINK_TYPE_P1/P2`, `ROCE_CONTROL` | ETH, ROCE_ENABLE | |

## 3. Possible solutions

| Option | Where | What it needs | Fits our Arista fabric? |
|---|---|---|---|
| **HW LAG / multiport bond** | NIC FW | Bonds the two ports into one device | **No.** We need dedicated ports with their own IPs. |
| **RoCE adaptive routing** (`ROCE_ADAPTIVE_ROUTING_EN`) | NIC + switch | Spectrum switches with AR support; not plane failover | **No.** |
| **HW multiplane** (`NUM_OF_PLANES_P1=2`, `LOAD_BALANCE_MODE`) | NIC FW | Public recipe for a CX-8 "2 planes / hwplb" profile: `NUM_OF_PF=2`, `NUM_OF_PLANES_P1=2`, `LAG_RESOURCE_ALLOCATION=1`, `ROCE_ADAPTIVE_ROUTING_EN=1`, `SRIOV_EN=1`, `NUM_OF_VFS=1`, `USER_PROGRAMMABLE_CC=1`, `TX_SCHEDULER_LOCALITY_MODE=2`, `LOAD_BALANCE_MODE_P1=2`; FW reset required (inferred). | **Unconfirmed.** The public profile assumes a Spectrum-X fabric with adaptive routing. Not applied; open questions in section 6. |
| **DOCA XPlane (OVS-DOCA multiplane)** | NIC + DOCA platform | Spectrum-X (`spx-ra`), FW >= 40.48.1000, `NUM_OF_PF` and `NUM_OF_PLANES` of 4 | **No.** Requires Spectrum-X. |
| **NCCL software port failover** | NCCL (vendor agnostic, plain verbs) | `NCCL_IB_RESILIENCY_PORT_FAILOVER=1` on NCCL 2.30.x+; no FW or switch change | **Yes.** This is what we test. |

How NCCL software failover works (from `src/transport/net_ib/p2p_resiliency*` in NVIDIA/nccl): failure is detected from QP completion errors (`IBV_WC_RETRY_EXC_ERR` / `WR_FLUSH_ERR`, not from async link events), a probe (RDMA Read on a healthy device) finds which messages the receiver already got, and the unfinished requests are replayed on QPs of the surviving device. An optional recovery handshake (alive messages) can bring the failed device back. Only one failed device per communicator is supported.

## 4. Decisions

1. **Do not pursue HW LAG or RoCE adaptive routing** on this fabric (reasons above).
2. **Do not pursue DOCA XPlane**: it needs Spectrum-X, we run Arista.
3. **HW multiplane stays a to-do with NVIDIA.** Nothing was changed in FW. The recipe above is the starting point, and it is not known whether multiplane works without adaptive routing or on non-Spectrum switches.
4. **Test NCCL software failover on the existing 2-rail/1-plane topology** with the black hole injected on the switch. It needs no FW change and gives the "continue at reduced bandwidth" behavior sooner. This also yields tuning guidance for `NCCL_IB_TIMEOUT` / `NCCL_IB_RETRY_CNT`.
5. **Fault injection happens on the Arista leaf**: ACL `deny udp any any eq 4791` (black hole, link stays up) and port `shutdown` (link down). Test changes are never saved, so a switch reload also clears them. The one saved change is the spanning-tree edge-port fix (2026-12-01, section 10).

## 5. Detection model

- **Local link down:** the NIC raises a port event. (Observed later: NCCL logs it as non-fatal and still waits for the QP retries.)
- **Remote/receive-side failure or fabric black hole:** the link stays up on the sender, no ACKs return, and the QP retransmits up to `retry_cnt` and then errors with `RETRY_EXC`. Without failover NCCL aborts.
- **Knobs:**
  - `NCCL_IB_TIMEOUT` (per-try timeout = 4.096 us x 2^N) and `NCCL_IB_RETRY_CNT` (0-7). The nominal detection time is 4.096 us x 2^T x (R+1); the default T=20, R=7 gives ~34 s. **Measured on CX-8:** a try takes 7.17 us x 2^max(N, 16), so 20/7 = 60 s per QP (section 10).
  - `NCCL_IB_QPS_PER_CONNECTION` (4 today), `NCCL_IB_MERGE_NICS`.
  - `NCCL_IB_RESILIENCY_PORT_FAILOVER`, `NCCL_IB_RESILIENCY_PORT_RECOVERY`, `..._RECOVERY_ALIVE_MSG_BATCH_SIZE`, `..._RECOVERY_ATTEMPTS_MAX`.

## 6. Open questions for NVIDIA

1. For a CX-8 with 2x400G, is a plane a physical port, or are the 2 planes carved out of one 800G port? Which port does `NUM_OF_PLANES_P1=2` refer to?
2. What does the OS see after enabling multiplane (RoCE devices, netdevs, IPs/GIDs)?
3. Minimum FW/OFED/NCCL versions; does NCCL need anything beyond `NCCL_IB_HCA`?
4. How does the NIC detect a black-holed plane while the link is up, and what are the timers (per `TRANSPORT` vs `PACKET_STEERING`)?
5. Is multiplane supported on non-Spectrum switches with plain ECMP?

## 7. Test plan

Run in a maintenance window; one NIC pair first; 16-GPU `all_reduce` loop at 256 MiB, 2 s throughput samples with UTC timestamps (see the baseline page for the setup).

| # | Test | Method | Expectation / what to record |
|---|---|---|---|
| T0 | Baseline | Healthy allreduce loop and size sweep | ~580 GB/s loop busbw; see [baseline](baseline.md) |
| T1 | Negative control | Black hole one port with no failover enabled | Job stalls, then aborts; record time to error |
| T2 | ACL black hole, one port | ACL on `Et5/5` (server A ib1) with failover on; sweep `IB_TIMEOUT`/`RETRY_CNT` | Stall time, degraded busbw, job survives; see [ACL tests](acl-blackhole-tests.md) |
| T3 | ACL black hole, all odd ports | ACL on `Et5/5,6/5,7/5,8/5` on both leaves of server A | Same measures, plus behavior with only 8 of 16 ports left |
| T4 | Remove the fault | Delete the ACL / `no shutdown` | Does bandwidth fail back, how fast, is it clean? Recovery tunables: batch size, attempts max |
| T5 | Remote/receive-side failure | Fault on the **Server B** side (`leaf B1`) instead of server A | The sender (server A) detects via retries only, with no local link event |
| T6 | Local link down | `shutdown` on the switch port (one port and all odd ports) | Does NCCL react faster to the link event? See [port-down tests](port-down-tests.md) |
| T7 | Tuning | Repeat with `IB_TIMEOUT`/`RETRY_CNT` of 14/7, 16/4, 16/7, 18/4, 18/7, 20/7 | Shortest stall without false positives |
| T8 | Double failure | Both ports of one NIC | Expected: abort (NCCL supports one failed device per communicator) |
| T9 | Repeatability | Repeat the all-odd port-down case with 16/7 | Check whether the abort seen once recurs; see [repeat runs](port-down-all-odd-repeat.md) |

**Monitoring:** `NCCL_DEBUG=WARN` (INFO floods logs and may perturb timing), `rdma stat show`, `ethtool -S ibX`, `dmesg -T | grep mlx5` (needs sudo), switch counters (ACL drops, PFC/ECN).

**Rollback:** remove the ACL / `no shutdown` on the switch (nothing is saved, so a switch reload also clears it). No FW or host persistent change is made by these tests. If multiplane is ever applied, restore with `mlxconfig set NUM_OF_PLANES_P1=1 NUM_OF_PLANES_P2=0 LOAD_BALANCE_MODE_P1=TRANSPORT` and an FW reset.

## 8. Public sources

- https://github.com/NVIDIA/nccl/tree/master/src/transport/net_ib (`p2p_resiliency*`)
- https://github.com/NVIDIA/nccl/issues/2554 (CX8 failover report, 2 planes, switch-port flap)
- https://github.com/NVIDIA/nccl/issues/2567 (failover testing with timeout 14 / retry 7)
- https://github.com/Mellanox/nic-configuration-operator/blob/main/docs/dospcx-legacy-parameter-mapping.md
- https://github.com/NVIDIA/doca-platform/blob/public-main/docs/public/user-guides/zero-trust/use-cases/weave-bf4/README.md
- https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html

## 9. Documents in this series

1. This page: motivation, facts, options, decisions, test plan
2. [baseline.md](baseline.md): baseline tests
3. [acl-blackhole-tests.md](acl-blackhole-tests.md): ACL black-hole tests, root causes, tuning
4. [port-down-tests.md](port-down-tests.md): switch port-down tests
5. [port-down-all-odd-repeat.md](port-down-all-odd-repeat.md): repeat of the all-odd port-down case at 16/7

## 10. Update 2026-12-01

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

**Spanning tree on the leaf server ports.** The server ports were MSTP non-edge access ports (VLAN 100), so after every link-up the leaf kept them in **discarding for 20.3 s**. That is the "~20-25 s before the RoCE path is usable" seen after link-down tests, and it delays any recovery or fail-back after a link-up.
- VLAN 100 has only server ports (no trunks, 0 BPDUs received), but STP is still its only loop protection: both ports of a NIC are in it.
- **Fix, applied 2026-12-01 and saved** on all 48 server ports of the 4 leaves (`leaf A1/A2`, `leaf B1/B2`): `spanning-tree portfast` + `spanning-tree bpduguard enable` (`errdisable recovery cause bpduguard` was already configured).
- Only those lines were saved; the startup-config backup is `flash:startup-config.bak-pre-stp-20261201`.
- Fail-back after a link-up now takes about 3-5 s.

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
