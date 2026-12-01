# OCCL-NET: what it is, what it solves, how it works, and its gaps

Author: Zhenggen Xu. Date: 2026-12-01 (updated after health probes and follow-ups A-C were validated). Based on a source review of `oracle-samples/occl-net` v1.1.4 (commit `c6ef856`) and the Oracle documentation, plus hands-on tests on a 2-node B300 / ConnectX-8 RoCE cluster with a simulated dual-plane fabric. Detailed test log: [test-log.md](test-log.md). Health-probe design: [health-probe-design.md](health-probe-design.md).

## 1. Summary

- **OCCL-NET** is Oracle's open-source network plugin for NCCL (and, at the ABI level, RCCL). It replaces NCCL's built-in InfiniBand/RoCE transport, is loaded with `NCCL_NET_PLUGIN`, and needs no application changes.
- **It targets three problems** in large multi-rail or multi-plane GPU clusters:
  1. a single NIC, port, link or plane failure kills a multi-day job;
  2. traffic is spread evenly across paths even when one path is congested;
  3. a whole-NIC failure leaves a GPU without a network path.
- **Its answers:**
  1. QP/device failover with request replay, plus automatic fail-back ("rejoin");
  2. latency-driven, congestion-aware steering of bytes across QPs and ports (`OCI_FRM_ENABLE`);
  3. "Full NIC Backup", which pre-connects warm standby paths on other NICs or ports (`NCCL_NET_FORCE_MERGE`).
- **Measured benefit:**
  - **+3% bus bandwidth** when healthy (about 600 vs 584 GB/s for a 16-GPU all-reduce).
  - With our fixes, **clean automatic fail-back to full bandwidth** after a fault. Native NCCL's recovery was unreliable in the same tests.
  - With our health-probe PRs (PR #3 and follow-ups A-C), **0.4-1.1 s of traffic lost per fault** at the default `NCCL_IB_TIMEOUT/RETRY_CNT` 20/7 (black hole or link-down, one port or a whole plane). Without them it was 179-210 s.
- **Main gaps of stock 1.1.4, and their status:**
  1. Failure detection depends entirely on the RC transport timeout (`NCCL_IB_TIMEOUT`/`NCCL_IB_RETRY_CNT`). At the default 20/7 every fault type lost about 3-3.5 minutes of traffic. **Fixed by PR #3 + A-C** (health probes).
  2. Fail-back bugs: flapping on silent "black-hole" failures, RoCE GID drift after a link flap, and a progress thread that blocks after link-up. **Fixed by PR #1, PR #2 and PR #3** (fail-back only when both sides' probes see the path working).
  3. GPUDirect detection recognizes only NVIDIA peer memory, so AMD/RCCL needs DMA-BUF. Open.
- **Two platform findings matter for any RoCE stack on this hardware:**
  - **ConnectX-8 retry-timer floor.** Each RC retry takes at least about 0.47 s (7.17 µs × 2^max(timeout, 16)), so 20/7 means 60 s per QP.
  - **Spanning tree.** MSTP kept every leaf server port in discarding for 20 s after a link-up. `spanning-tree portfast` + `bpduguard` is now saved on all 48 server ports of the 4 leaves.

## 2. What problems OCCL-NET tries to solve

| Problem in large GPU fabrics | Native NCCL behavior (2.30) | OCCL-NET answer |
|---|---|---|
| A port, link or plane fails mid-job | Optional port failover within an already-merged virtual NIC; recovery (fail-back) exists but is fragile | Failover to other QPs or devices, replay of in-flight requests, and automatic rejoin of repaired paths |
| A whole NIC fails | The GPU loses its only "near" NIC; the job fails | **Full NIC Backup**: GPU-local aliases with warm standby QPs on other NICs or ports, chosen by the operator |
| One path or plane is congested (incast, hot spine, ECMP collision) | Bytes are split evenly across QPs | **Congestion-aware steering**: per-QP completion latency is measured and fewer bytes go to slower QPs or ports |
| Multi-plane fabrics (OCI "multi-planar" clusters) | No plane awareness | Steering plus backup across planes |
| Vendor lock-in and upgrade cadence | Transport tied to the NCCL release | A separate plugin (NET ABI v6-v12) that can be upgraded independently and is vendor-neutral verbs code |

## 3. How it works

### 3.1 Plugin model

- `liboccl-net-ib.so` exports only `ncclNetPlugin_v6 ... v12`. It is loaded with `NCCL_NET_PLUGIN=/path/liboccl-net-ib.so NCCL_NET=IB`.
- Both NCCL and RCCL dlopen it in place of their built-in IB transport, so the whole collective stack above it is unchanged.
- It uses only standard verbs (RC QPs, RDMA WRITE/READ, QP state changes, async events). mlx5dv and ECE are optional.

### 3.2 Failover, replay and rejoin (`p2p_resiliency.cc`)

1. **Detect.** A data QP completes a work request with an error (`IBV_WC_RETRY_EXC_ERR` or `WR_FLUSH_ERR`). In stock 1.1.4 this is the *only* failure trigger. Port-down async events are logged as "non-fatal", and there is no keepalive. Our PR #3 adds health probes that force this path within about 0.5 s (section 5.2).
2. **Fail over.** The device is marked failed, and each logical lane on it moves to its next path (`ReplaceQps`).
3. **Replay.** For each failed send, the sender waits `NCCL_IB_RESILIENCY_PORT_FAILOVER_PROBE_DELAY` (1 s). It then RDMA-reads the receiver's per-request completion records over a "probing" QP on a healthy device, and reposts only the chunks that did not arrive.
4. **Rejoin (fail-back).** Every probe delay, each failed QP is checked:
   - the local port must be `ACTIVE`;
   - the QP is rebuilt (`RESET -> INIT -> RTR -> RTS`) and publishes "local-ready";
   - the peer's "ready" mask is read over a healthy probing QP;
   - when both sides are ready, the QP goes back into service, and the primary path is restored (`primaryFailback=1`).

### 3.3 Full NIC Backup (`NCCL_NET_FORCE_MERGE`)

- Example: `NCCL_NET_FORCE_MERGE="ib0,ib1;ib2,ib3;..."` with `NCCL_IB_QPS_PER_CONNECTION=1`.
- Each group becomes GPU-local aliases. Every logical lane gets one pre-connected QP per group member: the active path plus warm standby paths, all in RTS from the start (`physicalQps = lanes x members`).
- Both peers negotiate the geometry at connect time. The log line looks like `Force-merge negotiated activeWidth=2 Q=1 logicalQps=2 physicalQps=4 localPrivateDevices=2 peerPrivateDevices=2`.
- Failover is then just a pointer switch to an already-connected QP.
- Supported model: sequential, one-sided N-1 failures with reachable peer paths, up to 8 members per group on NCCL 2.30+ (NET v12).

### 3.4 Congestion-aware steering (`OCI_FRM_ENABLE`, "FRM/CIM")

This runs per connection, on the sender only, and is on by default.

1. **Measure** (`p2p.cc`).
   - On every RDMA-WRITE batch, the last work request is signaled; a CPU timestamp and the byte count go into a per-QP ring.
   - When that completion arrives (the RC ACK from the remote NIC), the elapsed time is one latency sample. Switch queuing and congestion on that path show up in it directly.
   - The sample is normalized to µs per 4 KB: a fixed 7 µs fabric delay is subtracted, then it is scaled by 4096 / bytes.
   - Zero-byte posts are skipped for `FRM_ZERO_STAMP_HOLDOFF` (2) samples. Only the latest sample per QP is kept; there is no smoothing.
2. **Decide** (per message).
   - If max - min latency across the message's QPs is at most `FRM_SPREAD_EPS_US` (default 4 µs), the split is equal.
   - In the default "split=0" mode, a small but persistent spread on the same QP (3 messages) gives a **mild** penalty: that QP gets 80% of an equal share.
   - A larger spread gives **full** weights. Each QP's weight is proportional to H x (max - min) - (latency - min), floored at 0, then normalized.
   - The headroom H is 2.0 if max <= 2x min, 1.5 if max <= 5x min, otherwise 1.0. Very slow QPs therefore drain to 0.
   - QPs with no measurement yet count as fast.
   - Example: latencies [60, 65, 70, 200] µs give weights of about [0.31, 0.30, 0.29, 0.10].
3. **Apply.** Each message's bytes are split across its QPs in proportion to the weights. When a connection's QPs are on different ports or planes (multi-port aliases, Full NIC Backup with activeWidth=2), this moves bytes between planes.
4. **Gate.** Steering pauses, and its telemetry is flushed, while failover or rejoin is in progress.

| Knob | Default | Meaning |
|---|---|---|
| `OCI_FRM_ENABLE` | 1 | Turn steering on or off |
| `FRM_SPREAD_EPS_US` | 4 | Spread (µs) below which the split stays equal |
| `FRM_ZERO_STAMP_HOLDOFF` | 2 | Zero-byte samples to skip |
| `NCCL_IB_SPLIT_DATA_ON_QPS` | 0 | 1 = split every message across all QPs; 0 = per-message QP window |

### 3.5 Main resiliency knobs

| Knob | Default | Notes |
|---|---|---|
| `NCCL_IB_RESILIENCY_PORT_FAILOVER` | 1 | Failover, replay and rejoin |
| `NCCL_IB_RESILIENCY_PORT_FAILOVER_PROBE_DELAY` | 1000 ms | Delay before the replay probe. In 1.1.4 it is **also** the rejoin interval |
| `NCCL_IB_RESILIENCY_PORT_FAILOVER_MAX_ATTEMPTS` | 1 | Retries of a failed probe read |
| `NCCL_IB_TIMEOUT` / `NCCL_IB_RETRY_CNT` | 20 / 7 | RC transport timeout. **This alone sets failure-detection time** |
| `NCCL_NET_FORCE_MERGE` | unset | Full NIC Backup groups |
| `OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS` | unset | New in PR #2: separate rejoin interval plus link-up settle time |
| `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE` | 0 | New in PR #3: health probes (timeout-independent detection) |
| `..._HEALTH_PROBE_INTERVAL_MS` / `_FAILURES` / `_DEADLINE_MS` | 500 / 3 / 250 | Probe interval, consecutive misses for DOWN and UP, and probe deadline (follow-up C). Tested: interval 200 |
| `..._HEALTH_PROBE_TIMEOUT` / `_RETRY_CNT` / `_MAX_FAILOVERS_PER_MIN` | 14 / 3 / 3 | Probe QP transport timeout and retries (fallback when the deadline is 0), and the rate cap |

## 4. Benefits (measured)

Setup:
- 2 servers, each with 8x B300 GPUs and 8x ConnectX-8 NICs; each 800G port is split 2x400G, giving 16 RoCEv2 ports per server.
- Two 800G leaf switches per server. Even ports act as "plane A" and odd ports as "plane B" (2 rails x 1 plane, simulated dual plane).
- Software: NCCL 2.30.7 with a 16-GPU bf16 all-reduce. Full NIC Backup pairs the two ports of each NIC.

| Metric | Native NCCL 2.30.7 | OCCL-NET 1.1.4 + PR #1/#2 | OCCL-NET + all PRs (#1, #2, #3, A-C), default 20/7, probe interval and `PROBE_DELAY` 200 ms |
|---|---|---|---|
| Healthy bus bandwidth | 584 GB/s | **~600 GB/s (+3%)** | 590-602 GB/s |
| Failover outage, one port | 16/7: 7-17 s stall | 16/7: 13-15 s stall (10-11 s lost from onset) | **ACL 1.1 s, link-down 0.5 s lost** |
| Failover outage, all 8 odd ports | 16/7: 19-25 s stall | 16/7: 23-30 s stall | **ACL 0.9 s, link-down 0.4 s lost** (from the last port) |
| Default 20/7 | ~200 s | 179-210 s lost | 0.4-1.1 s lost |
| Bandwidth while degraded | -7% to -14% | -11% to -15% | -11% to -15% |
| Return to full bandwidth after repair | Unreliable (hangs or aborts with recovery on), so recovery is kept off and the job must restart | **Clean fail-back in every test**, to about 600 GB/s with no restart | Clean; 1 s after an ACL is removed, 3.4 s after a link-up (with STP portfast) |
| Backup scope | Ports already merged by NCCL | Any operator-chosen device set (cross-NIC is possible) | same |

The "stall" numbers were measured from the switch command, so they include the switch apply time. The "lost" numbers are measured from the data-plane fault onset (method in the test log, section 13.1).

Other benefits:
- Vendor-neutral verbs code.
- Independent upgrades from NCCL.
- Works with RCCL at the ABI level (section 6).

## 5. Gaps found

| # | Gap | Evidence | Status |
|---|---|---|---|
| 1 | **Detection depends on the transport timeout.** Failover starts only after RC retry exhaustion: (RETRY + 1) tries per QP, each at least 0.47 s on ConnectX-8 (60 s at 20/7), arriving in per-connection waves. There is no keepalive, and port-down events are not acted on. | At the default 20/7, every fault type and both builds lost **179-210 s** of traffic, with detection waves at about +60, +130 and +200 s (section 5.1). At 16/7, 10-26 s. | **Fixed** by PR #3 (health probes, #5) plus follow-ups A (apply on post, #7), B (shared path view, #8) and C (probe deadline, #9): **0.4-1.1 s lost** at 20/7 |
| 2 | **Fail-back flapping on silent path failures.** Rejoin checks only the local port state and a handshake over a *healthy* path, so a black-holed QP is reactivated about 1 s after failover and fails again, in a loop. | With 16/7 and a one-port ACL black hole: about 0 GB/s for the whole fault (229 failovers and 229 fail-backs in 50 s). All 8 odd ports: a hang. Stock at 20/7: a fail-back happened *during* the fault. | **PR #2**: `OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS`. **PR #3** gates fail-back on the health probes (with B: both sides must see the path UP), so a black-holed path is never reused |
| 3 | **RoCE GID-index drift after a link flap.** The kernel re-adds the RoCEv2 GID at a different table index (3 -> 4 -> 3). Rejoin reuses the cached index, so RTR fails with ENODATA 16 times and the device stays failed for good. | Stock link-down: no fail-back and -10% until the end, at both 16/7 and 20/7 (1920 RTR failures, 128 exhausted). | **PR #1** re-resolves the GID index before RTR |
| 4 | **Rejoin blocks the progress thread after link-up.** RTR returns ETIMEDOUT for about 20 s while the host RoCE path re-converges, and the `ibv_modify_qp` wrapper retries it synchronously (up to 34 times). | A 23 s stall of the *healthy* ports at fail-back; a ping on the port showed the IP path returning 21-26 s after port-active. The 20 s turned out to be MSTP holding the non-edge leaf port in discarding. | **PR #2** waits until the port has been active for the rejoin delay. **Fabric fix:** `spanning-tree portfast` + `bpduguard` on the server ports (saved on all 4 leaves); fail-back now takes 3.4 s after link-up |
| 5 | **Steering is blind to dead paths.** It learns only from completions; a stuck QP never completes, so it keeps its last latency. Only the latest sample is used, and the sender side only. | Source review. | Dead paths are covered by the health probes (PR #3 + A-C), which take them out of service; steering itself is unchanged |
| 6 | **GPUDirect detection is NVIDIA-only.** Only `nv_mem` / `nvidia_peermem` are recognized, and there is no runtime probe. AMD GPUs work only through DMA-BUF. | Source review (`gdr.cc`). | Possible PR #4: AMD peer-memory detection |
| 7 | **Plain (striped, non-merge) mode hangs** after the same flapping. | The 16/7 plain run hung permanently. | Not root-caused (needs a TRACE build) |
| 8 | **Documentation issues.** The README says `NCCL_IB_MERGE_NICS` defaults to 0, but the code default is 1. The library name differs between the README (`liboccl-net-ib.so`) and the Oracle docs (`liboccl-net-occl-ib.so`). The WARN `Cannot replace QP ... not traffic-ready (qpState=0)` is benign noise (0 = OK). | Source review. | To report upstream |
| 9 | **Teardown abort** (`cudaErrorContained`, NVLink Xid 145/137/94) in about 1 in 6 runs on these nodes, with or without a fault. | Also seen with native NCCL. | Environment or driver issue, not OCCL |

### 5.1 Results at the default `NCCL_IB_TIMEOUT/RETRY_CNT` = 20/7

Full NIC Backup mode, fault on one server.
- "Stall" = fault start to traffic back at >= 80% of the degraded rate.
- "Detection waves" = when devices were marked failed (count), relative to fault start.

| Fault (hold) | Build | Detection waves | Stall | After traffic resumed | Fail-back / end state |
|---|---|---|---|---|---|
| ACL black hole, 1 port (150 s) | PR #1+#2, rejoin delay 120 s | +64 s (41), +132 s (14), +201 s (9) | **209 s** (resumed 54 s after the ACL was removed) | 571 GB/s (-4%) | Clean fail-back in 3 waves, 606 GB/s |
| ACL black hole, 1 port (100 s) | stock 1.1.4 | +66 s (44) | **183 s** (resumed 78 s after removal) | 597 GB/s | Fail-backs during the fault (flapping), then full speed |
| ACL black hole, 8 odd ports (100 s) | PR #1+#2 | +56 s (47) | **193 s** (resumed 68 s after removal) | 597 GB/s | 6 fail-backs, full speed |
| Link down, 1 port (100 s) | stock 1.1.4 | +134 s (48), +203 s (16) | **209 s** | 532 GB/s (-10%) | **No fail-back** (1920 RTR ENODATA, 128 permanent), -9% to the end |
| Link down, 8 odd ports (100 s) | PR #1+#2, rejoin delay 120 s | +62 s (27), +130 s (373), +199 s (112) | **209 s** | 510 GB/s (-14%) | Fail-back of 288 QPs (397 GID-index updates) 145 s after the links returned, at the end of the run |

Takeaway: at 20/7 the stall is the same 3-3.5 minutes as native NCCL at 20/7 (~200 s), whatever the fault or build. Re-based to the fault onset, the loss is 179-210 s. PRs #1 and #2 fix what happens *after* detection (no permanent degradation, clean fail-back), but only faster detection shortens the outage.

### 5.2 Results with health probes (PR #3 + A-C) at 20/7

200 ms probe interval, 200 ms `PROBE_DELAY`, 250 ms deadline; leaf ports with `spanning-tree portfast`. Traffic lost from the data-plane onset:

| Fault | PR #3 at its defaults | PR #3 + A-C |
|---|---|---|
| ACL black hole, 1 port | 9.9 s (DOWN at +5.7 s) | **1.1 s** (DOWN at +0.6 s on both servers) |
| ACL black hole, 8 odd ports (from the last port) | 8.7 s | **0.9 s** |
| Link down, 1 port | 8.5 s (peer DOWN at +5.7 s) | **0.5 s** (peer DOWN at +0.03 s through the shared path view) |
| Link down, 8 odd ports (from the last port) | 7.8 s | **0.4 s** |
| Fail-back | 2.3 s after UP (ACL); 25 s after link-up (5 s with portfast) | 1.0 s after UP; 3.4 s after link-up |

How it works:
- each side RDMA-reads the peer every 200 ms on small dedicated RC QPs, in the same lossless TC 106 as data;
- a read still outstanding after 250 ms counts as a miss, and 3 misses mean DOWN;
- each read also carries the peer's view of every path, so a link-down on one side is acted on by the other within one interval;
- DOWN is applied at the next post;
- fail-back waits until both sides' probes succeed again.

Full design: [health-probe-design.md](health-probe-design.md).

## 6. NCCL and RCCL compatibility (source review, not tested on AMD)

- **NCCL:** NCCL 2.24.3+ is needed for Full NIC Backup; NET v12 / NCCL 2.30+ allows 8 members per group. Tested here with 2.30.7.
- **RCCL** (`ROCm/rocm-systems`, `projects/rccl`, based on NCCL 2.32.7):
  - It loads external plugins through `NCCL_NET_PLUGIN` (default `librccl-net.so`) and looks up `ncclNetPlugin_v12 ... v6`, which matches OCCL's exports.
  - It implements `NCCL_NET_FORCE_MERGE` and the virtual-NIC call identically.
  - OCCL needs no CUDA at runtime (CUDA headers at build time only) and exports no GIN symbols.
  - The one gap is GPUDirect: on AMD it works only through DMA-BUF (gap #6).
  - RCCL's own built-in IB transport already has NVIDIA's native port failover (off by default), recovery with alive messages, and a WQE stall monitor that logs only. With OCCL loaded, these are alternatives, not layers.
- **PRs #1-#3 and follow-ups A-C** are host-only verbs code with no GPU API calls, so they apply equally to NCCL and RCCL.

## 7. Our contributions

All on `zhenggen-xu/occl-net`, signed off, with unit tests (30 binaries, 426 tests pass with all of them). Each PR is open against `main`, stacked as listed, and merged into the `test` integration branch (#3, #4, #6, #10, #11, #12). The `test` tree is the one validated on hardware.

| PR | Change | Status |
|---|---|---|
| [#1](https://github.com/zhenggen-xu/occl-net/pull/1) | `fix(resiliency)`: re-resolve the RoCE GID index before the rejoin RTR | Open (to `main`) |
| [#2](https://github.com/zhenggen-xu/occl-net/pull/2) | `feat(resiliency)`: `OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS`, plus a link-up settle gate driven by `IBV_EVENT_PORT_ACTIVE` | Open (to `main`) |
| [#5](https://github.com/zhenggen-xu/occl-net/pull/5) (PR #3) | Health probes: dedicated one-way RC probe QPs per device and connection, a background thread, forced flush into the existing failover/replay on DOWN, immediate DOWN on local `PORT_ERR`, fail-back gated on UP, responder repair after a link flap. Safeguards: all-devices-down guard and a per-minute cap | Open, stacked on #2 |
| [#7](https://github.com/zhenggen-xu/occl-net/pull/7) (A) | Apply a pending DOWN in `isend`/`irecv`, not only in `test` | Open, stacked on #5 |
| [#8](https://github.com/zhenggen-xu/occl-net/pull/8) (B) | Share each side's view of every path (port-down bit, failure streak) through the probe read; both sides must agree before failing back | Open, stacked on #7 |
| [#9](https://github.com/zhenggen-xu/occl-net/pull/9) (C) | `..._HEALTH_PROBE_DEADLINE_MS` (default 250): count late probes as misses instead of waiting for transport retries | Open, stacked on #8 |

Recommended settings (with all PRs):
- `NCCL_NET_FORCE_MERGE` (pair the two ports of each NIC, or members across NICs), `NCCL_IB_QPS_PER_CONNECTION=1`;
- `NCCL_IB_RESILIENCY_PORT_FAILOVER=1`, `OCI_FRM_ENABLE=1`;
- `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE=1`, `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_INTERVAL_MS=200`, `NCCL_IB_RESILIENCY_PORT_FAILOVER_PROBE_DELAY=200`;
- the **default** `NCCL_IB_TIMEOUT/RETRY_CNT` (20/7): data QPs stay congestion-tolerant, and detection no longer depends on them;
- on the fabric, `spanning-tree portfast` + `bpduguard` on all server-facing leaf ports.

## 8. References

- Source: https://github.com/oracle-samples/occl-net (v1.1.4). Oracle docs: https://docs.oracle.com/en-us/iaas/Content/Compute/References/hpc-occl-plugin.htm
- RCCL: https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl
- PRs: https://github.com/zhenggen-xu/occl-net/pull/1, /pull/2, /pull/5, /pull/7, /pull/8, /pull/9 (and `test` merges /pull/3, /pull/4, /pull/6, /pull/10, /pull/11, /pull/12)
- Health-probe design: [health-probe-design.md](health-probe-design.md)
- Native NCCL failover tests: [native-nccl/](../native-nccl/README.md). OCCL test log: [test-log.md](test-log.md).
