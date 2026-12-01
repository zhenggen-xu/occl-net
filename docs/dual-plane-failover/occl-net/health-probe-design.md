# Design: OCCL-NET health probes for fast, timeout-independent failure detection (PR #3 and follow-ups A-C)

| | |
|---|---|
| Author | Zhenggen Xu |
| Status | PR #3 and follow-ups A, B, C implemented; unit tests (426) and end-to-end hardware tests pass. For review. |
| Code | `zhenggen-xu/occl-net`, stacked: PR #3 `zxu/occl-health-probe` (GitHub #5) on PR #2 (`zxu/occl-rejoin-delay-settle`); follow-up A `zxu/occl-health-eager-apply` (#7), B `zxu/occl-health-peer-status` (#8), C `zxu/occl-health-probe-deadline` (#9). Merges cleanly with PR #1. All merged into the `test` branch. |
| Follow-ups | A: apply a DOWN before posting (section 14). B: share each side's path view (section 15). C: probe deadline (section 16). Results in section 17; fabric note in section 18. |
| Base | `oracle-samples/occl-net` v1.1.4 (`c6ef856`) |
| Related | PR #1 (RoCE GID re-resolve on rejoin), PR #2 (rejoin delay + link-up settle gate), [overview.md](overview.md), [test-log.md](test-log.md) |

## 1. Problem

OCCL-NET has one failure trigger: a data QP completing a work request with an error (`IBV_WC_RETRY_EXC_ERR` / `IBV_WC_WR_FLUSH_ERR`), handled in `ncclIbResiliencyHandleCompletionError()`.

- The NIC reports `RETRY_EXC_ERR` only after its RC retries run out: nominally 4.096 µs × 2^`NCCL_IB_TIMEOUT` × (`NCCL_IB_RETRY_CNT` + 1) per QP, about 34 s at the default 20/7. ConnectX-8 actually takes 60 s (section 6.1).
- Errors surface per connection. A connection only hits the timeout while it has work outstanding, and once some connections stall the collective stalls, so the rest detect later. Detection therefore arrives in waves.
- Local port-down async events (`IBV_EVENT_PORT_ERR`) are only logged. There is no keepalive.

Measured on 2 nodes with a 16-GPU all-reduce at the default 20/7, with PRs #1 and #2:

| Fault (one node) | Detection waves | Traffic stall |
|---|---|---|
| ACL black hole, 1 port | +64 s, +132 s, +201 s | 209 s |
| ACL black hole, 8 odd ports | +56 s | 193 s |
| Link down, 1 port | +134 s, +203 s (stock build) | 209 s |
| Link down, 8 odd ports | +62 s, +130 s, +199 s | 209 s |

Lowering `NCCL_IB_TIMEOUT` (e.g. 16 gives 13-30 s stalls) shortens detection, but it also makes every data QP less tolerant of congestion and pause storms, fabric-wide. We want detection in seconds without touching the data-QP timeouts.

## 2. Goals and non-goals

Goals:
- Detect a dead path (black hole or link-down, local or remote) in about 1-5 s, independent of `NCCL_IB_TIMEOUT/RETRY_CNT`.
- Reuse the existing failover, replay and rejoin machinery; add no new data-recovery path.
- Never fail back onto a path that is still broken (this fixes black-hole flapping properly, not just with a long rejoin delay).
- Opt-in, safe defaults, cheap when healthy, and no change at all when disabled.
- Robust against false positives (congestion) and against the RoCE GID drift seen after link flaps.

Non-goals:
- Detecting partial (ECMP-path-specific) failures for every data QP (section 10).
- Faster replay after detection (`PROBE_DELAY` is unchanged).
- Replacing the transport-timeout path. It remains the fallback.

## 3. Overview

```
 rank A (per connection, per local device d)                    rank B
 ┌──────────────────────────────────────────────┐        ┌──────────────────────────────┐
 │ data QPs (lanes)  ── RDMA WRITE ───────────────────────►  data QPs                     │
 │ health reqQp[d]   ── RDMA READ 8B (500 ms) ─────────────►  health respQp[d] (buf B[0]) │
 │ health respQp[d]  ◄──────────── RDMA READ 8B ──────────── health reqQp[d]             │
 │ buf A[0] = published word (PSN, fail streak)  │        │ buf B[1] = copy of A[0]       │
 └──────────────────────────────────────────────┘        └──────────────────────────────┘
        ▲ probes + state (health thread)                         ▲ same, independently
        │ DOWN/UP events (atomic seq)
 ┌──────┴───────────────────────────────────────┐
 │ proxy thread: apply DOWN → mark device failed,│
 │ move its data QPs to ERR → flush CQEs →       │
 │ existing failover + replay; gate rejoin on UP │
 └───────────────────────────────────────────────┘
```

1. Each resiliency context (one per send or receive connection) gets, per local device, two small dedicated RC QPs: a requester connected to the peer's responder, and a responder serving the peer's requester. These **one-way pairs** let each side rebuild its requester without coordinating PSNs with the peer.
2. A process-wide thread (`OCCL IbHealth`) issues one 8-byte RDMA READ per device and connection every 500 ms on a QP with a **short transport timeout** (14/3: nominally 0.27 s per probe, but ConnectX-8 enforces at least about 0.47 s per try, so 1.88 s; section 6.1). Follow-up C adds a deadline so detection no longer waits for the transport retries.
3. After 3 consecutive failed probes, or **immediately** on a local `IBV_EVENT_PORT_ERR`, the device is declared DOWN. The thread publishes the change through an atomic sequence number.
4. The proxy thread applies DOWN on its next progress call. It marks the device failed (lanes move to their standby paths) and moves the device's data QPs to the error state. Their in-flight work requests complete at once with `WR_FLUSH_ERR` and flow through the existing failover and replay.
5. QP rejoin (fail-back) is gated: a failed QP rejoins only after the probes report its path UP again (3 consecutive successes).
6. After a link flap, a side whose responder became unreachable (stale GID) repairs it, using the PSN the peer publishes in its probe target.

## 4. Detailed design

### 4.1 Health QPs and connection setup

| Object (per context, per local device) | Details |
|---|---|
| `reqQp` | RC; `IBV_ACCESS_LOCAL_WRITE`; `max_send_wr=2`, `max_recv_wr=0`. RTS with `timeout=OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_TIMEOUT` (14), `retry_cnt=..._RETRY_CNT` (3), `sq_psn=0` |
| `respQp` | RC; `IBV_ACCESS_REMOTE_READ`; `max_send_wr=1`. RTR/RTS like other responders |
| `cq` | 4 entries, shared by both QPs. CQ/QP context is a private `ncclIbStats` so fatal async events on health objects never mark the communicator failed |
| `buf` + `mr` | 2 x 8 bytes, registered `LOCAL_WRITE` and `REMOTE_READ`. `buf[0]` is the word published to the peer; `buf[1]` is where this side's probe reads the peer's `buf[0]` |

- Creation: sender side in `ncclIbResiliencySenderCreateQps()`; receiver side in `ncclIbResiliencyReceiverQpsCreateToRts()`. Both call `occlIbHealthCreate()`. Nothing is created when the feature is off or the connection has a single local device.
- Exchange: `ncclIbResiliencyInfo` gains `healthReqQpn[]`, `healthRespQpn[]`, `healthTargetAddr[]` and `healthTargetRkey[]` (`NCCL_IB_MAX_DEVS_PER_NIC` each). This is a wire-format change (section 8).
- Connect: `occlIbHealthConnect()` runs on the sender in `ncclIbResiliencySenderQpsToRts()` and on the receiver right after create.
  - It connects local `reqQp[d]` to the peer's `respQp[d]`, and local `respQp[d]` to the peer's `reqQp[d]`, pairing **local device d with remote device d**.
  - Probing is disabled for the connection, and its resources released, if the peer sent no health QP numbers (feature off or an old build) or has a different device count.
  - On success the context is registered with the health thread.
- Teardown: `occlIbHealthDestroy()` runs from `ncclIbResiliencyClose()` and `ncclIbResiliencyDestroy()`. It unregisters under the registry mutex, then destroys the QPs, CQ and MR.

### 4.2 Health thread

- One detached thread per process, started on the first registration.
- The registry is a `std::vector<occlIbHealth*>` protected by a `std::mutex`. Both are heap-allocated and never freed, so the detached thread never races static destructors at exit.
- Each tick (interval / 10, clamped to 5-50 ms), the thread locks the registry and calls `occlIbHealthPollDev(health, d, now, rebuildBlockedUntilNs)` for every registered context and device, then sleeps.
- `rebuildBlockedUntilNs[]` is indexed by physical device (`ncclIbDevs` index) and shared by all contexts on that device. It bounds how often a failing, potentially blocking requester rebuild is attempted (section 4.6).

### 4.3 Per-device poll step (`occlIbHealthPollDev`)

1. **Completion.**
   - If a probe is outstanding, poll the CQ (up to 4 entries) and match its `wr_id`; stale completions are ignored.
   - Success: record a success, then run the responder-repair check (4.7).
   - Error: mark the probe failed, mark the requester broken, rewind `nextPsn` to the failed probe's PSN, and record a failure.
   - A probe with no completion after 10 s is treated as failed (a safety net).
2. **Port state.** Read `ncclIbDevs[ibDevN].portErrNs` / `portActiveNs`, which the async thread timestamps. The port is down while `portErrNs > portActiveNs`.
   - Port down: declare the device DOWN at once (if armed), and do not rebuild or probe.
   - Port up, requester broken, no probe outstanding, and the device not in back-off: rebuild the requester (4.6). On failure, back off that physical device for 2 s.
3. **Post.** If the port is up, the requester is healthy, no probe is outstanding and the interval has elapsed, post `IBV_WR_RDMA_READ` (8 bytes, signaled) from the peer's `buf[0]` into the local `buf[1]`. A post error counts as a failed probe.
4. **Publish.** Store `buf[0] = encode(PSN the peer's responder must expect next, consecutive failures)` (4.7).
5. **Notify.** On an UP/DOWN change, increment `eventSeq` (release), log WARN for DOWN and INFO for UP.

### 4.4 State machine (per device)

```
            first success ("armed")
  UNARMED ───────────────────────────► UP ◄──────────── N consecutive successes ──┐
  (failures ignored)                   │                                           │
                                       │ N consecutive failures  OR  local PORT_ERR │
                                       ▼                                           │
                                      DOWN ─────────────────────────────────────────┘
```

- N = `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_FAILURES` (default 3), used for both directions.
- A path whose probes have never succeeded is never declared DOWN. This guards against misconfiguration, such as a probe target the NIC cannot reach.
- A port-down resets the success streak, so recovery needs N fresh successes after the port is back.

### 4.5 Applying DOWN in the proxy thread (`occlIbResiliencyHealthApply`)

- **Hook.** `ibTestBaseline()` (`p2p.cc`) now calls `ncclIbResiliencyProgress()` when `inProgress` is set **or** `occlIbHealthEventPending()` is true (an acquire-load of `eventSeq` compared with `appliedSeq`, which is one atomic load per test call). `ncclIbResiliencyProgress()` calls the apply step first.
- **Apply.** For each device that is DOWN while still `ncclIbResiliencyDevStateOk`:
  1. Guard: skip if no other device of the context is both Ok and not DOWN. Failing over to nothing gains nothing, and "everything down" usually means congestion or a remote problem.
  2. Rate cap: skip if this device already had `..._MAX_FAILOVERS_PER_MIN` (3) health-triggered failovers in the last 60 s (a 16-slot ring).
  3. `ncclIbResiliencyHandleDeviceFailure(resCtx, d)`: mark the device failed, `ReplaceQps` (move lanes to standby paths), `MarkQpFailed` for its QPs.
  4. For each data QP on d: `ibv_modify_qp(IBV_QPS_ERR)`.
  5. Set `inProgress = true`.
- **Effect.** Step 4 makes every outstanding work request on those QPs complete at once with `IBV_WC_WR_FLUSH_ERR`. That goes through `HandleCompletionError`, where the flush is non-fatal and the device is already failed. The sender then probes the receiver's completion records over a probing QP on a healthy device and replays only the missing chunks, exactly as for a transport-timeout failure.
- **Idempotence.** Repeated events, or a device already failed, are no-ops. The apply step runs only on the proxy thread that owns the context, so there is no cross-thread access to data QPs.

### 4.6 Requester rebuild and PSN handling

After a failed probe the requester QP is in the error state. It is rebuilt with `RESET -> INIT -> RTR -> RTS`:
- RTR uses the **currently resolved GID index**, because RoCE GID slots move after a link flap (as in PR #1).
- RTS sets `sq_psn = PSN of the failed probe`.
- Every transition is a single `ibv_modify_qp` attempt (`occlIbvModifyQpOnce`) instead of the wrapper's up-to-34 ETIMEDOUT retries, so the thread never blocks for tens of seconds while a RoCE path re-converges. A failure backs off that physical device for 2 s.

Why rewinding to the failed PSN is safe without coordination:
- If the failed probe never reached the peer's responder, the responder expects exactly that PSN, so the retry is "new".
- If it did reach the responder (only the response was lost), the responder expects PSN + 1, and the retry is a **duplicate READ**, which the IB spec requires a responder to re-execute (reads are idempotent).
- The responder itself never errors from probe loss, because it is a different QP from the requester, so it never needs resetting in a black hole.

### 4.7 Responder repair after a local link flap

After a link flap the kernel re-adds the RoCEv2 GID, possibly in another table slot (we saw index 3 -> 4 -> 3). The local responder's cached source GID index then points at an empty slot, its responses are unroutable, and the **peer** can no longer probe this side. The peer stays DOWN and its rejoin stays gated. This was found in testing: no fail-back after link-down, with server B never UP.

Repair, coordinated through the probe target:
- Each side publishes `buf[0] = valid bit | failure streak (8 bits, saturating) | PSN its requester will send next`. While its probe keeps failing, that PSN is stable, because each retry rewinds to the failed PSN.
- On every successful probe, the 8 bytes the side reads are the peer's word.
- If all of the following hold, rebuild the local `respQp` with `RESET -> INIT(REMOTE_READ) -> RTR(current GID index, dest = peer reqQp, rq_psn = peer PSN) -> RTS`, with 2 s back-off and at most 3 attempts per flap:
  - the local port had a port-active event after the responder was last known good (`portActiveNs > respPortActiveNs`, i.e. a local flap);
  - the peer reports at least 2 consecutive failures;
  - the local probe just succeeded.
  
  An RDMA read uses both directions of the path, so "I reach the peer but the peer cannot reach me" means a local responder problem, not a path problem.
- The episode closes (`respPortActiveNs = portActiveNs`, attempts = 0) once the peer reports 0 failures.

Why it is limited to local flaps: an earlier version repaired whenever the peer was failing. In a black hole, both sides fail; when it clears, both sides saw "peer failing" and rebuilt their responders at the same time using PSNs the other was just advancing past. On 14 of 64 connections this deadlocked, with both sides failing and neither able to read the other. Only a link flap can stale the GID, so the restricted trigger is both sufficient and safe; the final ACL runs show 0 rebuilds and 64/64 recovery.

### 4.8 Rejoin (fail-back) gate

`ncclIbResiliencyTryRejoinSingleQp()` returns early, after updating `lastAttemptNs`, while `occlIbHealthIsDown(health->devs[qp->devIndex])`. Once the device is UP again, the normal rejoin runs:
- PR #2's settle gate and rejoin delay apply;
- PR #1 re-resolves the GID index before RTR;
- rebuild, then the peer-ready handshake, then activation.

With health probes, `OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS` is no longer needed to stop flapping; the defaults were used in all PR #3 tests.

### 4.9 Local port-down fast path

`ncclIbAsyncThreadMain()` now timestamps `IBV_EVENT_PORT_ERR` into a new `ncclIbDev::portErrNs` (relaxed atomic), next to PR #2's `portActiveNs`. The health thread turns `portErrNs > portActiveNs` into an immediate DOWN for every armed context on that device, without waiting for probe failures. The peer side has no event and detects the failure by probes in about 1-5 s.

## 5. Concurrency and memory ordering

| Data | Writer | Readers | Discipline |
|---|---|---|---|
| Health QPs, CQ, MR (`occlIbHealthDev` verbs objects) | Proxy thread creates (before registration) and destroys (after unregistration) | Health thread only, while registered | Registry mutex: unregistration waits for any in-progress poll |
| Probe fields (`probeOutstanding`, PSNs, streaks, `armed`, `reqQpBroken`, responder-repair fields) | Health thread | Health thread | Single owner |
| `state` (UP/DOWN) | Health thread (`__ATOMIC_RELEASE`) | Proxy thread (`__ATOMIC_ACQUIRE`) | Atomic |
| `eventSeq` | Health thread (`add_fetch`, release) | Proxy thread (acquire) vs. `appliedSeq` (proxy-owned) | Atomic; the proxy rescans every device on any change |
| Failover-rate ring, `rateLimitLogged`, `allDownLogged` | Proxy thread | Proxy thread | Single owner |
| `ncclIbDev::portErrNs`, `portActiveNs` | Device async-event thread | Health thread, proxy thread (rejoin) | Relaxed atomics: standalone timestamps |
| `buf[0]` (published word) | Health thread (relaxed store) | Peer NIC via RDMA READ | Any snapshot is self-consistent (one 8-byte word) |
| `buf[1]` (peer word) | Local NIC (RDMA READ response) | Health thread after the success CQE | CQE completion orders the DMA write before the read |
| Data QPs and resiliency state | Proxy thread only, including the `IBV_QPS_ERR` transition in apply | Proxy thread | Unchanged ownership |

Verbs objects are thread-safe per object in libibverbs. The health thread never touches data QPs, and the proxy thread never touches health QPs while they are registered.

## 6. Timing model and overhead

### 6.1 NIC retransmission timer (measured)

The first draft assumed the nominal RC timeout, 4.096 µs × 2^`timeout` per try. ConnectX-8 does not honor values below 16. We measured the time from posting an RDMA READ to a non-existent QP on the peer (the peer NIC drops it silently) until `IBV_WC_RETRY_EXC_ERR`, on FW 40.48 with `local_ca_ack_delay` = 16:

| `timeout` | Nominal per try | Measured per try |
|---|---|---|
| 8, 10, 12, 13, 14, 15, 16 | 1 ms - 268 ms | **0.47 s** (floor) |
| 17 | 0.54 s | 0.94 s |
| 18 | 1.07 s | 1.88 s |
| 20 | 4.29 s | 7.5 s |

- Fit: **T_try = 7.17 µs × 2^max(timeout, 16)**, which is 1.75 × nominal with `timeout` clamped to at least 16. A QP reports `RETRY_EXC` after (`retry_cnt` + 1) × T_try. Per-try jitter is about ±67 ms.
- Data QPs at 20/7: 8 × 7.5 s = **60 s**. This is the first detection wave of the transport-timeout path (measured +60-67 s).
- Health probe at 14/3: 4 × 0.47 s = **1.88 s per failed probe**, not 0.27 s. Lowering `..._HEALTH_PROBE_TIMEOUT` has no effect on ConnectX-8; only `..._RETRY_CNT` or the deadline of follow-up C shortens it.

### 6.2 Detection

I = probe interval, N = `..._FAILURES`, R = `..._RETRY_CNT`, D = `..._DEADLINE_MS` (follow-up C).

| Case | Formula | Defaults (I 0.5 s, N 3, 14/3, D 0.25 s) | I 0.2 s | Measured |
|---|---|---|---|---|
| Black hole, PR #3 only | U(0, I) + N × (R + 1) × T_try | 5.6-6.1 s | 5.6-5.8 s | 4.9-5.9 s |
| Black hole, with C | U(0, I) + D + (N - 1) × I | 1.25-1.75 s | 0.65-0.85 s | 0.5-0.6 s |
| Local link-down | `PORT_ERR` + one health tick | ≤ 0.05 s | ≤ 0.02 s | 0.01-0.05 s |
| Peer of a link-down, PR #3 only | same as black hole | 5.6-6.1 s | 5.6-5.8 s | 4.9-5.9 s |
| Peer of a link-down, with B | U(0, I) + one tick | ≤ 0.55 s | ≤ 0.22 s | 0.02-0.22 s (first path 0.03 s) |

`PORT_ERR` reaches the host within 0.15 s of the leaf logging line-protocol down.

### 6.3 Stall

Stall (data-plane onset to traffic resuming) ≈ the latest per-connection failover + replay, where a connection's failover = the later of its two sides' DOWN + the apply lag.
- **Apply lag (PR #3 alone).** The proxy applied a DOWN only from `ncclIbTest`, so a connection with nothing to test waited. Measured p90 1.8-2.3 s in a black hole, and up to 7.5 s on the link-down side (its senders waited for CTS messages the peer re-posted only after its own probes failed). Follow-up A removes it.
- **Replay.** The send side waits `NCCL_IB_RESILIENCY_PORT_FAILOVER_PROBE_DELAY` (1 s by default) before reading completion records over a healthy QP, and CTS re-posts can add a second round. Traffic resumed 2-3 s after the last DOWN at 1 s, and about 1 s after it at 200 ms.
- **Spread.** DOWN times across the 64 connections of a port spread by about 1.1 s with PR #3 alone (independent probe phases plus serial requester rebuilds in the health thread), and about 0.4 s with follow-ups A-C.
- Example, ACL on 1 port with PR #3 defaults: onset 0, first DOWN +5.7 s, last DOWN +6.9 s, last forced failover +9.0 s, traffic resumes +9.9 s.

### 6.4 Fail-back

- **After an ACL is removed:** the outstanding probe's next retransmission (≤ T_try) succeeds, then N - 1 more successes at interval I (UP), then the rejoin cadence (`OCCL_NET_IB_RESILIENCY_REJOIN_DELAY_MS`, default `PROBE_DELAY`) and the peer-ready read (paced by `PROBE_DELAY`). About 1.3-3.8 s with the defaults. Measured UP to all paths failed back: 2.3 s (1.0 s with I = `PROBE_DELAY` = 200 ms).
- **After a link-up:** the leaf port must forward first.
  - With MSTP on non-edge access ports, the leaf held the port in discarding for **20.3 s** after every link-up (for example, line protocol up 05:40:46.78, forwarding 05:41:07.06). Meanwhile RTRs fail with ETIMEDOUT (no neighbor).
  - Then come the requester rebuild (2 s per-device back-off), N successes, and the rejoin.
  - Measured 25 s after `PORT_ACTIVE`; **5.1-5.5 s with `spanning-tree portfast`** (section 18); 3.4 s with I = `PROBE_DELAY` = 200 ms.

### 6.5 Overhead

Per process; our setup has 64 connections x 2 devices:

| Item | Cost |
|---|---|
| QPs | +2 per device and connection: 256 per process, about 2,048 per node |
| CQs / MRs | +1 CQ (4 entries) and +1 MR of 64 bytes per device and connection (follow-up B: 8 words) |
| Probe traffic | 128 RDMA reads of 8 bytes per device (16 bytes here) per interval per process; negligible bandwidth |
| CPU | One thread waking every interval/10 (5-50 ms); each pass polls 128 CQs and posts at most 128 reads |
| Memory | `occlIbHealth` plus a 64-byte buffer per device and context |

Healthy bus bandwidth with probing enabled was 590-602 GB/s, the same as without.

## 7. Configuration

All variables are new, opt-in, and named `OCCL_NET_*` per CONTRIBUTING; they are read through `ncclLoadParam`.

| Variable | Default | Range | Meaning |
|---|---|---|---|
| `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE` | 0 | 0/1 | Enable the feature |
| `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_INTERVAL_MS` | 500 | 50-60000 | Probe interval per device and connection |
| `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_TIMEOUT` | 14 | 1-31 | Health requester transport timeout exponent |
| `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_RETRY_CNT` | 3 | 0-7 | Health requester transport retries |
| `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_FAILURES` | 3 | 1-100 | Consecutive outcomes for DOWN and UP |
| `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_MAX_FAILOVERS_PER_MIN` | 3 | 0-16 | Health-triggered failovers per device per minute |
| `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_DEADLINE_MS` (follow-up C) | 250 | 0-60000 | A probe outstanding this long counts as failed, then once more per interval; 0 = transport errors only |

Recommended (with PRs #1, #2 and follow-ups A-C), as tested in section 17:
- `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE=1`, `..._INTERVAL_MS=200`, `..._DEADLINE_MS=250` (default), other health parameters at their defaults;
- `NCCL_IB_RESILIENCY_PORT_FAILOVER_PROBE_DELAY=200`;
- `NCCL_NET_FORCE_MERGE`, `NCCL_IB_QPS_PER_CONNECTION=1`, `NCCL_IB_RESILIENCY_PORT_FAILOVER=1`;
- the default `NCCL_IB_TIMEOUT/RETRY_CNT`.

Rollback: unset `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE`.

## 8. Compatibility and versioning

- **Wire format.** `ncclIbConnectionMetadata` (sent as a fixed-size struct) grows by the health fields. Every rank must therefore run the same OCCL-NET build, even with the feature off. The README already requires this, and force-merge negotiation set the same precedent. A peer with the feature off sends zeros, which disables probing for that connection.
- **Probe-buffer format** (follow-up B). `ncclIbResiliencyInfo::healthFormat` names the buffer layout (`OCCL_IB_HEALTH_FORMAT_PEER_VIEW` = 2). Probing stays off for a connection whose peer reports another format, so later layout changes can be negotiated (open question 4).
- **Versioning:** minor (new opt-in feature). Defaults are unchanged.
- **NCCL/RCCL:** host-side verbs code only, with no GPU API calls, so it is identical under RCCL.
- **IB and RoCE:** GID resolution goes through `ncclIbGetGidIndex()`, which handles both. Responder repair matters only for RoCE GID drift and is harmless on IB.

## 9. Testing

**Unit tests** (`-DOCCL_NET_IB_ENABLE_TESTS=ON`; PR #3 alone 10 + 72 + 31, all pass; with PRs #1 and #2, 30 binaries and 418 tests, all pass):

| Test | Covers |
|---|---|
| `OcclIbHealthStateTest.RecordProbeTransitions` | Arming, thresholds, success resets the failure streak, recovery, port-down |
| `OcclIbHealthStateTest.FailoverRateWindow` | 60 s window, ring saturation |
| `HealthPollTest.PostsProbesAtTheInterval` | RDMA READ fields, one probe in flight, interval, stale completion ignored |
| `HealthPollTest.ConsecutiveFailuresDeclareDownAndRebuild` | Rebuild sequence RESET/INIT/RTR/RTS, PSN rewind, DOWN after 3, UP after 3 |
| `HealthPollTest.RebuildFailureBacksOff` | 2 s per-device back-off |
| `HealthPollTest.LocalPortDownIsImmediate` | DOWN on `PORT_ERR`, no probes while down, recovery after `PORT_ACTIVE` |
| `HealthPollTest.PublishesPsnAndFailureStreak` | Published word encoding |
| `HealthPollTest.RebuildsResponderAfterLocalFlapForFailingPeer` | Only after a local flap; PSN from the peer; back-off; 3-attempt cap; episode close |
| `HealthPollTest.PostErrorCountsAsFailure` | Post failure handling |
| `OcclIbHealthConnectTest.DisabledOrPeerWithoutHealthQps` | Feature off; peer without health QPs |
| `ForcedPathResiliencyFixture.HealthDownForcesFailoverAndFlush` | Device failed, lanes moved to standby, QPs to ERR, idempotent |
| `ForcedPathResiliencyFixture.HealthFailoverSafeguards` | All-devices-DOWN guard, per-minute cap |
| `NetIbResiliencyTest.QpRejoinWaitsForHealthyPath` | Rejoin gate |
| `NetIbCommonTest.AsyncThreadRecordsPortActiveTime` | `PORT_ERR` timestamp |

**End-to-end hardware tests**:
- Setup: 2 servers, each with 8x B300 GPUs and 8x ConnectX-8 NICs, each 800G port split into 2x400G (16 RoCEv2 ports per server). Two 800G leaves per server; even ports act as plane A and odd ports as plane B. Full NIC Backup pairs the two ports of each NIC. 16-rank bf16 all-reduce. PRs #1, #2 and #3; default `NCCL_IB_TIMEOUT/RETRY_CNT` 20/7; health defaults.
- Faults: an ACL dropping UDP/4791 (link stays up), or interface `shutdown`, held 60 s, on one port or all 8 odd ports of one server.
- **Measurement (switch apply time excluded).** Times start at the data-plane fault onset, not at the switch command.
  - Link-down onset is the host's `IBV_EVENT_PORT_ERR`.
  - ACL onset is when the all-reduce stopped completing iterations. Each benchmark line is printed at an iteration completion, so stall edges are exact to about 1 ms.
  - The leaf applies a multi-port change one interface at a time: about 1.2-1.4 s per interface for ACLs and about 1 s for shutdowns. Multi-port results are therefore given from the last port's onset.
  - "Lost" is the equivalent number of seconds at zero throughput.

PR #3 with its defaults (I = 0.5 s, `PROBE_DELAY` = 1 s), leaf ports not yet spanning-tree edge ports:

| Fault | Without PR #3 (lost) | DOWN after onset | Lost | Full recovery | During fault | Fail-back |
|---|---|---|---|---|---|---|
| No fault | - | none | - | - | 601.6 GB/s | - |
| ACL, 1 port | 203 s | +5.7/+5.8 s (both nodes) | 9.9 s | +9.9 s | 530 GB/s (-11%) | 64/64, 2.3 s after UP |
| ACL, 8 odd ports (from the last port) | 189 s | +5.7-5.9 s per port | 8.7 s | +8.7 s | 509 GB/s (-14%) | 512/512 |
| Link down, 1 port | 210 s | local +0.00 s, peer +5.7 s | 8.5 s | +9.5 s | 531 GB/s (-10%) | 64/64, 25.1 s after link-up |
| Link down, 8 odd ports (from the last port) | 207 s | local ≤ 0.05 s, peer +4.9-5.9 s | 7.8 s | +8.8 s | 508 GB/s (-14%) | 512/512, 25.4 s after the last link-up |

With `spanning-tree portfast` on the leaf ports, link-down fail-back dropped to 5.1 s (1 port) and 5.5 s (8 ports) after link-up; the stall was unchanged (8.6 and 8.8 s lost).

No run triggered the all-devices-DOWN guard or the rate cap. Every path that went DOWN came back UP and failed back on both nodes. The previous draft reported 13-23 s stalls; those included the switch apply time and the 2 s sampling granularity.

**Defects found and fixed during testing:**
1. The responder's source GID went stale after a link flap, so the peer never came UP and there was no fail-back. Fixed by responder repair (4.7).
2. Responder repair, when triggered in black holes, deadlocked 14 of 64 paths. Fixed by restricting it to local flaps.

## 10. Limitations and risks

1. **ECMP path coverage.** Probes travel on their own QP, and RoCEv2 derives the UDP source port, and so the ECMP hash, from the QP. In a multi-tier fabric, a failure of one spine path could hit some data QPs but not the probe QP, or the reverse.
   - The design detects device- or plane-level failures (port, leaf, plane), which is our target.
   - Partial-path failures still fall back to the transport timeout.
   - Possible extension: several probe QPs per device, or forcing the probe's UDP source port to match each data QP's.
2. **Both ends flap at once, with GID drift on both.** Neither side's probe succeeds, so neither can read the other's PSN, and responder repair cannot run. Health stays DOWN, and the rejoin stays gated (no fail-back) for that pair. Not observed in tests (only one side flapped). Options:
   - after K minutes DOWN with the local port active, rebuild both health QPs at PSN 0, coordinated over a healthy probing QP;
   - or time out the rejoin gate and fall back to PR #2 behavior.
3. **False positives under extreme congestion.**
   - With follow-up C, a probe fails when it is still outstanding 250 ms after posting, and 3 misses in a row are needed (about 0.65 s at a 200 ms interval).
   - Probes use the connection's traffic class: TC 106, the lossless RoCE class (the hosts force `Global tclass=106` on every QP). Congestion therefore cannot drop a probe, and a probe that is late means data on that path is stalled too (for example by a PFC pause storm). Failing over is then reasonable, unless every device is affected, in which case the all-devices-DOWN guard holds.
   - A strict-priority class would allow a tighter deadline but needs host and switch QoS changes; not needed so far.
   - One lost packet costs one retransmission (≥ 0.47 s on ConnectX-8). Keeping `DEADLINE_MS` + (N - 1) × I above that (0.65 s with the tested values) means a single loss gives at most 2 misses.
   - Other mitigations: the all-devices-DOWN guard, the per-minute cap, and tunable deadline and failure count.
4. **Duplicate-READ reliance.** PSN rewind relies on the responder re-executing a duplicate RDMA read when only the response was lost. This is standard IB behavior, and recovery after ACL removal (64/64, 512/512) exercised it, but not on other vendors' NICs.
5. **Wire-format change** (section 8): mixed builds cannot connect.
6. **Thread lifetime:** the health thread never exits (detached, like the existing async thread), and the registry is intentionally leaked.
7. **Mutex hold time:** a failing requester RTR can block about 1 s in the kernel during RoCE re-convergence while the registry mutex is held, which delays communicator close by up to about 1 s. Bounded by the per-device 2 s back-off.

## 11. Alternatives considered

| Alternative | Why not (for this PR) |
|---|---|
| Lower `NCCL_IB_TIMEOUT` globally | Works (16/7 gives 13-30 s stalls) but weakens congestion tolerance for all data QPs |
| Reuse the existing probing QPs with a short timeout | One failed probe quarantines a probing QP for the connection's lifetime (`failedProbeQpMask` is never cleared), and they also carry replay and peer-ready reads |
| Probe from the progress path (no thread) | Simpler, but connections without outstanding work are not probed. The reviewer preferred a thread |
| Passive stall detection (age of the oldest signaled WRITE, as in RCCL's `wqe_lat_mon`) | Cheap, but only sees QPs with outstanding work and cannot tell congestion from a dead path. Could be a trigger for an immediate probe (future) |
| UD heartbeats (BFD-like) instead of RC reads | Discussed after the first results; a candidate for a later redesign. **Pros:** no transport retries (no 0.47 s per-try floor) and fully software-timed detection; no QP rebuild, PSN rewind or responder repair (only the address handle is recreated after a GID move); one session per local-port/remote-port pair can be shared by all connections of a process, which removes the cross-connection DOWN spread and cuts the QP count; easy push of port events; flow-label variation for ECMP coverage; direction-aware. **Cons:** the peer's health thread must answer (an RDMA READ is served by the peer NIC alone), so a stalled thread looks like a dead path (mostly caught by the all-devices-DOWN guard, since a CPU stall silences every device); it exercises less of the RC path that data uses (the RC probe found the stale-GID responder bug); session IDs and source validation, receive-buffer management, and a new wire format. Follow-up C already gets RC detection to about 0.6 s, so UD would mainly be a simplification and scaling step. |
| Act on `PORT_ERR` only | Local link-down only; misses black holes and remote failures (implemented here as a fast path) |

## 12. Open questions for review

1. Defaults: 500 ms interval, 250 ms deadline, N = 3, `PROBE_DELAY` 1 s. The tested and recommended set is a 200 ms interval and a 200 ms `PROBE_DELAY`. Should the defaults move to these?
2. Should limitation 2 (both ends flap) be solved in this PR stack (a coordinated PSN-0 health reset) or in a follow-up?
3. ECMP coverage (limitation 1): is device- and plane-level detection sufficient for the multi-plane goal, or is per-data-QP coverage needed (several probe QPs or flow labels, or UD heartbeats)?
4. ~~Wire format: add an explicit version or capability field?~~ Done in follow-up B (`healthFormat`).
5. ~~Skip `PROBE_DELAY` after a forced flush?~~ Lowering `NCCL_IB_RESILIENCY_PORT_FAILOVER_PROBE_DELAY` to 200 ms works (section 17) and also speeds fail-back. Keep it a setting rather than a code change?
6. Should the feature become default-on in a future major version?
7. Upstream plan: PRs #1, #2, #3 and follow-ups A-C to `oracle-samples/occl-net` (needs the OCA).
8. ~~Fabric: make `spanning-tree portfast` + `bpduguard` the standard for server-facing leaf ports?~~ Done and saved on the 4 leaves (section 18). Add it to the leaf template too.
9. Longer term: replace the RC probes with UD heartbeats shared per port pair (section 11)?

## 13. Code map

| File | Change |
|---|---|
| `src/transport/net_ib/occl_health_probe.h` (new) | Data structures, state machine, word encoding, API |
| `src/transport/net_ib/occl_health_probe.cc` (new) | Parameters, create/connect/destroy, registry and thread, poll step, requester and responder rebuild |
| `src/transport/net_ib/p2p_resiliency.{h,cc}` | `health` pointer; hooks in create/connect/close/destroy; `occlIbResiliencyHealthApply()`; rejoin gate; progress hook |
| `src/transport/net_ib/p2p.cc` | Progress is called when a health event is pending |
| `src/transport/net_ib/connect.{h,cc}` | Metadata fields; `occlIbFillRtrAttr()` factored out of `ncclIbRtrQp()` |
| `src/transport/net_ib/common.{h,cc}` | `ncclIbDev::portErrNs`; `IBV_EVENT_PORT_ERR` timestamp |
| `src/include/ibvwrap.h`, `src/misc/ibvwrap.cc` | `occlIbvModifyQpOnce()` (single attempt, no retry loop) |
| `CMakeLists.txt` | New source |
| `README.md`, `docs/troubleshooting.md` | Health probes section, variables, symptoms |
| `src/transport/net_ib/test/*` | New `occl_health_probe_test.cc`; additions to `p2p_resiliency_test.cc` and `common_test.cc` |
| `src/transport/net_ib/p2p.cc` (follow-up A) | `occlIbHealthApplyPending()` called from `ncclIbIsend` and `ncclIbIrecv` |
| `occl_health_probe.{h,cc}`, `connect.h` (follow-up B) | Per-path words in every device's buffer, port-down bit, whole-view reads, `occlIbHealthApplyPeerView()`, `occlIbHealthRecordPeer()`, `peerDown` gate on UP, `healthFormat` |
| `occl_health_probe.{h,cc}` (follow-up C) | `..._DEADLINE_MS`, `occlIbHealthCountMisses()`, `probeMisses`; no double count on the later transport error |
| `README.md`, `docs/troubleshooting.md` (A-C) | Apply-on-post note; peer view; deadline parameter, detection formula and the ConnectX-8 per-try floor |
| `test/p2p_test.cc`, `test/occl_health_probe_test.cc` (A-C) | 1 + 4 + 3 new tests; buffer-layout updates |

## 14. Follow-up A: apply a DOWN before posting (GitHub #7)

**Problem.** `occlIbResiliencyHealthApply()` ran only from `ncclIbTest`, so a connection with nothing to test kept posting on a dead path:
- a sender waiting for its CTS;
- a receiver about to post one.

Work posted in between was flushed and replayed after `PROBE_DELAY`. Measured apply lag (DOWN to forced failover per connection):
- black hole: p90 1.8-2.3 s, max 3.2 s;
- on the link-down side: p90 7.0 s, max 7.5 s, because its senders waited for CTS messages the peer re-posted only after its own probes failed.

**Change.** `ncclIbIsend` and `ncclIbIrecv` call `occlIbHealthApplyPending()` before touching the FIFO. It is one atomic load (`eventSeq != appliedSeq`) when nothing is pending, and otherwise the same `occlIbResiliencyHealthApply()` as the test path, on the same proxy thread (no new concurrency). NCCL calls `isend` in a loop while it waits for a CTS, so a pending DOWN is applied within microseconds.

**Effect.** Apply lag p90 0.3 s and max 0.4 s with A-C. The remaining lag is the other side's DOWN time, which B shortens. A sender that switched before its CTS arrives posts straight on the standby path, so it needs no replay.

**Tests.** `P2pTransferTest.PostEntryPointsApplyPendingHealthEvent`.

## 15. Follow-up B: share each side's path view (GitHub #8)

**Problem.** A probe told a side only about its own path.
- On a link-down, the side with the dead port acted at once (`PORT_ERR`), but its peer needed N failed probes: 4.9-5.9 s on ConnectX-8.
- Each side decided fail-back alone.

**Buffer layout** (per device, 2 x `NCCL_IB_MAX_DEVS_PER_NIC` words):

```
 words [0 .. MAX_DEVS)          this side's view of every path, one word per path,
                                identical copy in every device's buffer (published)
 words [MAX_DEVS .. 2*MAX_DEVS) the peer's view, landed by this device's probe READ
 word: bits 0-23 requester PSN | bit 32 valid | bit 33 local port down | bits 40-47 failure streak
```

**Probe.** The RDMA READ now fetches ndevs words (8 bytes each) from the peer's copy on the probed device.

**Peer view.** After every successful read (on any device), `occlIbHealthApplyPeerView()` evaluates each path d:
- **peerDown** = valid ∧ (port-down bit ∨ failure streak ≥ N).
- **DOWN:** `occlIbHealthRecordPeer()` declares an armed path DOWN when peerDown.
- **UP:** only when peerDown clears **and** this side's own successes ≥ N. `RecordProbe` also refuses UP while peerDown.
- **Order matters:** the peer view is applied before this side's own success is counted, so a success cannot flip a path UP that the peer still reports down.

**Why the two sides cannot deadlock.** The published evidence is each side's own: its port state and its own probe streak. It is not the derived state, and a side's streak resets on its own success. Two sides that both saw a black hole therefore come back UP together once both directions work.

**Example (link-down on one server).**
1. The server with the dead port publishes the port-down bit.
2. Within one interval, the peer's next successful probe on the healthy plane reads it and declares the path DOWN.
3. Follow-up A applies it at the next post.

**Wire.** `ncclIbResiliencyInfo::healthFormat` = 2. A peer with another format disables probing for the connection.

**Tests.** `PublishesEveryPathInEveryDeviceBuffer`, `PeerReportedPortDownTakesPathDown`, `PeerProbeFailuresTakePathDownAtThreshold`, `PeerReportIgnoredForPathNeverArmed`, and the format case in `DisabledOrPeerWithoutHealthQps`.

## 16. Follow-up C: probe deadline (GitHub #9)

**Problem.** A probe failed only on a transport error after (R + 1) tries, each at least 0.47 s on ConnectX-8 (section 6.1). So a black hole was declared DOWN only after about 5.6-6 s, whatever `..._TIMEOUT` was.

**Change.** `OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_DEADLINE_MS` (default 250; 0 restores the old behavior). `occlIbHealthCountMisses()` counts a probe still outstanding at `post + D` as one failure, then one more per interval: misses due = 1 + ⌊(age - D) / I⌋.
- The probe stays posted and a miss does not rebuild the requester.
- A late success (for example after one retransmission) resets the streak.
- The transport error that may follow (`RETRY_EXC` after 1.88 s) triggers the rebuild but is not counted again.
- The 10 s stuck-probe guard remains.

**Why TC 106 and not a separate priority class.** The hosts force `Global tclass=106` (DSCP 26, the PFC-lossless priority 3) on every QP, so probes share the data queue.
- Congestion cannot drop a probe.
- A late probe means data on that path is stalled too.
- No host or switch QoS change is needed.

The cost is a deadline that must exceed worst-case queueing and pause time in that class (250 ms rather than about 50 ms in a strict-priority class).

**Single-loss tolerance.** A lost probe packet is retransmitted after T_try (≥ 0.47 s). With D = 250 ms, I = 200 ms and N = 3, misses fall at ages 0.25 s and 0.45 s, and the late success arrives about 0.47 s after posting, so a single loss gives at most 2 misses. The README rule: keep D + (N - 1) × I above the NIC's retransmission time.

**Detection.** U(0, I) + D + (N - 1) × I: 1.25-1.75 s at the defaults and 0.65-0.85 s at I = 200 ms. Measured 0.5-0.6 s after the ACL onset; the onset is taken from the traffic stop, so it can be a little late.

**Tests.** `DeadlineMissesCountEveryInterval`, `LateSuccessResetsFailureStreak`, `ZeroDeadlineCountsOnlyTransportErrors`.

## 17. Results with follow-ups A-C

Setup as in section 9. Leaf server ports are spanning-tree edge ports (section 18). Settings: default `NCCL_IB_TIMEOUT/RETRY_CNT` 20/7; I = 200 ms; `PROBE_DELAY` = 200 ms; D = 250 ms; other health parameters at their defaults. Times are from the data-plane onset (switch apply time excluded); 8-port faults are given from the last port's onset.

| Fault | PR #3, defaults | PR #3, 200/200 | **PR #3 + A + B + C, 200/200** |
|---|---|---|---|
| ACL, 1 port: DOWN after onset | +5.7 s | +5.7 s | **+0.6 s** on both servers |
| ACL, 1 port: traffic lost | 9.9 s | 6.8 s | **1.1 s** |
| ACL, 8 odd ports: lost from the last port's onset | 8.7 s | - | **0.9 s** (each port DOWN about 0.5 s after its ACL) |
| Link down, 1 port: peer DOWN after `PORT_ERR` | +5.7 s | +5.7 s | **+0.03 s** (peer view) |
| Link down, 1 port: traffic lost | 8.5 s | 6.7 s | **0.5 s** |
| Link down, 8 odd ports: lost from the last port's onset | 7.8 s | - | **0.4 s** |
| DOWN-to-failover apply lag, p90 / max | up to 7.0 / 7.5 s | 0.75 / 1.0 s | **0.45 / 0.5 s** |
| Fail-back after ACL removal (UP to all failed back) | 2.3 s | 1.1 s | 1.0 s |
| Fail-back after link-up | 5.1 s (25 s without portfast) | 3.4 s | 3.4 s |
| Bus bandwidth during the fault | -10% to -14% | -11% | -11% to -15% |

- **Who declared the peer's paths DOWN** on the 8-port link-down:
  - 368 of 512 on one server and 384 of 512 on the other by "peer reports its port down" or local port-down;
  - the rest by deadline misses, or by "peer reports its probes failing".
  - On 2 ports, the probes declared DOWN 0.2-0.4 s before the host's `PORT_ERR` arrived.
- **Rollout.** The leaf applied the 8-port ACL over 10.6 s and the shutdowns over 4 s. Each port's change caused its own short blip, totalling 4.2 s (ACL) and 3.7 s (link-down) lost over the rollout.
- **Safeguards.** No all-devices-DOWN guard or per-minute cap was hit, and no path went DOWN in healthy traffic. Every path came back UP and failed back on both servers. Healthy bus bandwidth was 590-602 GB/s.
- **Where the remaining ~0.5-1 s goes.** Detection (0.5-0.6 s for a black hole, about 0.03 s for a link-down peer), then the replay `PROBE_DELAY` (0.2 s), then the CTS round trips.
  - Next steps would be UD heartbeats or a strict-priority probe class for a tighter deadline, and sharing one decision across the connections of a port pair.

Unit tests: PR #3 + A + B + C on PR #2: 30 binaries, 425 tests. With PR #1 as well: 426 tests, all pass.

## 18. Fabric note: spanning tree on server-facing leaf ports

The 20-25 s fail-back after a link-up was not caused by the plugin.
- **What we found.** The leaf ports facing the servers are access ports in VLAN 100 with MSTP enabled but not configured as edge ports.
  - After every link-up, the leaf kept the port in discarding for 20.3 s before auto-detecting it as an edge port and forwarding.
  - Meanwhile the host could not resolve the next hop, so every RTR failed with ETIMEDOUT.
- **Why STP adds nothing on these ports.** The VLAN contains only server ports and the SVI, with no trunks, and the ports receive no BPDUs. It is still the only loop protection for the VLAN, though: each NIC has both of its ports in it, and a host bridging them, or a mis-cabling, would storm the rail.
- **Recommendation.** Do not disable STP. Configure the server ports as edge ports:
  - `spanning-tree portfast` and `spanning-tree bpduguard enable`;
  - `errdisable recovery cause bpduguard` is already configured.
- **Applied and saved** on all 48 server access ports of the 4 leaves (12 per leaf in VLAN 100). All ports had received 0 BPDUs beforehand. Only these lines were written to startup-config; another team's unsaved changes were left untouched.
  - Fail-back after link-up dropped from 25 s to 5.1-5.5 s with PR #3 defaults, and to 3.3-3.4 s with 200/200.
  - The same change helps native NCCL and any traffic after a link flap. It also avoids the topology-change MAC flushes that non-edge ports trigger.
- **Rollout.** Done on these 4 leaves. It should also go into the leaf configuration template.
