/*************************************************************************
 * Copyright (c) 2026 Oracle and/or its affiliates.
 * SPDX-License-Identifier: UPL-1.0
 *
 * Licensed under the Universal Permissive License (UPL), Version 1.0.
 * See LICENSE.txt.
 *************************************************************************/

// Health probing: timeout-independent failure detection for QP failover.
//
// Data QPs only report a dead path after RC retry exhaustion
// (4.096 us x 2^NCCL_IB_TIMEOUT x (NCCL_IB_RETRY_CNT + 1) per QP, in waves),
// which is minutes at the default 20/7. With
// OCCL_NET_IB_RESILIENCY_HEALTH_PROBE=1 each resiliency context also owns, per
// local device, a pair of small dedicated RC QPs with a short transport
// timeout:
//   - a requester QP that this side uses to RDMA-read 8 bytes from the peer;
//   - a responder QP that only serves the peer's reads.
// One-way pairs let either side rebuild its requester after a failed probe
// without coordinating PSNs with the peer.
//
// A process-wide health thread probes every registered context every
// OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_INTERVAL_MS. A device is declared DOWN
// after OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_FAILURES consecutive failed probes
// (or immediately on a local IBV_EVENT_PORT_ERR) and UP again after the same
// number of consecutive successes. A probe that has not completed
// OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_DEADLINE_MS after it was posted counts as
// failed, and again every interval while it stays outstanding, so detection
// does not wait for the transport retries of the probe QP. The proxy thread
// applies DOWN transitions:
// it marks the device failed and moves its data QPs to the error state, so the
// in-flight requests are flushed into the existing failover/replay path. QP
// rejoin (fail-back) waits until the device is UP again.
//
// Each side also publishes its view of every path (one word per device: probe
// failure streak and local port state) in the buffer of every device, and each
// probe reads the peer's whole view. A probe that succeeds on any healthy
// device therefore tells this side within one interval that the peer's port
// of another device went down or that the peer's probes on it fail. Such a
// path is declared DOWN too, and comes back UP only once both sides' evidence
// is clear.

#ifndef OCCL_HEALTH_PROBE_H_
#define OCCL_HEALTH_PROBE_H_

#include "common.h"

#include <climits>
#include <cstdint>

struct ncclIbResiliency;
struct ncclIbResiliencyInfo;
struct ncclIbConnectionMetadata;

constexpr int OCCL_IB_HEALTH_UP = 0;
constexpr int OCCL_IB_HEALTH_DOWN = 1;
// Ring of recent health-triggered failovers per device, for the rate cap.
constexpr int OCCL_IB_HEALTH_RATE_SLOTS = 16;
constexpr uint64_t OCCL_IB_HEALTH_RATE_WINDOW_NS = 60ULL * 1000000000ULL;
constexpr uint32_t OCCL_IB_HEALTH_PSN_MASK = 0xffffffu;
// Per-device probe buffer: words [0, NCCL_IB_MAX_DEVS_PER_NIC) hold this side's
// view of every path, published to the peer (one copy per device, so a probe on
// any device reads all of it); the next NCCL_IB_MAX_DEVS_PER_NIC words receive
// the peer's view read by this device's probe.
constexpr int OCCL_IB_HEALTH_BUF_WORDS = 2 * NCCL_IB_MAX_DEVS_PER_NIC;
// Value of ncclIbResiliencyInfo::healthFormat for this buffer layout.
constexpr uint32_t OCCL_IB_HEALTH_FORMAT_PEER_VIEW = 2;
// Published word layout (one per path): bits 0-23 requester PSN the peer's
// responder must expect next, bit 32 valid, bit 33 local port down, bits 40-47
// consecutive failed probes (saturating).
constexpr uint64_t OCCL_IB_HEALTH_WORD_VALID = 1ULL << 32;
constexpr uint64_t OCCL_IB_HEALTH_WORD_PORT_DOWN = 1ULL << 33;
constexpr int OCCL_IB_HEALTH_WORD_FAIL_SHIFT = 40;
// Peer failures (while this side's probes succeed) that trigger a rebuild of this side's responder.
constexpr int OCCL_IB_HEALTH_PEER_FAILURES_FOR_RESPONDER_REBUILD = 2;
constexpr uint64_t OCCL_IB_HEALTH_RESPONDER_REBUILD_BACKOFF_NS = 2ULL * 1000000000ULL;
constexpr int OCCL_IB_HEALTH_RESPONDER_REBUILD_MAX_ATTEMPTS = 3;

/** @brief Index of this side's published word for path @p devIndex in a probe buffer. */
static inline int occlIbHealthPubWord(int devIndex) { return devIndex; }
/** @brief Index of the peer's word for path @p devIndex, as read by this device's probe. */
static inline int occlIbHealthPeerWord(int devIndex) { return NCCL_IB_MAX_DEVS_PER_NIC + devIndex; }

/** @brief Builds the word a side publishes for one path. */
static inline uint64_t occlIbHealthEncodeWord(uint32_t psn, int consecutiveFailures, bool portDown = false) {
  const uint64_t fails = (uint64_t)(consecutiveFailures < 0 ? 0 : (consecutiveFailures > 255 ? 255 : consecutiveFailures));
  return OCCL_IB_HEALTH_WORD_VALID | (portDown ? OCCL_IB_HEALTH_WORD_PORT_DOWN : 0) |
         (fails << OCCL_IB_HEALTH_WORD_FAIL_SHIFT) | (uint64_t)(psn & 0xffffffu);
}
/** @brief Returns whether a word read from the peer is valid. */
static inline bool occlIbHealthWordValid(uint64_t word) { return (word & OCCL_IB_HEALTH_WORD_VALID) != 0; }
/** @brief Returns the requester PSN published in a peer word. */
static inline uint32_t occlIbHealthWordPsn(uint64_t word) { return (uint32_t)(word & 0xffffffu); }
/** @brief Returns the consecutive failed probes published in a peer word. */
static inline int occlIbHealthWordFailures(uint64_t word) { return (int)((word >> OCCL_IB_HEALTH_WORD_FAIL_SHIFT) & 0xff); }
/** @brief Returns whether the peer reports its own port of the path down. */
static inline bool occlIbHealthWordPortDown(uint64_t word) { return (word & OCCL_IB_HEALTH_WORD_PORT_DOWN) != 0; }

/**
 * @brief Health-probe state of one local device of a resiliency context.
 *
 * Ownership and threading:
 * - Verbs objects and the peer fields are set by the proxy thread before the
 *   context is registered with the health thread, and destroyed by the proxy
 *   thread after it is unregistered.
 * - Between registration and unregistration only the health thread touches
 *   the probe fields (registry mutex held).
 * - `state` is written by the health thread (release) and read by the proxy
 *   thread (acquire).
 * - The failover-rate fields belong to the proxy thread.
 */
struct occlIbHealthDev {
  struct ibv_qp* reqQp;
  struct ibv_qp* respQp;
  struct ibv_cq* cq;
  struct ibv_mr* mr;
  uint64_t* buf;
  int ibDevN;
  uint8_t ibPort;
  int tc;
  int sl;
  uint32_t remRespQpn;
  uint32_t remReqQpn;
  uint64_t remTargetAddr;
  uint32_t remTargetRkey;
  struct ncclIbDevInfo remDevInfo;

  // Health thread.
  bool armed;  // Set by the first successful probe; a path that never worked is never declared DOWN.
  bool probeOutstanding;
  bool reqQpBroken;
  uint32_t nextPsn;
  uint32_t outstandingPsn;
  uint64_t probeWrId;
  uint64_t probePostNs;
  // Misses already counted for the outstanding probe (deadline exceeded, once per interval).
  int probeMisses;
  uint64_t lastProbeNs;
  int consecutiveFailures;
  int consecutiveSuccesses;
  uint64_t respRebuildBlockedUntilNs;
  int respRebuilds;
  // portActiveNs of the physical port when the responder was last known good.
  // A newer port-active event (a link flap) is the only case in which the
  // responder's cached source GID can go stale, so only then is a rebuild allowed.
  uint64_t respPortActiveNs;
  int respRebuildAttempts;  // within the current flap episode
  // The peer's latest view of this path, read by a probe on any device, reports
  // its port down or its probes failing. Keeps the path DOWN.
  bool peerDown;

  // Health thread -> proxy thread.
  int state;

  // Proxy thread.
  uint64_t failoverNs[OCCL_IB_HEALTH_RATE_SLOTS];
  int failoverNext;
  bool rateLimitLogged;
  bool allDownLogged;
};

/**
 * @brief Health-probe state of one resiliency context.
 * @note eventSeq is bumped (release) by the health thread on every device state
 * change; appliedSeq is the last value applied by the proxy thread.
 */
struct occlIbHealth {
  int ndevs;
  void* comm;
  uint64_t* buf;
  // Context of the health QPs and CQs: a fatal async event on them is logged by
  // the async thread but must not mark the communicator as failed.
  struct ncclIbStats stats;
  uint64_t wrIdSeq;
  uint32_t eventSeq;
  uint32_t appliedSeq;
  bool registered;
  struct occlIbHealthDev devs[NCCL_IB_MAX_DEVS_PER_NIC];
};

/**
 * @brief Records one probe outcome and updates the device state.
 * @param[in,out] dev Device health state, owned by the health thread.
 * @param[in] ok Whether the probe completed successfully.
 * @param[in] threshold Consecutive outcomes needed to change state, >= 1.
 * @return true when the device switched between UP and DOWN.
 */
static inline bool occlIbHealthRecordProbe(struct occlIbHealthDev* dev, bool ok, int threshold) {
  if (threshold < 1) threshold = 1;
  const int state = __atomic_load_n(&dev->state, __ATOMIC_RELAXED);
  if (ok) {
    dev->armed = true;
    dev->consecutiveFailures = 0;
    if (dev->consecutiveSuccesses < INT_MAX) dev->consecutiveSuccesses++;
    if (state == OCCL_IB_HEALTH_DOWN && dev->consecutiveSuccesses >= threshold && !dev->peerDown) {
      __atomic_store_n(&dev->state, OCCL_IB_HEALTH_UP, __ATOMIC_RELEASE);
      return true;
    }
    return false;
  }
  dev->consecutiveSuccesses = 0;
  if (!dev->armed) return false;
  if (dev->consecutiveFailures < INT_MAX) dev->consecutiveFailures++;
  if (state == OCCL_IB_HEALTH_UP && dev->consecutiveFailures >= threshold) {
    __atomic_store_n(&dev->state, OCCL_IB_HEALTH_DOWN, __ATOMIC_RELEASE);
    return true;
  }
  return false;
}

/**
 * @brief Declares the device DOWN immediately because its local port went down.
 * @return true when the device switched from UP to DOWN.
 */
static inline bool occlIbHealthRecordPortDown(struct occlIbHealthDev* dev) {
  dev->consecutiveSuccesses = 0;
  if (!dev->armed) return false;
  if (__atomic_load_n(&dev->state, __ATOMIC_RELAXED) == OCCL_IB_HEALTH_DOWN) return false;
  __atomic_store_n(&dev->state, OCCL_IB_HEALTH_DOWN, __ATOMIC_RELEASE);
  return true;
}

/**
 * @brief Records the peer's latest evidence about a path and updates the device state.
 * @param[in,out] dev Device health state, owned by the health thread.
 * @param[in] peerDown Whether the peer reports its port of the path down or its probes failing.
 * @param[in] threshold Consecutive own successes needed to declare the path UP, >= 1.
 * @return true when the device switched between UP and DOWN.
 * @note A path whose probes never succeeded is not declared DOWN. Coming back UP needs both the
 * peer's evidence to clear and this side's own probes to have succeeded @p threshold times.
 */
static inline bool occlIbHealthRecordPeer(struct occlIbHealthDev* dev, bool peerDown, int threshold) {
  if (threshold < 1) threshold = 1;
  dev->peerDown = peerDown;
  const int state = __atomic_load_n(&dev->state, __ATOMIC_RELAXED);
  if (peerDown) {
    if (!dev->armed || state == OCCL_IB_HEALTH_DOWN) return false;
    __atomic_store_n(&dev->state, OCCL_IB_HEALTH_DOWN, __ATOMIC_RELEASE);
    return true;
  }
  if (state == OCCL_IB_HEALTH_DOWN && dev->consecutiveSuccesses >= threshold) {
    __atomic_store_n(&dev->state, OCCL_IB_HEALTH_UP, __ATOMIC_RELEASE);
    return true;
  }
  return false;
}

/** @brief Returns true when the health thread currently considers the device DOWN. */
static inline bool occlIbHealthIsDown(const struct occlIbHealthDev* dev) {
  return __atomic_load_n(&dev->state, __ATOMIC_ACQUIRE) == OCCL_IB_HEALTH_DOWN;
}

/**
 * @brief Counts the health-triggered failovers of a device within the last minute.
 * @param[in] dev Device health state; failover ring owned by the proxy thread.
 * @param[in] now Current clockNano() timestamp.
 */
static inline int occlIbHealthRecentFailovers(const struct occlIbHealthDev* dev, uint64_t now) {
  int count = 0;
  for (int i = 0; i < OCCL_IB_HEALTH_RATE_SLOTS; i++) {
    const uint64_t t = dev->failoverNs[i];
    if (t != 0 && t <= now && now - t < OCCL_IB_HEALTH_RATE_WINDOW_NS) count++;
  }
  return count;
}

/** @brief Records a health-triggered failover of a device at time @p now. */
static inline void occlIbHealthRecordFailover(struct occlIbHealthDev* dev, uint64_t now) {
  dev->failoverNs[dev->failoverNext] = now;
  dev->failoverNext = (dev->failoverNext + 1) % OCCL_IB_HEALTH_RATE_SLOTS;
}

/** @brief Returns true when the health thread published a state change not yet applied. */
static inline bool occlIbHealthEventPending(const struct occlIbHealth* health) {
  return health != nullptr && __atomic_load_n(&health->eventSeq, __ATOMIC_ACQUIRE) != health->appliedSeq;
}

/** @brief Returns whether OCCL_NET_IB_RESILIENCY_HEALTH_PROBE is enabled. */
bool occlIbHealthProbeEnabled();
/** @brief Returns OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_MAX_FAILOVERS_PER_MIN, clamped to [0, 16]. */
int occlIbHealthMaxFailoversPerMinute();

/**
 * @brief Creates the health QPs, CQs and probe buffer of a resiliency context.
 * @param[in,out] resCtx Resiliency context; resCtx->health is set on success.
 * @param[out] localInfo Resiliency info sent to the peer; receives the health QP numbers and the
 * probe target (left zero when probing is disabled).
 * @return ncclSuccess, or the first verbs/allocation error (partial resources are released).
 */
ncclResult_t occlIbHealthCreate(struct ncclIbResiliency* resCtx, struct ncclIbResiliencyInfo* localInfo);

/**
 * @brief Connects the health QPs to the peer's and registers the context with the health thread.
 * @param[in,out] resCtx Resiliency context with resCtx->health created.
 * @param[in] remInfo Peer connection metadata. Probing is disabled for this context (and its
 * resources released) when the peer did not create health QPs or has a different device count.
 * @return ncclSuccess, or the first QP transition error.
 */
ncclResult_t occlIbHealthConnect(struct ncclIbResiliency* resCtx, struct ncclIbConnectionMetadata* remInfo);

/**
 * @brief Unregisters a context from the health thread and releases its health resources.
 * @param[in,out] resCtx Resiliency context; resCtx->health is NULL afterwards.
 */
ncclResult_t occlIbHealthDestroy(struct ncclIbResiliency* resCtx);

/**
 * @brief Runs one health-thread step for one device: poll the probe completion, react to local
 * port state, rebuild a failed requester QP and post the next probe when due.
 * @param[in,out] health Context health state (registry mutex held by the caller).
 * @param[in] devIndex Local device index in [0, health->ndevs).
 * @param[in] now Current clockNano() timestamp.
 * @param[in,out] rebuildBlockedUntilNs Per physical device (ncclIbDevs index) time before which no
 * requester rebuild is attempted, shared across contexts to bound blocking RTR attempts.
 * @return true when the device state changed (eventSeq has been bumped).
 */
bool occlIbHealthPollDev(struct occlIbHealth* health, int devIndex, uint64_t now, uint64_t* rebuildBlockedUntilNs);

#endif  // OCCL_HEALTH_PROBE_H_
