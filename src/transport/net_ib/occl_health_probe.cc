/*************************************************************************
 * Copyright (c) 2026 Oracle and/or its affiliates.
 * SPDX-License-Identifier: UPL-1.0
 *
 * Licensed under the Universal Permissive License (UPL), Version 1.0.
 * See LICENSE.txt.
 *************************************************************************/

#include "occl_health_probe.h"

#include "connect.h"
#include "ibvwrap.h"
#include "p2p_resiliency.h"
#include "param.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define OCCL_IB_HEALTH_PARAM(fn, env, deftVal)                                                 \
  static int64_t fn() {                                                                       \
    constexpr int64_t uninitialized = INT64_MIN;                                              \
    static int8_t noCache = /*uninitialized*/ -1;                                             \
    static int64_t cache = uninitialized;                                                     \
    if (COMPILER_ATOMIC_LOAD(&cache, std::memory_order_relaxed) == uninitialized) {            \
      return ncclLoadParam(env, deftVal, uninitialized, &cache, &noCache);                    \
    }                                                                                         \
    return cache;                                                                             \
  }

OCCL_IB_HEALTH_PARAM(occlIbHealthProbeParam, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE", 0)
OCCL_IB_HEALTH_PARAM(occlIbHealthIntervalMsParam, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_INTERVAL_MS", 500)
OCCL_IB_HEALTH_PARAM(occlIbHealthTimeoutParam, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_TIMEOUT", 14)
OCCL_IB_HEALTH_PARAM(occlIbHealthRetryCntParam, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_RETRY_CNT", 3)
OCCL_IB_HEALTH_PARAM(occlIbHealthFailuresParam, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_FAILURES", 3)
OCCL_IB_HEALTH_PARAM(occlIbHealthMaxFailoversParam, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_MAX_FAILOVERS_PER_MIN", 3)
OCCL_IB_HEALTH_PARAM(occlIbHealthDeadlineMsParam, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_DEADLINE_MS", 250)

constexpr uint64_t OCCL_IB_HEALTH_MSEC_TO_NSEC = 1000000ULL;
// A probe whose completion never arrives (e.g. CQ lost) is treated as failed after this long.
constexpr uint64_t OCCL_IB_HEALTH_STUCK_PROBE_NS = 10ULL * 1000000000ULL;
// Back-off of requester rebuilds on a physical device after a failed attempt. A failing RTR can
// block for about a second while the host RoCE path re-converges after link-up.
constexpr uint64_t OCCL_IB_HEALTH_REBUILD_BACKOFF_NS = 2ULL * 1000000000ULL;
constexpr uint64_t OCCL_IB_HEALTH_WR_ID_BASE = 0x4f43434c00000000ULL;  // "OCCL"

bool occlIbHealthProbeEnabled() { return occlIbHealthProbeParam() != 0; }

int occlIbHealthMaxFailoversPerMinute() {
  return (int)std::min<int64_t>(std::max<int64_t>(occlIbHealthMaxFailoversParam(), 0), OCCL_IB_HEALTH_RATE_SLOTS);
}

static uint64_t occlIbHealthIntervalNs() {
  return (uint64_t)std::min<int64_t>(std::max<int64_t>(occlIbHealthIntervalMsParam(), 50), 60000) * OCCL_IB_HEALTH_MSEC_TO_NSEC;
}

/** @brief Returns the probe deadline in nanoseconds, or 0 when only transport errors count as failures. */
static uint64_t occlIbHealthDeadlineNs() {
  return (uint64_t)std::min<int64_t>(std::max<int64_t>(occlIbHealthDeadlineMsParam(), 0), 60000) * OCCL_IB_HEALTH_MSEC_TO_NSEC;
}

static int occlIbHealthThreshold() {
  return (int)std::min<int64_t>(std::max<int64_t>(occlIbHealthFailuresParam(), 1), 100);
}

/**
 * @brief Moves a health requester QP to RTS with the short probe timeout.
 * @param[in] qp Requester QP in RTR.
 * @param[in] sqPsn First send PSN.
 * @param[in] once Use a single ibv_modify_qp attempt (health thread) instead of the retrying wrapper.
 */
static ncclResult_t occlIbHealthReqQpToRts(struct ibv_qp* qp, uint32_t sqPsn, bool once) {
  struct ibv_qp_attr attr;
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = (uint8_t)std::min<int64_t>(std::max<int64_t>(occlIbHealthTimeoutParam(), 1), 31);
  attr.retry_cnt = (uint8_t)std::min<int64_t>(std::max<int64_t>(occlIbHealthRetryCntParam(), 0), 7);
  attr.rnr_retry = 7;
  attr.sq_psn = sqPsn & OCCL_IB_HEALTH_PSN_MASK;
  attr.max_rd_atomic = 1;
  const int mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
  if (once) return occlIbvModifyQpOnce(qp, &attr, mask);
  return wrap_ibv_modify_qp(qp, &attr, mask);
}

/** @brief Releases every health resource of a context that is not registered with the thread. */
static void occlIbHealthFree(struct occlIbHealth* health) {
  if (health == nullptr) return;
  for (int d = 0; d < NCCL_IB_MAX_DEVS_PER_NIC; d++) {
    struct occlIbHealthDev* hd = &health->devs[d];
    if (hd->reqQp != nullptr) (void)wrap_ibv_destroy_qp(hd->reqQp);
    if (hd->respQp != nullptr) (void)wrap_ibv_destroy_qp(hd->respQp);
    if (hd->cq != nullptr) (void)wrap_ibv_destroy_cq(hd->cq);
    if (hd->mr != nullptr) (void)wrap_ibv_dereg_mr(hd->mr);
  }
  free(health->buf);
  free(health);
}

ncclResult_t occlIbHealthCreate(struct ncclIbResiliency* resCtx, struct ncclIbResiliencyInfo* localInfo) {
  if (resCtx == nullptr || !occlIbHealthProbeEnabled()) return ncclSuccess;
  struct ncclIbNetCommBase* base = resCtx->baseComm;
  const int ndevs = base->vProps.ndevs;
  if (ndevs <= 1 || ndevs > NCCL_IB_MAX_DEVS_PER_NIC) {
    INFO(NCCL_NET, "NET/IB: %s: Health probes disabled on comm %p: %d local device(s), nothing to fail over to.", __func__, base, ndevs);
    return ncclSuccess;
  }

  ncclResult_t ret = ncclSuccess;
  struct occlIbHealth* health = nullptr;
  NCCLCHECK(ncclIbMalloc((void**)&health, sizeof(*health)));
  health->ndevs = ndevs;
  health->comm = base;
  NCCLCHECKGOTO(ncclIbMalloc((void**)&health->buf, sizeof(uint64_t) * OCCL_IB_HEALTH_BUF_WORDS * ndevs), ret, fail);

  for (int d = 0; d < ndevs; d++) {
    struct occlIbHealthDev* hd = &health->devs[d];
    struct ncclIbNetCommDevBase* devBase = ncclIbGetNetCommDevBase(base, d);
    ncclIbDev* ibDev = &ncclIbDevs[devBase->ibDevN];
    hd->ibDevN = devBase->ibDevN;
    hd->ibPort = ibDev->portNum;
    hd->buf = health->buf + OCCL_IB_HEALTH_BUF_WORDS * d;
    hd->state = OCCL_IB_HEALTH_UP;
    NCCLCHECKGOTO(wrap_ibv_reg_mr(&hd->mr, devBase->pd, hd->buf, sizeof(uint64_t) * OCCL_IB_HEALTH_BUF_WORDS,
                                  IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ), ret, fail);
    NCCLCHECKGOTO(wrap_ibv_create_cq(&hd->cq, ibDev->context, 4, &health->stats, nullptr, 0), ret, fail);

    struct ncclIbQpCreateAttr attrs;
    memset(&attrs, 0, sizeof(attrs));
    attrs.type = IBV_QPT_RC;
    attrs.ibPort = ibDev->portNum;
    attrs.cq = hd->cq;
    attrs.pd = devBase->pd;
    attrs.maxRecvWorkRequest = 0;
    struct ncclIbQp qp;
    memset(&qp, 0, sizeof(qp));
    attrs.accessFlags = IBV_ACCESS_LOCAL_WRITE;
    attrs.maxSendWorkRequest = 2;
    NCCLCHECKGOTO(ncclIbCreateQp(&attrs, &health->stats, &qp), ret, fail);
    hd->reqQp = qp.qp;
    attrs.accessFlags = IBV_ACCESS_REMOTE_READ;
    attrs.maxSendWorkRequest = 1;
    NCCLCHECKGOTO(ncclIbCreateQp(&attrs, &health->stats, &qp), ret, fail);
    hd->respQp = qp.qp;

    localInfo->healthReqQpn[d] = hd->reqQp->qp_num;
    localInfo->healthRespQpn[d] = hd->respQp->qp_num;
    localInfo->healthTargetAddr[d] = (uint64_t)hd->buf;
    localInfo->healthTargetRkey[d] = hd->mr->rkey;
  }
  localInfo->healthFormat = OCCL_IB_HEALTH_FORMAT_PEER_VIEW;
  resCtx->health = health;
  INFO(NCCL_NET, "NET/IB: %s: Created health-probe QPs for %d devices on comm %p.", __func__, ndevs, base);
  return ncclSuccess;
fail:
  occlIbHealthFree(health);
  for (int d = 0; d < NCCL_IB_MAX_DEVS_PER_NIC; d++) {
    localInfo->healthReqQpn[d] = 0;
    localInfo->healthRespQpn[d] = 0;
    localInfo->healthTargetAddr[d] = 0;
    localInfo->healthTargetRkey[d] = 0;
  }
  localInfo->healthFormat = 0;
  return ret;
}

// Registry of contexts probed by the health thread. Heap-allocated and never
// destroyed so the detached thread never races static destructors at exit.
static std::mutex& occlIbHealthMutex() {
  static std::mutex* mutex = new std::mutex();
  return *mutex;
}
static std::vector<struct occlIbHealth*>& occlIbHealthRegistry() {
  static std::vector<struct occlIbHealth*>* registry = new std::vector<struct occlIbHealth*>();
  return *registry;
}

static void occlIbHealthThreadMain() {
  std::vector<uint64_t> rebuildBlockedUntilNs(MAX_IB_DEVS, 0);
  const uint64_t tickMs = std::min<uint64_t>(std::max<uint64_t>(occlIbHealthIntervalNs() / OCCL_IB_HEALTH_MSEC_TO_NSEC / 10, 5), 50);
  for (;;) {
    {
      std::lock_guard<std::mutex> lock(occlIbHealthMutex());
      for (struct occlIbHealth* health : occlIbHealthRegistry()) {
        for (int d = 0; d < health->ndevs; d++) {
          (void)occlIbHealthPollDev(health, d, clockNano(), rebuildBlockedUntilNs.data());
        }
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(tickMs));
  }
}

static void occlIbHealthRegister(struct occlIbHealth* health) {
  static bool threadStarted = false;
  std::lock_guard<std::mutex> lock(occlIbHealthMutex());
  occlIbHealthRegistry().push_back(health);
  health->registered = true;
  if (!threadStarted) {
    std::thread thread(occlIbHealthThreadMain);
    ncclSetThreadName(thread, "OCCL IbHealth");
    thread.detach();
    threadStarted = true;
  }
}

static void occlIbHealthUnregister(struct occlIbHealth* health) {
  std::lock_guard<std::mutex> lock(occlIbHealthMutex());
  std::vector<struct occlIbHealth*>& registry = occlIbHealthRegistry();
  registry.erase(std::remove(registry.begin(), registry.end(), health), registry.end());
  health->registered = false;
}

ncclResult_t occlIbHealthConnect(struct ncclIbResiliency* resCtx, struct ncclIbConnectionMetadata* remInfo) {
  if (resCtx == nullptr || resCtx->health == nullptr) return ncclSuccess;
  struct occlIbHealth* health = resCtx->health;
  struct ncclIbNetCommBase* base = resCtx->baseComm;
  struct ncclIbResiliencyInfo* rem = &remInfo->resiliencyInfo;

  bool peerReady = remInfo->ndevs == health->ndevs && rem->healthFormat == OCCL_IB_HEALTH_FORMAT_PEER_VIEW;
  for (int d = 0; peerReady && d < health->ndevs; d++) {
    peerReady = rem->healthReqQpn[d] != 0 && rem->healthRespQpn[d] != 0 && rem->healthTargetRkey[d] != 0;
  }
  if (!peerReady) {
    INFO(NCCL_NET, "NET/IB: %s: Health probes disabled on comm %p: the peer has no health QPs, another probe format (%u vs %u) or a different device count (%d vs %d).",
         __func__, base, rem->healthFormat, OCCL_IB_HEALTH_FORMAT_PEER_VIEW, remInfo->ndevs, health->ndevs);
    occlIbHealthFree(health);
    resCtx->health = nullptr;
    return ncclSuccess;
  }

  for (int d = 0; d < health->ndevs; d++) {
    struct occlIbHealthDev* hd = &health->devs[d];
    struct ncclIbNetCommDevBase* devBase = ncclIbGetNetCommDevBase(base, d);
    ncclIbDev* ibDev = &ncclIbDevs[hd->ibDevN];
    hd->remDevInfo = remInfo->devs[d];
    hd->tc = remInfo->tc;
    hd->sl = remInfo->sl;
    hd->remRespQpn = rem->healthRespQpn[d];
    hd->remReqQpn = rem->healthReqQpn[d];
    hd->respPortActiveNs = __atomic_load_n(&ibDev->portActiveNs, __ATOMIC_RELAXED);
    hd->remTargetAddr = rem->healthTargetAddr[d];
    hd->remTargetRkey = rem->healthTargetRkey[d];
    NCCLCHECK(ncclIbRtrQp(hd->reqQp, &devBase->gidInfo, hd->remRespQpn, &hd->remDevInfo, ibDev->portAttr.active_mtu, false, hd->tc, hd->sl));
    NCCLCHECK(occlIbHealthReqQpToRts(hd->reqQp, 0, false));
    NCCLCHECK(ncclIbRtrQp(hd->respQp, &devBase->gidInfo, rem->healthReqQpn[d], &hd->remDevInfo, ibDev->portAttr.active_mtu, false, hd->tc, hd->sl));
    NCCLCHECK(ncclIbRtsQp(hd->respQp));
  }
  occlIbHealthRegister(health);
  INFO(NCCL_NET, "NET/IB: %s: Health probes enabled on comm %p (%d devices, interval %lu ms, deadline %lu ms, %d failures to declare a path down).",
       __func__, base, health->ndevs, (unsigned long)(occlIbHealthIntervalNs() / OCCL_IB_HEALTH_MSEC_TO_NSEC),
       (unsigned long)(occlIbHealthDeadlineNs() / OCCL_IB_HEALTH_MSEC_TO_NSEC), occlIbHealthThreshold());
  return ncclSuccess;
}

ncclResult_t occlIbHealthDestroy(struct ncclIbResiliency* resCtx) {
  if (resCtx == nullptr || resCtx->health == nullptr) return ncclSuccess;
  if (resCtx->health->registered) occlIbHealthUnregister(resCtx->health);
  occlIbHealthFree(resCtx->health);
  resCtx->health = nullptr;
  return ncclSuccess;
}

/** @brief Resolves the current RoCE/IB source GID of a physical device (GID slots can move after a link flap). */
static ncclResult_t occlIbHealthResolveGid(ncclIbDev* ibDev, struct ncclIbGidInfo* gidInfo) {
  memset(gidInfo, 0, sizeof(*gidInfo));
  gidInfo->link_layer = ibDev->portAttr.link_layer;
  int gidIndex = 0;
  NCCLCHECK(ncclIbGetGidIndex(ibDev->context, ibDev->portNum, &ibDev->portAttr, &gidIndex));
  gidInfo->localGidIndex = gidIndex;
  NCCLCHECK(wrap_ibv_query_gid(ibDev->context, ibDev->portNum, gidIndex, &gidInfo->localGid));
  return ncclSuccess;
}

/**
 * @brief Rebuilds this side's health responder QP (health thread).
 *
 * Needed when the peer's probes keep failing while this side's probes succeed.
 * An RDMA read crosses both directions of the path, so the path is fine and the
 * local responder is broken, typically because its cached source GID index
 * went stale after a link flap. The expected PSN is taken from the word the
 * peer publishes; it is stable while the peer's probe keeps failing.
 */
static ncclResult_t occlIbHealthRebuildResponder(struct occlIbHealthDev* hd, uint32_t rqPsn) {
  ncclIbDev* ibDev = &ncclIbDevs[hd->ibDevN];
  struct ibv_qp_attr attr;
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RESET;
  NCCLCHECK(occlIbvModifyQpOnce(hd->respQp, &attr, IBV_QP_STATE));
  NCCLCHECK(ibQpToInit(hd->respQp, hd->ibPort, IBV_ACCESS_REMOTE_READ));
  struct ncclIbGidInfo gidInfo;
  NCCLCHECK(occlIbHealthResolveGid(ibDev, &gidInfo));
  int attrMask = 0;
  occlIbFillRtrAttr(&attr, &attrMask, &gidInfo, hd->remReqQpn, &hd->remDevInfo, ibDev->portAttr.active_mtu, false, hd->tc, hd->sl);
  attr.rq_psn = rqPsn & OCCL_IB_HEALTH_PSN_MASK;
  NCCLCHECK(occlIbvModifyQpOnce(hd->respQp, &attr, attrMask));
  NCCLCHECK(occlIbHealthReqQpToRts(hd->respQp, 0, true));
  return ncclSuccess;
}

/**
 * @brief Rebuilds a health requester QP after a failed probe (health thread).
 *
 * The send PSN restarts at the PSN of the failed probe. If that probe never reached the peer, the
 * peer responder expects exactly that PSN; if it did, the PSN is a duplicate and the responder
 * re-executes the RDMA read. The local GID index is resolved again because RoCE GID table slots
 * can move after a link flap.
 */
static ncclResult_t occlIbHealthRebuildRequester(struct occlIbHealthDev* hd) {
  ncclIbDev* ibDev = &ncclIbDevs[hd->ibDevN];
  struct ibv_qp_attr attr;
  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RESET;
  NCCLCHECK(occlIbvModifyQpOnce(hd->reqQp, &attr, IBV_QP_STATE));
  NCCLCHECK(ibQpToInit(hd->reqQp, hd->ibPort, IBV_ACCESS_LOCAL_WRITE));

  struct ncclIbGidInfo gidInfo;
  NCCLCHECK(occlIbHealthResolveGid(ibDev, &gidInfo));

  int attrMask = 0;
  occlIbFillRtrAttr(&attr, &attrMask, &gidInfo, hd->remRespQpn, &hd->remDevInfo, ibDev->portAttr.active_mtu, false, hd->tc, hd->sl);
  NCCLCHECK(occlIbvModifyQpOnce(hd->reqQp, &attr, attrMask));
  NCCLCHECK(occlIbHealthReqQpToRts(hd->reqQp, hd->nextPsn, true));
  return ncclSuccess;
}

/**
 * @brief Marks the outstanding probe failed and the requester QP for rebuild.
 * @note A probe that already counted deadline misses is not counted again.
 */
static bool occlIbHealthFailProbe(struct occlIbHealthDev* hd) {
  hd->probeOutstanding = false;
  hd->reqQpBroken = true;
  hd->nextPsn = hd->outstandingPsn;
  const bool counted = hd->probeMisses > 0;
  hd->probeMisses = 0;
  return counted ? false : occlIbHealthRecordProbe(hd, false, occlIbHealthThreshold());
}

/**
 * @brief Counts deadline misses of the outstanding probe: one when it is
 * OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_DEADLINE_MS old, then one per interval.
 *
 * The probe stays posted: a late success still resets the failure streak, and a
 * transport error later only triggers the requester rebuild.
 */
static bool occlIbHealthCountMisses(struct occlIbHealthDev* hd, uint64_t now) {
  const uint64_t deadlineNs = occlIbHealthDeadlineNs();
  if (deadlineNs == 0 || !hd->probeOutstanding || now < hd->probePostNs + deadlineNs) return false;
  const uint64_t due = 1 + (now - hd->probePostNs - deadlineNs) / occlIbHealthIntervalNs();
  bool changed = false;
  while ((uint64_t)hd->probeMisses < due && hd->probeMisses < 255) {
    hd->probeMisses++;
    changed |= occlIbHealthRecordProbe(hd, false, occlIbHealthThreshold());
  }
  return changed;
}

/**
 * @brief Applies the peer's view of every path, just read by a successful probe on @p readDev.
 *
 * A path is DOWN by the peer's evidence when the peer reports its own port of that path down or
 * its probes on it failing @p threshold times in a row; it comes back UP once that evidence clears
 * and this side's own probes succeed. Bumps eventSeq and logs every transition.
 * @return true when any device changed state.
 */
static bool occlIbHealthApplyPeerView(struct occlIbHealth* health, int readDev) {
  const int threshold = occlIbHealthThreshold();
  const uint64_t* view = &health->devs[readDev].buf[occlIbHealthPeerWord(0)];
  bool changed = false;
  for (int d = 0; d < health->ndevs; d++) {
    const uint64_t word = __atomic_load_n(&view[d], __ATOMIC_RELAXED);
    if (!occlIbHealthWordValid(word)) continue;
    const bool portDown = occlIbHealthWordPortDown(word);
    const bool peerDown = portDown || occlIbHealthWordFailures(word) >= threshold;
    struct occlIbHealthDev* hd = &health->devs[d];
    if (!occlIbHealthRecordPeer(hd, peerDown, threshold)) continue;
    changed = true;
    if (occlIbHealthIsDown(hd)) {
      WARN("NET/IB : Health probe: path of devIndex %d (%s:%d) on comm %p is DOWN (peer reports %s, read on devIndex %d).", d,
           ncclIbDevs[hd->ibDevN].devName, hd->ibPort, health->comm, portDown ? "its port down" : "its probes failing", readDev);
    } else {
      INFO(NCCL_NET, "NET/IB : Health probe: path of devIndex %d (%s:%d) on comm %p is UP again.", d,
           ncclIbDevs[hd->ibDevN].devName, hd->ibPort, health->comm);
    }
  }
  if (changed) __atomic_add_fetch(&health->eventSeq, 1, __ATOMIC_RELEASE);
  return changed;
}

bool occlIbHealthPollDev(struct occlIbHealth* health, int devIndex, uint64_t now, uint64_t* rebuildBlockedUntilNs) {
  struct occlIbHealthDev* hd = &health->devs[devIndex];
  bool changed = false;

  if (hd->probeOutstanding) {
    struct ibv_wc wcs[4];
    int n = 0;
    if (wrap_ibv_poll_cq(hd->cq, 4, wcs, &n) == ncclSuccess) {
      for (int i = 0; i < n; i++) {
        if (!hd->probeOutstanding || wcs[i].wr_id != hd->probeWrId) continue;  // stale completion
        if (wcs[i].status == IBV_WC_SUCCESS) {
          hd->probeOutstanding = false;
          hd->probeMisses = 0;
          // The peer's view first, so a success cannot declare this path UP while the peer still
          // reports it down.
          (void)occlIbHealthApplyPeerView(health, devIndex);
          changed |= occlIbHealthRecordProbe(hd, true, occlIbHealthThreshold());
          // After a local link flap, the peer cannot reach this side although
          // this side reaches the peer: the local responder's cached GID went
          // stale. Rebuild it with the PSN the peer will retry with.
          const uint64_t peerWord = __atomic_load_n(&hd->buf[occlIbHealthPeerWord(devIndex)], __ATOMIC_RELAXED);
          const uint64_t localPortActiveNs = __atomic_load_n(&ncclIbDevs[hd->ibDevN].portActiveNs, __ATOMIC_RELAXED);
          const bool flapped = localPortActiveNs > hd->respPortActiveNs;
          if (flapped && occlIbHealthWordValid(peerWord) && occlIbHealthWordFailures(peerWord) == 0) {
            hd->respPortActiveNs = localPortActiveNs;  // the peer reaches us again: episode closed
            hd->respRebuildAttempts = 0;
          } else if (flapped && occlIbHealthWordValid(peerWord) &&
                     occlIbHealthWordFailures(peerWord) >= OCCL_IB_HEALTH_PEER_FAILURES_FOR_RESPONDER_REBUILD &&
                     hd->respRebuildAttempts < OCCL_IB_HEALTH_RESPONDER_REBUILD_MAX_ATTEMPTS &&
                     now >= hd->respRebuildBlockedUntilNs) {
            hd->respRebuildBlockedUntilNs = now + OCCL_IB_HEALTH_RESPONDER_REBUILD_BACKOFF_NS;
            hd->respRebuildAttempts++;
            const uint32_t rqPsn = occlIbHealthWordPsn(peerWord);
            if (occlIbHealthRebuildResponder(hd, rqPsn) == ncclSuccess) {
              hd->respRebuilds++;
              INFO(NCCL_NET, "NET/IB : Health probe: rebuilt responder of devIndex %d (%s:%d) on comm %p for the peer's failing probes (rq_psn=%u).",
                   devIndex, ncclIbDevs[hd->ibDevN].devName, hd->ibPort, health->comm, rqPsn);
            }
          }
        } else {
          TRACE(NCCL_NET, "NET/IB: health probe failed on comm %p devIndex %d: %s", health->comm, devIndex, ibvWcStatusStr(wcs[i].status));
          changed |= occlIbHealthFailProbe(hd);
        }
      }
    }
    if (hd->probeOutstanding && now - hd->probePostNs > OCCL_IB_HEALTH_STUCK_PROBE_NS) changed |= occlIbHealthFailProbe(hd);
    changed |= occlIbHealthCountMisses(hd, now);
  }

  const ncclIbDev* ibDev = &ncclIbDevs[hd->ibDevN];
  const uint64_t portErrNs = __atomic_load_n(&ibDev->portErrNs, __ATOMIC_RELAXED);
  const uint64_t portActiveNs = __atomic_load_n(&ibDev->portActiveNs, __ATOMIC_RELAXED);
  const bool portDown = portErrNs != 0 && portErrNs > portActiveNs;
  if (portDown) {
    changed |= occlIbHealthRecordPortDown(hd);
  } else if (hd->reqQpBroken && !hd->probeOutstanding && now >= rebuildBlockedUntilNs[hd->ibDevN]) {
    if (occlIbHealthRebuildRequester(hd) == ncclSuccess) {
      hd->reqQpBroken = false;
    } else {
      rebuildBlockedUntilNs[hd->ibDevN] = now + OCCL_IB_HEALTH_REBUILD_BACKOFF_NS;
    }
  }

  if (!portDown && !hd->reqQpBroken && !hd->probeOutstanding && now - hd->lastProbeNs >= occlIbHealthIntervalNs()) {
    struct ibv_sge sge;
    memset(&sge, 0, sizeof(sge));
    sge.addr = (uint64_t)&hd->buf[occlIbHealthPeerWord(0)];
    sge.length = sizeof(uint64_t) * health->ndevs;
    sge.lkey = hd->mr->lkey;
    struct ibv_send_wr wr;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = OCCL_IB_HEALTH_WR_ID_BASE | (++health->wrIdSeq & 0xffffffffULL);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_READ;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.wr.rdma.remote_addr = hd->remTargetAddr;
    wr.wr.rdma.rkey = hd->remTargetRkey;
    struct ibv_send_wr* badWr = nullptr;
    hd->lastProbeNs = now;
    hd->outstandingPsn = hd->nextPsn;
    if (wrap_ibv_post_send(hd->reqQp, &wr, &badWr) == ncclSuccess) {
      hd->probeWrId = wr.wr_id;
      hd->probePostNs = now;
      hd->probeMisses = 0;
      hd->probeOutstanding = true;
      hd->nextPsn = (hd->nextPsn + 1) & OCCL_IB_HEALTH_PSN_MASK;
    } else {
      changed |= occlIbHealthFailProbe(hd);
    }
  }

  // Publish, in every device's buffer, the PSN the peer's responder must expect next, the failure
  // streak and the local port state of this path.
  const uint32_t publishedPsn = (hd->probeOutstanding || hd->reqQpBroken) ? hd->outstandingPsn : hd->nextPsn;
  const uint64_t word = occlIbHealthEncodeWord(publishedPsn, hd->consecutiveFailures, portDown);
  for (int e = 0; e < health->ndevs; e++) {
    __atomic_store_n(&health->devs[e].buf[occlIbHealthPubWord(devIndex)], word, __ATOMIC_RELAXED);
  }

  if (changed) {
    __atomic_add_fetch(&health->eventSeq, 1, __ATOMIC_RELEASE);
    if (occlIbHealthIsDown(hd)) {
      WARN("NET/IB : Health probe: path of devIndex %d (%s:%d) on comm %p is DOWN (%s).", devIndex,
           ncclIbDevs[hd->ibDevN].devName, hd->ibPort, health->comm, portDown ? "local port down" : "probes failed");
    } else {
      INFO(NCCL_NET, "NET/IB : Health probe: path of devIndex %d (%s:%d) on comm %p is UP again.", devIndex,
           ncclIbDevs[hd->ibDevN].devName, hd->ibPort, health->comm);
    }
  }
  return changed;
}
