/*************************************************************************
 * Copyright (c) 2026 Oracle and/or its affiliates.
 * SPDX-License-Identifier: UPL-1.0
 *
 * Licensed under the Universal Permissive License (UPL), Version 1.0.
 * See LICENSE.txt.
 *************************************************************************/

#include "test_net_ib_state.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "connect.h"
#include "ibvwrap.h"
#include "p2p_resiliency.h"

namespace {

/** @brief Injected outcomes and observations of the verbs calls made by the health module. */
struct HealthFakes {
  int postSendCalls = 0;
  int postSendError = 0;
  struct ibv_send_wr lastWr = {};
  struct ibv_sge lastSge = {};
  struct ibv_wc completions[4] = {};
  int completionCount = 0;
  int modifyOnceCalls = 0;
  int modifyOnceFailAt = -1;  // 1-based call number that fails, -1 for never
  enum ibv_qp_state lastModifyState = IBV_QPS_RESET;
  uint32_t lastSqPsn = 0;
  uint32_t lastRqPsn = 0;
  struct ibv_qp* lastModifyQp = nullptr;
  int initCalls = 0;
  int fillRtrCalls = 0;
  int getGidIndexCalls = 0;
  std::string stages;
};

HealthFakes fakes;
struct ibv_context fakeContext = {};
struct ibv_cq fakeCq = {};
struct ibv_qp fakeReqQp = {};
struct ibv_qp fakeReqQp2 = {};
struct ibv_qp fakeRespQp = {};
struct ibv_mr fakeMr = {};
int64_t healthParamEnable = 1;
int64_t healthParamDeadlineMs = -1;  // -1: the module default

int FakePostSend(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** badWr) {
  (void)qp;
  fakes.postSendCalls++;
  fakes.lastWr = *wr;
  if (wr->sg_list != nullptr) fakes.lastSge = *wr->sg_list;
  if (fakes.postSendError != 0 && badWr != nullptr) *badWr = wr;
  return fakes.postSendError;
}

int FakePollCq(struct ibv_cq* cq, int count, struct ibv_wc* wc) {
  (void)cq;
  int n = std::min(count, fakes.completionCount);
  for (int i = 0; i < n; i++) wc[i] = fakes.completions[i];
  fakes.completionCount = 0;
  return n;
}

/** @brief Queues one completion for the outstanding probe. */
void QueueProbeCompletion(enum ibv_wc_status status) {
  fakes.completions[0] = {};
  fakes.completions[0].wr_id = fakes.lastWr.wr_id;
  fakes.completions[0].status = status;
  fakes.completionCount = 1;
}

/** @brief Returns the parameter values used by these tests (probing enabled, defaults otherwise). */
int64_t LoadHealthParameterForTest(char const* name, int64_t defaultValue, int64_t uninitialized,
    int64_t* cache, int8_t* noCache) {
  (void)uninitialized;
  (void)cache;
  *noCache = 1;
  if (std::strcmp(name, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE") == 0) return healthParamEnable;
  if (std::strcmp(name, "OCCL_NET_IB_RESILIENCY_HEALTH_PROBE_DEADLINE_MS") == 0 && healthParamDeadlineMs >= 0) {
    return healthParamDeadlineMs;
  }
  return defaultValue;
}

/** @brief Allocates zeroed storage for the health module under test. */
ncclResult_t HealthTestMalloc(void** ptr, size_t bytes) {
  *ptr = std::calloc(1, bytes);
  return *ptr == nullptr ? ncclSystemError : ncclSuccess;
}

}  // namespace

// Test doubles for the transport functions the health module calls.
ncclResult_t occlIbvModifyQpOnce(struct ibv_qp* qp, struct ibv_qp_attr* attr, int mask) {
  (void)qp;
  (void)mask;
  fakes.modifyOnceCalls++;
  fakes.lastModifyState = attr->qp_state;
  fakes.lastModifyQp = qp;
  if (attr->qp_state == IBV_QPS_RTR) fakes.lastRqPsn = attr->rq_psn;
  if (attr->qp_state == IBV_QPS_RESET) fakes.stages += "R";
  if (attr->qp_state == IBV_QPS_RTR) fakes.stages += "T";
  if (attr->qp_state == IBV_QPS_RTS) {
    fakes.stages += "S";
    fakes.lastSqPsn = attr->sq_psn;
  }
  return fakes.modifyOnceCalls == fakes.modifyOnceFailAt ? ncclSystemError : ncclSuccess;
}
ncclResult_t wrap_ibv_modify_qp(struct ibv_qp* qp, struct ibv_qp_attr* attr, int mask) {
  return occlIbvModifyQpOnce(qp, attr, mask);
}
ncclResult_t ibQpToInit(struct ibv_qp* qp, uint8_t port, unsigned int access) {
  (void)qp;
  (void)port;
  (void)access;
  fakes.initCalls++;
  fakes.stages += "I";
  return ncclSuccess;
}
void occlIbFillRtrAttr(struct ibv_qp_attr* attr, int* attrMask, struct ncclIbGidInfo* gid, uint32_t qpn,
    struct ncclIbDevInfo* info, enum ibv_mtu mtu, bool fifoTc, int tc, int sl) {
  (void)gid;
  (void)info;
  (void)mtu;
  (void)fifoTc;
  (void)tc;
  (void)sl;
  fakes.fillRtrCalls++;
  memset(attr, 0, sizeof(*attr));
  attr->qp_state = IBV_QPS_RTR;
  attr->dest_qp_num = qpn;
  *attrMask = IBV_QP_STATE;
}
ncclResult_t ncclIbGetGidIndex(struct ibv_context* context, uint8_t port, struct ibv_port_attr* attr, int* gidIndex) {
  (void)context;
  (void)port;
  (void)attr;
  fakes.getGidIndexCalls++;
  *gidIndex = 3;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_query_gid(struct ibv_context* context, uint8_t port, int index, union ibv_gid* gid) {
  (void)context;
  (void)port;
  (void)index;
  memset(gid, 0, sizeof(*gid));
  return ncclSuccess;
}
ncclResult_t ncclIbCreateQp(struct ncclIbQpCreateAttr* attrs, void* context, struct ncclIbQp* qp) {
  (void)attrs;
  (void)context;
  (void)qp;
  return ncclInternalError;
}
ncclResult_t ncclIbRtrQp(struct ibv_qp* qp, struct ncclIbGidInfo* gid, uint32_t qpn, struct ncclIbDevInfo* info,
    enum ibv_mtu mtu, bool fifoTc, int tc, int sl) {
  (void)qp; (void)gid; (void)qpn; (void)info; (void)mtu; (void)fifoTc; (void)tc; (void)sl;
  return ncclSuccess;
}
ncclResult_t ncclIbRtsQp(struct ibv_qp* qp) {
  (void)qp;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_reg_mr(struct ibv_mr** mr, struct ibv_pd* pd, void* addr, size_t len, int access) {
  (void)pd; (void)addr; (void)len; (void)access;
  *mr = &fakeMr;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_dereg_mr(struct ibv_mr* mr) {
  (void)mr;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_create_cq(struct ibv_cq** cq, struct ibv_context* context, int cqe, void* cqContext,
    struct ibv_comp_channel* channel, int vector) {
  (void)context; (void)cqe; (void)cqContext; (void)channel; (void)vector;
  *cq = &fakeCq;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_destroy_cq(struct ibv_cq* cq) {
  (void)cq;
  return ncclSuccess;
}
ncclResult_t wrap_ibv_destroy_qp(struct ibv_qp* qp) {
  (void)qp;
  return ncclSuccess;
}
struct ncclIbNetCommDevBase* ncclIbGetNetCommDevBase(ncclIbNetCommBase* base, int devIndex) {
  (void)base;
  (void)devIndex;
  return nullptr;
}

#define ncclLoadParam LoadHealthParameterForTest
#undef ncclIbMalloc
#define ncclIbMalloc(pointer, bytes) HealthTestMalloc((pointer), (bytes))
#include "../occl_health_probe.cc"  // NOLINT(build/include)
#undef ncclIbMalloc
#undef ncclLoadParam

namespace {

constexpr uint64_t kSecondNs = 1000000000ULL;

/** @brief One connected device ready to probe, with fake verbs objects. */
struct HealthPollTest : public ::testing::Test {
  void SetUp() override {
    fakes = HealthFakes{};
    healthParamEnable = 1;
    healthParamDeadlineMs = -1;
    memset(&health, 0, sizeof(health));
    memset(buf, 0, sizeof(buf));
    memset(buf2, 0, sizeof(buf2));
    memset(&fakeContext, 0, sizeof(fakeContext));
    fakeContext.ops.post_send = FakePostSend;
    fakeContext.ops.poll_cq = FakePollCq;
    fakeCq.context = &fakeContext;
    fakeReqQp.context = &fakeContext;
    fakeMr.lkey = 0x11;
    ncclIbDevs[0].context = &fakeContext;
    ncclIbDevs[0].portNum = 1;
    ncclIbDevs[0].portActiveNs = 0;
    ncclIbDevs[0].portErrNs = 0;
    health.ndevs = 1;
    struct occlIbHealthDev* hd = &health.devs[0];
    hd->reqQp = &fakeReqQp;
    hd->respQp = &fakeRespQp;
    hd->remReqQpn = 78;
    hd->cq = &fakeCq;
    hd->mr = &fakeMr;
    hd->buf = buf;
    hd->ibDevN = 0;
    hd->ibPort = 1;
    hd->remRespQpn = 77;
    hd->remTargetAddr = 0x1000;
    hd->remTargetRkey = 0x22;
    now = 100 * kSecondNs;
    memset(blocked, 0, sizeof(blocked));
  }

  /** @brief Adds a second connected device (ncclIbDevs[1]) with its own probe buffer. */
  void AddSecondDevice() {
    fakeReqQp2.context = &fakeContext;
    ncclIbDevs[1].context = &fakeContext;
    ncclIbDevs[1].portNum = 1;
    ncclIbDevs[1].portActiveNs = 0;
    ncclIbDevs[1].portErrNs = 0;
    health.ndevs = 2;
    struct occlIbHealthDev* hd = &health.devs[1];
    *hd = health.devs[0];
    hd->reqQp = &fakeReqQp2;
    hd->buf = buf2;
    hd->ibDevN = 1;
    hd->remTargetAddr = 0x2000;
  }

  /** @brief Queues a completion for the probe outstanding on device @p d. */
  void QueueFor(int d, enum ibv_wc_status status) {
    QueueProbeCompletion(status);
    fakes.completions[0].wr_id = health.devs[d].probeWrId;
  }

  /** @brief Polls device @p d after advancing time by one interval, completing its probe with @p status first. */
  bool StepDev(int d, enum ibv_wc_status status) {
    QueueFor(d, status);
    now += occlIbHealthIntervalNs();
    return occlIbHealthPollDev(&health, d, now, blocked);
  }

  /** @brief Arms both devices: each posts a probe and sees it succeed. */
  void ArmBothDevices() {
    Step();
    CompleteProbe(IBV_WC_SUCCESS);
    now += 1;
    occlIbHealthPollDev(&health, 1, now, blocked);
    StepDev(1, IBV_WC_SUCCESS);
    ASSERT_TRUE(health.devs[0].armed);
    ASSERT_TRUE(health.devs[1].armed);
  }

  /** @brief Advances time by one probe interval and polls the device once. */
  bool Step() {
    now += occlIbHealthIntervalNs();
    return occlIbHealthPollDev(&health, 0, now, blocked);
  }

  /** @brief Completes the outstanding probe with @p status at the next step. */
  bool CompleteProbe(enum ibv_wc_status status) {
    QueueFor(0, status);
    return Step();
  }

  struct occlIbHealth health;
  uint64_t buf[OCCL_IB_HEALTH_BUF_WORDS] = {};
  uint64_t buf2[OCCL_IB_HEALTH_BUF_WORDS] = {};
  uint64_t blocked[MAX_IB_DEVS] = {};
  uint64_t now = 0;
};

}  // namespace

/** @brief Verifies the UP/DOWN state machine, arming and thresholds. */
TEST(OcclIbHealthStateTest, RecordProbeTransitions) {
  struct occlIbHealthDev dev = {};
  // Failures before the first success never declare a path down.
  for (int i = 0; i < 5; i++) EXPECT_FALSE(occlIbHealthRecordProbe(&dev, false, 3));
  EXPECT_FALSE(occlIbHealthIsDown(&dev));
  EXPECT_FALSE(occlIbHealthRecordPortDown(&dev));

  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, true, 3));
  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, false, 3));
  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, false, 3));
  // A success in between resets the failure streak.
  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, true, 3));
  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, false, 3));
  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, false, 3));
  EXPECT_TRUE(occlIbHealthRecordProbe(&dev, false, 3));
  EXPECT_TRUE(occlIbHealthIsDown(&dev));
  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, false, 3));

  // Recovery needs the same number of consecutive successes.
  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, true, 3));
  EXPECT_FALSE(occlIbHealthRecordProbe(&dev, true, 3));
  EXPECT_TRUE(occlIbHealthRecordProbe(&dev, true, 3));
  EXPECT_FALSE(occlIbHealthIsDown(&dev));

  // A local port-down declares an armed path down at once, only once.
  EXPECT_TRUE(occlIbHealthRecordPortDown(&dev));
  EXPECT_FALSE(occlIbHealthRecordPortDown(&dev));
  EXPECT_TRUE(occlIbHealthIsDown(&dev));
}

/** @brief Verifies the per-minute failover window used by the rate cap. */
TEST(OcclIbHealthStateTest, FailoverRateWindow) {
  struct occlIbHealthDev dev = {};
  const uint64_t t0 = 1000 * kSecondNs;
  EXPECT_EQ(occlIbHealthRecentFailovers(&dev, t0), 0);
  occlIbHealthRecordFailover(&dev, t0);
  occlIbHealthRecordFailover(&dev, t0 + 10 * kSecondNs);
  EXPECT_EQ(occlIbHealthRecentFailovers(&dev, t0 + 20 * kSecondNs), 2);
  EXPECT_EQ(occlIbHealthRecentFailovers(&dev, t0 + 65 * kSecondNs), 1);
  EXPECT_EQ(occlIbHealthRecentFailovers(&dev, t0 + 75 * kSecondNs), 0);
  for (int i = 0; i < 2 * OCCL_IB_HEALTH_RATE_SLOTS; i++) occlIbHealthRecordFailover(&dev, t0 + 80 * kSecondNs);
  EXPECT_EQ(occlIbHealthRecentFailovers(&dev, t0 + 81 * kSecondNs), OCCL_IB_HEALTH_RATE_SLOTS);
}

/** @brief Verifies probe posting, success handling and the probe interval. */
TEST_F(HealthPollTest, PostsProbesAtTheInterval) {
  EXPECT_FALSE(Step());
  ASSERT_EQ(fakes.postSendCalls, 1);
  EXPECT_EQ(fakes.lastWr.opcode, IBV_WR_RDMA_READ);
  EXPECT_EQ(fakes.lastWr.wr.rdma.remote_addr, 0x1000u);
  EXPECT_EQ(fakes.lastWr.wr.rdma.rkey, 0x22u);
  EXPECT_EQ(fakes.lastSge.lkey, 0x11u);
  EXPECT_EQ(fakes.lastSge.addr, (uint64_t)&buf[occlIbHealthPeerWord(0)]);
  EXPECT_EQ(fakes.lastSge.length, sizeof(uint64_t));  // the peer's view of the single path
  EXPECT_TRUE(health.devs[0].probeOutstanding);

  // No second probe while one is outstanding.
  now += 1;
  EXPECT_FALSE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_EQ(fakes.postSendCalls, 1);

  EXPECT_FALSE(CompleteProbe(IBV_WC_SUCCESS));
  EXPECT_TRUE(health.devs[0].armed);
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[0]));
  EXPECT_EQ(fakes.postSendCalls, 2);
  EXPECT_EQ(health.eventSeq, 0u);

  // A completion for an older work request is ignored.
  fakes.completions[0] = {};
  fakes.completions[0].wr_id = 12345;
  fakes.completions[0].status = IBV_WC_RETRY_EXC_ERR;
  fakes.completionCount = 1;
  now += 1;
  EXPECT_FALSE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_TRUE(health.devs[0].probeOutstanding);
  EXPECT_EQ(health.devs[0].consecutiveFailures, 0);
}

/** @brief Verifies that consecutive failed probes declare the path DOWN and rebuild the requester. */
TEST_F(HealthPollTest, ConsecutiveFailuresDeclareDownAndRebuild) {
  Step();
  CompleteProbe(IBV_WC_SUCCESS);  // arms the path; second probe posted (PSN 1)
  const uint32_t failedPsn = health.devs[0].outstandingPsn;
  EXPECT_EQ(failedPsn, 1u);

  // First failure: the requester is rebuilt (RESET, INIT, RTR, RTS) at the failed probe's PSN.
  EXPECT_FALSE(CompleteProbe(IBV_WC_RETRY_EXC_ERR));
  EXPECT_EQ(fakes.stages, "RITS");
  EXPECT_EQ(fakes.lastSqPsn, failedPsn);
  EXPECT_EQ(fakes.getGidIndexCalls, 1);
  EXPECT_FALSE(health.devs[0].reqQpBroken);
  EXPECT_TRUE(health.devs[0].probeOutstanding);  // next probe already posted at the same PSN
  EXPECT_EQ(health.devs[0].outstandingPsn, failedPsn);

  EXPECT_FALSE(CompleteProbe(IBV_WC_RETRY_EXC_ERR));
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[0]));
  EXPECT_TRUE(CompleteProbe(IBV_WC_RETRY_EXC_ERR));
  EXPECT_TRUE(occlIbHealthIsDown(&health.devs[0]));
  EXPECT_EQ(health.eventSeq, 1u);

  // Three successes bring it back UP.
  EXPECT_FALSE(CompleteProbe(IBV_WC_SUCCESS));
  EXPECT_FALSE(CompleteProbe(IBV_WC_SUCCESS));
  EXPECT_TRUE(CompleteProbe(IBV_WC_SUCCESS));
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[0]));
  EXPECT_EQ(health.eventSeq, 2u);
}

/** @brief Verifies that a failed requester rebuild backs off instead of retrying every tick. */
TEST_F(HealthPollTest, RebuildFailureBacksOff) {
  Step();
  CompleteProbe(IBV_WC_SUCCESS);
  fakes.modifyOnceFailAt = 1;  // RESET of the rebuild fails
  CompleteProbe(IBV_WC_RETRY_EXC_ERR);
  EXPECT_TRUE(health.devs[0].reqQpBroken);
  EXPECT_GT(blocked[0], now);
  const int modifies = fakes.modifyOnceCalls;
  now += 1;
  occlIbHealthPollDev(&health, 0, now, blocked);
  EXPECT_EQ(fakes.modifyOnceCalls, modifies);
  EXPECT_FALSE(health.devs[0].probeOutstanding);

  now = blocked[0];
  fakes.modifyOnceFailAt = -1;
  occlIbHealthPollDev(&health, 0, now, blocked);
  EXPECT_FALSE(health.devs[0].reqQpBroken);
  EXPECT_TRUE(health.devs[0].probeOutstanding);
}

/** @brief Verifies that a local port-down declares the path DOWN at once and pauses probing. */
TEST_F(HealthPollTest, LocalPortDownIsImmediate) {
  Step();
  CompleteProbe(IBV_WC_SUCCESS);
  QueueProbeCompletion(IBV_WC_SUCCESS);
  ncclIbDevs[0].portErrNs = now;
  now += 1;
  EXPECT_TRUE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_TRUE(occlIbHealthIsDown(&health.devs[0]));
  const int posts = fakes.postSendCalls;
  Step();
  Step();
  EXPECT_EQ(fakes.postSendCalls, posts);

  // Port back up: probing resumes and three successes bring the path UP.
  ncclIbDevs[0].portActiveNs = now + 1;
  Step();
  EXPECT_EQ(fakes.postSendCalls, posts + 1);
  EXPECT_FALSE(CompleteProbe(IBV_WC_SUCCESS));
  EXPECT_FALSE(CompleteProbe(IBV_WC_SUCCESS));
  EXPECT_TRUE(CompleteProbe(IBV_WC_SUCCESS));
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[0]));
}

/** @brief Verifies the word published to the peer (PSN and failure streak). */
TEST_F(HealthPollTest, PublishesPsnAndFailureStreak) {
  Step();
  EXPECT_TRUE(occlIbHealthWordValid(buf[0]));
  EXPECT_EQ(occlIbHealthWordPsn(buf[0]), 0u);  // probe 0 outstanding
  EXPECT_EQ(occlIbHealthWordFailures(buf[0]), 0);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(occlIbHealthWordPsn(buf[0]), 1u);  // probe 1 outstanding
  CompleteProbe(IBV_WC_RETRY_EXC_ERR);
  EXPECT_EQ(occlIbHealthWordPsn(buf[0]), 1u);  // retried at the same PSN
  EXPECT_EQ(occlIbHealthWordFailures(buf[0]), 1);
  EXPECT_EQ(occlIbHealthEncodeWord(5, 300) >> OCCL_IB_HEALTH_WORD_FAIL_SHIFT & 0xff, 255u);
  EXPECT_FALSE(occlIbHealthWordPortDown(buf[0]));
}

/** @brief Verifies that every path's word is published in every device's buffer and probes read the whole view. */
TEST_F(HealthPollTest, PublishesEveryPathInEveryDeviceBuffer) {
  AddSecondDevice();
  Step();
  EXPECT_EQ(fakes.lastSge.addr, (uint64_t)&buf[occlIbHealthPeerWord(0)]);
  EXPECT_EQ(fakes.lastSge.length, 2 * sizeof(uint64_t));
  EXPECT_TRUE(occlIbHealthWordValid(buf[occlIbHealthPubWord(0)]));
  EXPECT_EQ(buf2[occlIbHealthPubWord(0)], buf[occlIbHealthPubWord(0)]);

  // A local port-down of path 1 is published, with the port-down bit, through both devices.
  ncclIbDevs[1].portErrNs = now;
  now += 1;
  occlIbHealthPollDev(&health, 1, now, blocked);
  EXPECT_TRUE(occlIbHealthWordPortDown(buf[occlIbHealthPubWord(1)]));
  EXPECT_TRUE(occlIbHealthWordPortDown(buf2[occlIbHealthPubWord(1)]));
  EXPECT_FALSE(occlIbHealthWordPortDown(buf[occlIbHealthPubWord(0)]));
}

/** @brief Verifies that the peer's port-down report, read on a healthy device, takes the other path DOWN at once. */
TEST_F(HealthPollTest, PeerReportedPortDownTakesPathDown) {
  AddSecondDevice();
  ArmBothDevices();
  const uint32_t seq = health.eventSeq;

  // Device 0's probe reads the peer's view: its port of path 1 is down.
  buf[occlIbHealthPeerWord(1)] = occlIbHealthEncodeWord(0, 0, true);
  EXPECT_FALSE(CompleteProbe(IBV_WC_SUCCESS));  // device 0 itself is unchanged
  EXPECT_TRUE(occlIbHealthIsDown(&health.devs[1]));
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[0]));
  EXPECT_EQ(health.eventSeq, seq + 1);

  // Path 1's own successes do not bring it back while the peer still reports it down.
  for (int i = 0; i < 4; i++) EXPECT_FALSE(StepDev(1, IBV_WC_SUCCESS));
  EXPECT_TRUE(occlIbHealthIsDown(&health.devs[1]));

  // Once the peer's report clears, the next read brings path 1 UP (own successes already counted).
  buf[occlIbHealthPeerWord(1)] = occlIbHealthEncodeWord(0, 0, false);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[1]));
  EXPECT_EQ(health.eventSeq, seq + 2);
}

/** @brief Verifies that the peer's failing probes take a path DOWN only at the failure threshold. */
TEST_F(HealthPollTest, PeerProbeFailuresTakePathDownAtThreshold) {
  AddSecondDevice();
  ArmBothDevices();
  buf[occlIbHealthPeerWord(1)] = occlIbHealthEncodeWord(7, 2);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[1]));
  buf[occlIbHealthPeerWord(1)] = occlIbHealthEncodeWord(7, 3);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_TRUE(occlIbHealthIsDown(&health.devs[1]));

  // The peer's own successes reset its streak; path 1 comes back once its own probes have succeeded.
  buf[occlIbHealthPeerWord(1)] = occlIbHealthEncodeWord(8, 0);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_TRUE(occlIbHealthIsDown(&health.devs[1]));  // path 1 has only 1 own success so far
  EXPECT_FALSE(StepDev(1, IBV_WC_SUCCESS));
  EXPECT_TRUE(StepDev(1, IBV_WC_SUCCESS));
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[1]));
}

/** @brief Verifies that the peer's report never takes down a path whose own probes never succeeded. */
TEST_F(HealthPollTest, PeerReportIgnoredForPathNeverArmed) {
  AddSecondDevice();
  Step();
  buf[occlIbHealthPeerWord(1)] = occlIbHealthEncodeWord(0, 9, true);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_FALSE(health.devs[1].armed);
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[1]));
  EXPECT_EQ(health.eventSeq, 0u);
}

/** @brief Verifies that the local responder is rebuilt after a local link flap when only the peer's probes fail. */
TEST_F(HealthPollTest, RebuildsResponderAfterLocalFlapForFailingPeer) {
  Step();
  // Without a local port flap, a failing peer (e.g. both sides in a black hole) never triggers a rebuild.
  buf[occlIbHealthPeerWord(0)] = occlIbHealthEncodeWord(41, 3);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(health.devs[0].respRebuilds, 0);

  // After a local port-active event, the peer reports 3 failed probes at PSN 41 while this side succeeds.
  ncclIbDevs[0].portActiveNs = now;
  fakes.stages.clear();
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(health.devs[0].respRebuilds, 1);
  EXPECT_EQ(fakes.stages, "RITS");
  EXPECT_EQ(fakes.lastRqPsn, 41u);
  EXPECT_EQ(fakes.lastModifyQp, &fakeRespQp);

  // Backed off: no second rebuild within 2 s even if the peer still fails.
  buf[occlIbHealthPeerWord(0)] = occlIbHealthEncodeWord(41, 4);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(health.devs[0].respRebuilds, 1);
  now += OCCL_IB_HEALTH_RESPONDER_REBUILD_BACKOFF_NS;
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(health.devs[0].respRebuilds, 2);
  now += OCCL_IB_HEALTH_RESPONDER_REBUILD_BACKOFF_NS;
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(health.devs[0].respRebuilds, 3);
  // At most 3 attempts per flap.
  now += OCCL_IB_HEALTH_RESPONDER_REBUILD_BACKOFF_NS;
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(health.devs[0].respRebuilds, 3);

  // Once the peer reaches us again the episode closes; a later failing streak needs a new flap.
  buf[occlIbHealthPeerWord(0)] = occlIbHealthEncodeWord(50, 0);
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(health.devs[0].respPortActiveNs, ncclIbDevs[0].portActiveNs);
  EXPECT_EQ(health.devs[0].respRebuildAttempts, 0);
  buf[occlIbHealthPeerWord(0)] = occlIbHealthEncodeWord(51, 5);
  now += OCCL_IB_HEALTH_RESPONDER_REBUILD_BACKOFF_NS;
  CompleteProbe(IBV_WC_SUCCESS);
  EXPECT_EQ(health.devs[0].respRebuilds, 3);
}

/** @brief Verifies that a probe past its deadline counts as failed once, then once per interval, without a rebuild. */
TEST_F(HealthPollTest, DeadlineMissesCountEveryInterval) {
  Step();
  CompleteProbe(IBV_WC_SUCCESS);  // armed; the next probe is outstanding
  const uint64_t posted = health.devs[0].probePostNs;
  const uint64_t deadline = 250 * 1000000ULL;
  now = posted + deadline - 1;
  EXPECT_FALSE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_EQ(health.devs[0].consecutiveFailures, 0);
  now = posted + deadline;
  EXPECT_FALSE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_EQ(health.devs[0].consecutiveFailures, 1);
  EXPECT_TRUE(health.devs[0].probeOutstanding);
  EXPECT_FALSE(health.devs[0].reqQpBroken);
  now = posted + deadline + occlIbHealthIntervalNs();
  EXPECT_FALSE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_EQ(health.devs[0].consecutiveFailures, 2);
  now += occlIbHealthIntervalNs();
  EXPECT_TRUE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_TRUE(occlIbHealthIsDown(&health.devs[0]));
  EXPECT_EQ(fakes.modifyOnceCalls, 0) << "Deadline misses must not rebuild the requester";

  // The transport error that eventually follows is not counted again; it rebuilds the requester.
  QueueFor(0, IBV_WC_RETRY_EXC_ERR);
  now += 1;
  occlIbHealthPollDev(&health, 0, now, blocked);
  EXPECT_EQ(health.devs[0].consecutiveFailures, 3);
  EXPECT_EQ(fakes.stages, "RITS");
}

/** @brief Verifies that a late success (e.g. after one retransmission) resets the failure streak. */
TEST_F(HealthPollTest, LateSuccessResetsFailureStreak) {
  Step();
  CompleteProbe(IBV_WC_SUCCESS);
  now = health.devs[0].probePostNs + 250 * 1000000ULL + occlIbHealthIntervalNs();
  occlIbHealthPollDev(&health, 0, now, blocked);
  EXPECT_EQ(health.devs[0].consecutiveFailures, 2);
  QueueFor(0, IBV_WC_SUCCESS);
  now += 1;
  EXPECT_FALSE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_EQ(health.devs[0].consecutiveFailures, 0);
  EXPECT_EQ(health.devs[0].probeMisses, 0);
  EXPECT_FALSE(occlIbHealthIsDown(&health.devs[0]));
}

/** @brief Verifies that a zero deadline leaves failure detection to the probe QP's transport errors. */
TEST_F(HealthPollTest, ZeroDeadlineCountsOnlyTransportErrors) {
  healthParamDeadlineMs = 0;
  Step();
  CompleteProbe(IBV_WC_SUCCESS);
  now += 5 * kSecondNs;
  EXPECT_FALSE(occlIbHealthPollDev(&health, 0, now, blocked));
  EXPECT_EQ(health.devs[0].consecutiveFailures, 0);
  EXPECT_TRUE(health.devs[0].probeOutstanding);
}

/** @brief Verifies that a post error counts as a failed probe. */
TEST_F(HealthPollTest, PostErrorCountsAsFailure) {
  Step();
  CompleteProbe(IBV_WC_SUCCESS);  // second probe outstanding
  fakes.postSendError = 1;
  EXPECT_FALSE(CompleteProbe(IBV_WC_SUCCESS));  // completes it, then the third post fails
  EXPECT_EQ(health.devs[0].consecutiveFailures, 1);
  EXPECT_TRUE(health.devs[0].reqQpBroken);
  EXPECT_FALSE(health.devs[0].probeOutstanding);
}

/** @brief Verifies that probing stays off for a context when disabled or when the peer has none. */
TEST(OcclIbHealthConnectTest, DisabledOrPeerWithoutHealthQps) {
  healthParamEnable = 0;
  EXPECT_FALSE(occlIbHealthProbeEnabled());
  ncclIbResiliency ctx = {};
  ncclIbResiliencyInfo info = {};
  EXPECT_EQ(occlIbHealthCreate(&ctx, &info), ncclSuccess);
  EXPECT_EQ(ctx.health, nullptr);
  EXPECT_EQ(info.healthReqQpn[0], 0u);

  // A peer that sent no health QP numbers disables probing and releases local resources.
  healthParamEnable = 1;
  ctx.health = (struct occlIbHealth*)std::calloc(1, sizeof(struct occlIbHealth));
  ctx.health->ndevs = 2;
  ncclIbConnectionMetadata remote = {};
  remote.ndevs = 2;
  EXPECT_EQ(occlIbHealthConnect(&ctx, &remote), ncclSuccess);
  EXPECT_EQ(ctx.health, nullptr);
  EXPECT_EQ(occlIbHealthDestroy(&ctx), ncclSuccess);

  // A peer with health QPs but another probe-buffer format disables probing as well.
  ctx.health = (struct occlIbHealth*)std::calloc(1, sizeof(struct occlIbHealth));
  ctx.health->ndevs = 2;
  for (int d = 0; d < 2; d++) {
    remote.resiliencyInfo.healthReqQpn[d] = 10 + d;
    remote.resiliencyInfo.healthRespQpn[d] = 20 + d;
    remote.resiliencyInfo.healthTargetRkey[d] = 30 + d;
  }
  remote.resiliencyInfo.healthFormat = 0;
  EXPECT_EQ(occlIbHealthConnect(&ctx, &remote), ncclSuccess);
  EXPECT_EQ(ctx.health, nullptr);
}
