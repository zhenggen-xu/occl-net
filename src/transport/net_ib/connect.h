/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See third_party/licenses/Apache-2.0.txt for more license information
 *************************************************************************/

#ifndef NET_IB_CONNECT_H_
#define NET_IB_CONNECT_H_


#include "common.h"
#include "ibvwrap.h"

struct ncclIbQpCreateAttr {
  uint8_t ibPort;
  enum ibv_qp_type type;
  unsigned int accessFlags;
  struct ibv_cq* cq;
  struct ibv_pd* pd;
  uint32_t maxRecvWorkRequest;
  uint32_t maxSendWorkRequest;
};

// Per-QP connection metatdata
struct ncclIbQpInfo {
  uint32_t qpn;

  // Fields needed for ece (enhanced connection establishment)
  struct ibv_ece ece;
  int ece_supported;

  // The index of the device on which the QP was created. Allows the sender and
  // receiver side to have asymmetric device configuration, meaning the sender
  // and receiver can use different number of devices.
  int devIndex;
};

// Forced-mode device-list exchange, preceding all QP allocation. The prefix is
// checked independently so a legacy device list can be rejected without waiting
// for a larger message that the peer will never send. Ordinary mode is unchanged.
struct occlIbGeometryOffer {
  uint32_t magic;
  uint32_t version;
  uint32_t qpsPerConnection;
  uint32_t activeWidth;
  ncclNetVDeviceProps_t privateProps;
};

struct ncclIbResiliencyInfo {
  // QPs used for probing of data transfers in case of QP/device failures.
  struct ncclIbQpInfo probingQpsInfo[NCCL_IB_MAX_DEVS_PER_NIC];
  // Exposed peer-ready state used for QP rejoin synchronization.
  uint64_t readyStateAddr;
  uint32_t readyStateRkeys[NCCL_IB_MAX_DEVS_PER_NIC];
  // OCCL-NET health probing (OCCL_NET_IB_RESILIENCY_HEALTH_PROBE). Indexed by
  // the sender's local device index; all zero when the sender has it disabled.
  uint32_t healthReqQpn[NCCL_IB_MAX_DEVS_PER_NIC];
  uint32_t healthRespQpn[NCCL_IB_MAX_DEVS_PER_NIC];
  uint64_t healthTargetAddr[NCCL_IB_MAX_DEVS_PER_NIC];
  uint32_t healthTargetRkey[NCCL_IB_MAX_DEVS_PER_NIC];
  // Layout of the probe buffer (OCCL_IB_HEALTH_FORMAT_PEER_VIEW); zero when disabled.
  uint32_t healthFormat;
};

// Structure used to hold information needed to establish the communication
// between the sender and receiver.
// The structure is populated during the connection establishment phase and
// populated by each side of the connection before being sent to the remote
// peer. The remote peer uses the information passed to it from its peer to
// create and initialize its local resources.
struct ncclIbConnectionMetadata {
  struct ncclIbQpInfo qpInfo[NCCL_IB_MAX_QPS];
  struct ncclIbResiliencyInfo resiliencyInfo;
  struct ncclIbDevInfo devs[NCCL_IB_MAX_DEVS_PER_NIC];
  char devName[MAX_MERGED_DEV_NAME];
  // An address for a registered memory to be accessed by the peer. The address
  // can be accessed using RDMA using the key specified in ncclIbDevInfo::rkey.
  // The sender side gets in this member, from the receiver, the address of the
  // memory to which the sender writes the sizes of the data transfers that
  // the sender sends.
  // The receiver side gets in this member, from the sender, the address of the
  // memory to which the receiver writes the CTS messages.
  uint64_t addr;
  int ndevs;
  int tc;
  int sl;
};

ncclResult_t ibQpToInit(struct ibv_qp* qp, uint8_t ibPort, unsigned int accessFlags);
ncclResult_t ncclIbCreateQp(struct ncclIbQpCreateAttr* createQpAttrs, void* qp_context, struct ncclIbQp* qp);
ncclResult_t ncclIbRtrQp(struct ibv_qp* qp, struct ncclIbGidInfo* sGidInfo, uint32_t dest_qp_num, struct ncclIbDevInfo* info, enum ibv_mtu localMtu, bool fifoTc, int tc, int sl);
// Fills the attributes and mask of the INIT->RTR transition used by ncclIbRtrQp().
void occlIbFillRtrAttr(struct ibv_qp_attr* qpAttr, int* attrMask, struct ncclIbGidInfo* sGidInfo, uint32_t destQpNum, struct ncclIbDevInfo* info, enum ibv_mtu localMtu, bool fifoTc, int tc, int sl);
ncclResult_t ncclIbRtsQp(struct ibv_qp* qp);

#endif // NET_IB_CONNECT_H_
