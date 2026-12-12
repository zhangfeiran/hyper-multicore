// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "kernel_operator.h"
#include "./a3_roles.h"
#include "./launch.h"

namespace {
using namespace AscendC;
using namespace A3Plan;
constexpr int kLine = 16;  // one 64-byte signal in int32 words
constexpr int kChunk = 8192;

__aicore__ inline void WaitFor(__gm__ int *line, int epoch) {
  GlobalTensor<int> flag;
  flag.SetGlobalBuffer(line);
  auto value = (__gm__ volatile int *)line;
  do {
    DataCacheCleanAndInvalid<int, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flag);
  } while (*value < epoch);
}

__aicore__ inline void Signal(LocalTensor<int> local, __gm__ int *dest, int epoch) {
  for (int i = 0; i < kLine; ++i) local.SetValue(i, i == 0 ? epoch : 0);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  GlobalTensor<int> out;
  out.SetGlobalBuffer(dest);
  DataCopy(out, local, kLine);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__global__ __aicore__ void CreditReplicaBank(__gm__ int *role, __gm__ uint64_t *bases, int rank, int epoch) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int slot = GetBlockIdx(), home = role[2];
  if (slot >= role[1]) return;
  const int owner = role[kRoleHeader + 4 * role[0] + home + slot];
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, kLine * sizeof(int));
  auto credit = (__gm__ int *)bases[3 * owner];
  Signal(storage.Get<int>(), credit + (rank * home + slot) * kLine, epoch);
}

__aicore__ inline void CopyStripe(LocalTensor<int> local, __gm__ int *src, __gm__ int *dest,
                                   int size, int lane, int lanes) {
  GlobalTensor<int> from, to;
  from.SetGlobalBuffer(src);
  to.SetGlobalBuffer(dest);
  const int begin = (size / 8 * lane / lanes) * 8;
  const int end = (size / 8 * (lane + 1) / lanes) * 8;
  for (int i = begin, index = 0; i < end; i += kChunk, ++index) {
    const int n = end - i < kChunk ? end - i : kChunk;
    const int buf = index & 1;
    if (index >= 2) WaitFlag<HardEvent::MTE3_MTE2>(buf);
    DataCopy(local[buf * kChunk], from[i], n);
    SetFlag<HardEvent::MTE2_MTE3>(buf);
    WaitFlag<HardEvent::MTE2_MTE3>(buf);
    DataCopy(to[i], local[buf * kChunk], n);
    if (i + 2 * kChunk < end) SetFlag<HardEvent::MTE3_MTE2>(buf);
  }
  PipeBarrier<PIPE_ALL>();
}

// Credits are posted for every guest before any wait. Each rank is either
// a sender, a receiver or idle, since the search never crosses its target.
// Use the entire lane budget even when the owner has only one live edge.
__global__ __aicore__ void PublishReplicaStripes(__gm__ int *role, __gm__ uint64_t *bases,
                                                 __gm__ int *first, __gm__ int *second,
                                                 int rank, int epoch, int area) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int b = GetBlockIdx(), blocks = GetBlockNum(), n = role[0], home = role[2];
  auto flags = (__gm__ int *)bases[3 * rank];
  if (n == 0) {
    if (b < role[1]) WaitFor(flags + (3 * kRanks * home + b) * kLine, epoch);
    return;
  }
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, 2 * kChunk * sizeof(int));
  // Physical slot keys are independent of the number of active transfers.
  for (int i = b % n; i < n; i += blocks) {
    auto edge = role + kRoleHeader + 4 * i;
    const int peer = edge[0], slot = edge[1], owner = edge[2];
    const int lanes = (blocks - 1 - (i % blocks)) / n + 1;
    WaitFor(flags + (peer * home + slot) * kLine, epoch);
    for (int m = 0; m < 2; ++m) {
      const int words = m ? area / 2 : area;
      auto src = (m ? second : first) + owner * words;
      auto dest = (__gm__ int *)bases[3 * peer + 1 + m] + slot * words;
      CopyStripe(storage.Get<int>(), src, dest, words, b / n, lanes);
    }
  }
}

__global__ __aicore__ void CommitReplicaWeights(__gm__ int *role, __gm__ uint64_t *bases, int epoch) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int b = GetBlockIdx(), home = role[2];
  if (b >= role[0]) return;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, kLine * sizeof(int));
  for (int i = b; i < role[0]; i += GetBlockNum()) {
    auto edge = role + kRoleHeader + 4 * i;
    auto ready = (__gm__ int *)bases[3 * edge[0]] + (3 * kRanks * home + edge[1]) * kLine;
    // W13 readiness closes the lease handoff after both projection copies.
    Signal(storage.Get<int>(), ready + home * kLine, epoch);
    Signal(storage.Get<int>(), ready, epoch);
  }
}
}  // namespace

extern "C" int launch_a3_publish(void *stream, void *role, void *peers, void *first, void *second,
                                  int rank, int epoch, int area, int lanes) {
  auto layout = static_cast<int *>(role);
  auto bases = static_cast<uint64_t *>(peers);
  CreditReplicaBank<<<A3Plan::kHome, nullptr, stream>>>(layout, bases, rank, epoch);
  auto status = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  if (status != ACL_SUCCESS) return status;
  PublishReplicaStripes<<<lanes, nullptr, stream>>>(layout, bases, (int *)first, (int *)second, rank, epoch, area);
  status = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  if (status != ACL_SUCCESS) return status;
  CommitReplicaWeights<<<16, nullptr, stream>>>(layout, bases, epoch);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
