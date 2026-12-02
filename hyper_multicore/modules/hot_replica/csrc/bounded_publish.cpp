// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr int rowWords = 280, slots = 8, lineWords = 16;
constexpr int tile = 8192;  // int32 words, 32 KiB
__aicore__ inline void waitEpoch(__gm__ int *line, int epoch) {
  GlobalTensor<int> flag;
  flag.SetGlobalBuffer(line);
  auto value = (__gm__ volatile int *)line;
  do {
    DataCacheCleanAndInvalid<int, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flag);
  } while (*value < epoch);
}
__aicore__ inline void sendLine(LocalTensor<int> local, __gm__ int *dest, int epoch) {
  for (int i = 0; i < lineWords; i++) local.SetValue(i, i == 0 ? epoch : 0);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  GlobalTensor<int> out;
  out.SetGlobalBuffer(dest);
  DataCopy(out, local, lineWords);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}
// credit lines [guest][slot] on owner. Two sets of ready lines [projection][slot] on guest.
// Immutable pointer table fields are credit+ready base and projection-bank base on each peer.
__global__ __aicore__ void Credit(__gm__ int *plans, __gm__ uint64_t *peers, int rank, int epoch) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  int s = GetBlockIdx(), e = plans[rank * rowWords + 16 + s];
  if (!plans[rank * rowWords] || e < 0) return;
  TPipe pipe;
  TBuf<TPosition::VECCALC> tmp;
  pipe.InitBuffer(tmp, lineWords * 4);
  auto base = (__gm__ int *)peers[3 * (e / 8)];
  sendLine(tmp.Get<int>(), base + (rank * slots + s) * lineWords, epoch);
}
__global__ __aicore__ void Consume(__gm__ int *plans, __gm__ uint64_t *peers, int rank, int epoch) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  int b = GetBlockIdx(), slot = b % 8;
  if (!plans[rank * rowWords] || plans[rank * rowWords + 16 + slot] < 0) return;
  auto flags = (__gm__ int *)peers[rank * 3] + (384 + b) * lineWords;
  waitEpoch(flags, epoch);
}
// A team copies disjoint contiguous regions of one projection. Each lane overlaps
// reading the next tile with writing its previous tile to the mapped guest.
__global__ __aicore__ void Stripes(__gm__ int *plans, __gm__ uint64_t *peers, __gm__ int *src, int rank, int epoch,
                                   int w13, int w2, int m, int lanes) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  int peer = GetBlockIdx() / lanes, lane = GetBlockIdx() % lanes;
  if (!plans[peer * rowWords]) return;
  int size = m == 0 ? w13 : w2;
  // Split in 32-byte units so neither a tail nor an adjacent lane overlaps.
  int start = (size / 8 * lane / lanes) * 8, stop = (size / 8 * (lane + 1) / lanes) * 8;
  TPipe pipe;
  TBuf<TPosition::VECCALC> tmp;
  pipe.InitBuffer(tmp, 2 * tile * 4);
  auto ub = tmp.Get<int>();
  for (int s = 0; s < 8; s++) {
    int e = plans[peer * rowWords + 16 + s];
    if (e < 0 || e / 8 != rank) continue;
    waitEpoch((__gm__ int *)peers[rank * 3] + (peer * 8 + s) * lineWords, epoch);
    GlobalTensor<int> from, to;
    from.SetGlobalBuffer(src + (e % 8) * size);
    to.SetGlobalBuffer((__gm__ int *)peers[peer * 3 + 1 + m] + s * size);
    int index = 0;
    for (int i = start; i < stop; i += tile, index++) {
      int n = stop - i < tile ? stop - i : tile;
      int buf = index % 2;
      if (index >= 2) WaitFlag<HardEvent::MTE3_MTE2>(buf);
      DataCopy(ub[buf * tile], from[i], n);
      SetFlag<HardEvent::MTE2_MTE3>(buf);
      WaitFlag<HardEvent::MTE2_MTE3>(buf);
      DataCopy(to[i], ub[buf * tile], n);
      if (i + 2 * tile < stop) SetFlag<HardEvent::MTE3_MTE2>(buf);
    }
    PipeBarrier<PIPE_ALL>();
  }
}
__global__ __aicore__ void MarkReady(__gm__ int *plans, __gm__ uint64_t *peers, int rank, int epoch, int m) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  int peer = GetBlockIdx(), base = peer * rowWords;
  if (!plans[base]) return;
  TPipe pipe;
  TBuf<TPosition::VECCALC> tmp;
  pipe.InitBuffer(tmp, lineWords * 4);
  auto flags = (__gm__ int *)peers[3 * peer] + (384 + 8 * m) * lineWords;
  for (int s = 0; s < 8; s++) {
    int e = plans[base + 16 + s];
    if (e >= 0 && e / 8 == rank) sendLine(tmp.Get<int>(), flags + s * lineWords, epoch);
  }
}

}  // namespace
extern "C" void hmc_bounded_publish(void *stream, int *plans, uint64_t *peers, int *first, int *second, int rank,
                                    int epoch, int w13, int w2, int lanes) {
  Credit<<<8, nullptr, stream>>>(plans, peers, rank, epoch);
  for (int m = 0; m < 2; m++) {
    Stripes<<<16 * lanes, nullptr, stream>>>(plans, peers, m == 0 ? first : second, rank, epoch, w13, w2, m, lanes);
    MarkReady<<<16, nullptr, stream>>>(plans, peers, rank, epoch, m);
  }
  Consume<<<16, nullptr, stream>>>(plans, peers, rank, epoch);
}
