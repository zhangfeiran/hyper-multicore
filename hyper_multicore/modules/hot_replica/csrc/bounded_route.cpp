// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "../../../ops/runtime/runtime_config.hpp"
#define FN __aicore__ inline
#define UB __ubuf__
#include "bounded_route_plan.h"
using namespace AscendC;
using namespace bounded_route;
namespace {
__global__ __aicore__ void Select(GM_ADDR raw, GM_ADDR output, int cores, int threshold, int source_bound,
                                  bool training, int execution_stride) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, (wire_len + candidate_len + 320) * 4);
  auto local = storage.Get<int>();
  GlobalTensor<int> wire, out;
  wire.SetGlobalBuffer((__gm__ int *)raw);
  out.SetGlobalBuffer((__gm__ int *)output + GetBlockIdx() * candidate_len);
  DataCopy(local, wire, wire_len);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto ptr = (__ubuf__ int *)local.GetPhyAddr();
  // A compact consumer can only admit the wire whose search enforces the same guest limit.
  if (execution_stride < stride && !(ptr[2] & native_partials_mask)) ptr[0] = 1;
  search(ptr, ptr + wire_len, ptr + wire_len + candidate_len, GetBlockIdx(), cores, threshold, source_bound, training);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  DataCopy(out, local[wire_len], candidate_len);
}
__global__ __aicore__ void Lower(GM_ADDR raw, GM_ADDR plans, GM_ADDR output, int receive_bound) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr int base = wire_len + 4 * candidate_len;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, (base + row_len + 2048) * 4);
  auto local = storage.Get<int>();
  GlobalTensor<int> wire, all, out;
  wire.SetGlobalBuffer((__gm__ int *)raw);
  all.SetGlobalBuffer((__gm__ int *)plans);
  out.SetGlobalBuffer((__gm__ int *)output + GetBlockIdx() * row_len);
  DataCopy(local, wire, wire_len);
  DataCopy(local[wire_len], all, 4 * candidate_len);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto ptr = (__ubuf__ int *)local.GetPhyAddr();
  lower(ptr, ptr + wire_len, ptr + base, ptr + base + row_len, GetBlockIdx(), receive_bound);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  DataCopy(out, local[base], row_len);
}
}  // namespace

namespace {
constexpr int kTile = 2048;
constexpr int kPlanWords = ranks * row_len;

__global__ __aicore__ void Render(GM_ADDR raw, GM_ADDR plan, GM_ADDR packed, GM_ADDR sorted, int rank, int tokens,
                                  int execution_stride) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr int work = kPlanWords + wire_len;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, (work + kTile + experts) * sizeof(int));
  auto local = storage.Get<int>();
  GlobalTensor<int> input, rows, table, ids;
  input.SetGlobalBuffer((__gm__ int *)raw);
  rows.SetGlobalBuffer((__gm__ int *)plan);
  table.SetGlobalBuffer((__gm__ int *)packed);
  ids.SetGlobalBuffer((__gm__ int *)sorted);
  DataCopy(local, rows, kPlanWords);
  DataCopy(local[kPlanWords], input, wire_len);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto layout = (__ubuf__ int *)local.GetPhyAddr();
  auto source = layout + kPlanWords + rank * 131;
  int block = GetBlockIdx();
  auto tile = layout + work;
  if (block < ranks) {
    for (int dst = 0; dst < ranks; ++dst) {
      for (int slot = 0; slot < execution_stride; ++slot) {
        tile[dst * execution_stride + slot] = layout[dst * row_len + 24 + block * stride + slot];
      }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(table[block * ranks * execution_stride], local[work], ranks * execution_stride);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
  if (!layout[0] || source[1] != tokens) {
    // Leave well-defined empty dispatch descriptors even when the runtime drains queued work after an error.
    for (int i = 0; i < kTile; ++i) tile[i] = 0;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    for (int start = block * kTile; start < tokens * home; start += GetBlockNum() * kTile) {
      DataCopy(ids[start], local[work], smaller(kTile, tokens * home - start));
    }
    return;
  }
  // Match the host lowering's occurrence order within each logical expert.
  auto next = tile + kTile;
  for (int start = block * kTile; start < tokens * home; start += GetBlockNum() * kTile) {
    int end = smaller(start + kTile, tokens * home), offset = 0;
    for (int expert = 0; expert < experts; ++expert) {
      next[expert] = offset;
      offset += source[3 + expert];
    }
    for (int dst = 0; dst < ranks; ++dst) {
      auto row = layout + dst * row_len;
      for (int slot = 0; slot < execution_stride; ++slot) {
        int count = row[24 + rank * stride + slot];
        if (!count) continue;
        int expert = row[8 + slot];
        int first = next[expert];
        next[expert] += count;
        for (int i = larger(start, first); i < smaller(end, next[expert]); ++i) {
          tile[i - start] = dst * execution_stride + slot;
        }
      }
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(ids[start], local[work], end - start);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
}

__global__ __aicore__ void RequireAdmitted(GM_ADDR wire, GM_ADDR plan, int rank, int tokens) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if (!reinterpret_cast<__gm__ int *>(plan)[0] || reinterpret_cast<__gm__ int *>(wire)[131 * rank + 1] != tokens)
    Trap();
}

constexpr int lineWords = 16;
__aicore__ inline void RefreshLine(__gm__ int *line) {
  GlobalTensor<int> data;
  data.SetGlobalBuffer(line);
  DataCacheCleanAndInvalid<int, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(data);
}

__aicore__ inline int ReadEpoch(__gm__ int *line) {
  RefreshLine(line);
  return *reinterpret_cast<__gm__ volatile int *>(line);
}

// The pool completion event orders this block after the preceding local backward.
// A submitted guest always waited for W2. Preparation cancelled before submission
// never published partials and therefore has no W13 reader to wait for.
__aicore__ inline void RetireW13(__gm__ int *lease, __gm__ int *acks, int slot) {
  const int epoch = lease[0];
  if (!epoch) return;
  auto w13 = acks + (lease[1] * home + slot) * lineWords;
  if (ReadEpoch(w13) < epoch && ReadEpoch(w13 + ranks * home * lineWords) >= epoch) {
    while (ReadEpoch(w13) < epoch) {}
  }
}

__global__ __aicore__ void DrainW13(__gm__ int *leases, __gm__ int *acks) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int slot = GetBlockIdx();
  auto lease = leases + slot * lineWords;
  RefreshLine(lease);
  RetireW13(lease, acks, slot);
  lease[0] = 0;
  RefreshLine(lease);
}

// TN overwrites every populated owner matrix. A remotely served owner with no
// local rows is the only merge input that must start from zero.
template <bool deferW13>
__global__ __aicore__ void ClearEmptyOwners(__gm__ int *plan, __gm__ float *first, __gm__ float *second, int rank,
                                           __gm__ int *leases, __gm__ int *acks, int epoch) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int owner = GetBlockIdx() % home;
  const int matrix = GetBlockIdx() / home;
  if (!plan[0] || !plan[1]) return;
  auto local = plan + rank * row_len;
  auto lease = leases;
  if (deferW13 && matrix == 0) {
    lease += owner * lineWords;
    RefreshLine(lease);
    const int expert = local[16 + owner];
    if (expert >= 0) {
      // Bounded placement never lends and borrows on the same rank.
      RetireW13(lease, acks, owner);
      lease[1] = expert / home;
      lease[0] = epoch;
      RefreshLine(lease);
      return;
    }
  }
  bool has_rows = false;
  for (int source = 0; source < ranks; ++source) {
    if (local[24 + source * stride + owner]) {
      if (!deferW13 || matrix || !lease[0]) return;
      has_rows = true;
      break;
    }
  }
  bool touched = false;
  for (int peer = 0; peer < ranks; ++peer)
    for (int guest = 0; guest < home; ++guest)
      touched |= plan[peer * row_len + 16 + guest] == rank * home + owner;
  if (!touched) return;
  if (deferW13 && matrix == 0 && lease[0]) {
    RetireW13(lease, acks, owner);
    lease[0] = 0;
    RefreshLine(lease);
  }
  if (has_rows) return;
  constexpr int chunk = 8192;
  const int area = (matrix ? 1 : 2) * 4096 * 1408;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, chunk * sizeof(float));
  auto zeros = storage.Get<float>();
  Duplicate(zeros, 0.0f, chunk);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  GlobalTensor<float> target;
  target.SetGlobalBuffer((matrix ? second : first) + owner * area);
  for (int offset = 0; offset < area; offset += chunk) DataCopy(target[offset], zeros, chunk);
}

__global__ __aicore__ void RequireReplay(__gm__ int *votes) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int expected = votes[0];
  if (!expected) Trap();
  for (int peer = 1; peer < ranks; ++peer)
    if (votes[peer] != expected) Trap();
}

constexpr int kHeader = 16, kRecord = kHeader + 4 * ranks * home + 2 * home;
constexpr int kGradientWords = (3 + 2 * kRecord + 3) / 4 * 4;

// The compact backward template gives the even AIVs to gradient consumers.
// Without owned edges all lanes can process the original vector task list.
__global__ __aicore__ void RestoreVectorWorkers(GM_ADDR image, GM_ADDR gradient, uint32_t base_bytes) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  using MulticoreRuntime::RuntimeHeader;
  using MulticoreRuntime::WorkerQueue;
  const auto metadata = reinterpret_cast<__gm__ uint64_t *>(gradient);
  if (metadata[3 + 11] != 0) return;  // owned edges in the bounded W2 record (shared with W13)
  const auto header = reinterpret_cast<__gm__ RuntimeHeader *>(image);
  const uint32_t workers = header->num_workers;
  const uint32_t cubes = workers / 2;
  const uint32_t offset = header->worker_queue_offset;
  if (header->queue_layout != 2 || (cubes != 20 && cubes != 24) || workers != 2 * cubes ||
      offset < sizeof(RuntimeHeader) || offset % alignof(WorkerQueue) ||
      uint64_t(offset) + (cubes + workers) * sizeof(WorkerQueue) != base_bytes) return;
  constexpr uint32_t max_workers = 48;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, max_workers * sizeof(WorkerQueue));
  auto local = buffer.Get<uint32_t>();
  GlobalTensor<uint32_t> vectors;
  vectors.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(image + offset + cubes * sizeof(WorkerQueue)));
  DataCopyExtParams copy{1, workers * static_cast<uint32_t>(sizeof(WorkerQueue)), 0, 0, 0};
  DataCopyPad(local, vectors, copy, DataCopyPadExtParams<uint32_t>{});
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto queues = reinterpret_cast<__ubuf__ WorkerQueue *>(local.GetPhyAddr());
  const uint32_t end = queues[0].end;
  for (uint32_t i = 0; i < workers; ++i) {
    const uint32_t reserved = i % 2 ? (i / 2 < end ? i / 2 : end) : end;
    if (queues[i].end != end || queues[i].begin != reserved || queues[i].stride != cubes) return;
  }
  for (uint32_t i = 0; i < workers; ++i) {
    queues[i].begin = i < end ? i : end;
    queues[i].stride = workers;
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  DataCopyPad(vectors, local, copy);
}

// Pointer fields have a fixed shape. The device supplies the edge count, compact edges,
// owner scratch mapping and ACK destinations required by replica_gradient_bands.h.
__global__ __aicore__ void GradientTable(GM_ADDR plan, GM_ADDR headers, GM_ADDR output, int rank, bool deferW13) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, kGradientWords * sizeof(uint64_t));
  auto local = storage.Get<uint64_t>();
  auto words = (__ubuf__ uint64_t *)local.GetPhyAddr();
  auto rows = (__gm__ int *)plan;
  auto pointers = (__gm__ uint64_t *)headers;
  for (int i = 0; i < kGradientWords; ++i) words[i] = 0;
  words[0] = 2;  // FP32 partials
  words[1] = 3;
  words[2] = 3 + kRecord;
  for (int matrix = 0; matrix < 2; ++matrix) {
    auto record = words + words[1 + matrix];
    for (int i = 0; i < kHeader; ++i) record[i] = pointers[matrix * kHeader + i];
    auto edges = record + kHeader;
    int last[home];
    for (int i = 0; i < home; ++i) last[i] = -1;
    int n = 0;
    for (int peer = 0; peer < ranks; ++peer) {
      for (int slot = 0; slot < home; ++slot) {
        int expert = rows[peer * row_len + 16 + slot];
        if (expert < 0 || expert / home != rank) continue;
        int owner = expert % home;
        edges[n * 4] = peer;
        edges[n * 4 + 1] = slot;
        edges[n * 4 + 2] = owner;
        last[owner] = n++;
      }
    }
    record[11] = n;
    auto mapping = edges + 4 * n;
    for (int slot = 0; slot < home; ++slot) {
      if (last[slot] >= 0) {
        edges[4 * last[slot] + 3] = 1;
        mapping[slot] = slot + 1;
      }
      int expert = rows[rank * row_len + 16 + slot];
      // Only the guest-side terminal wait consumes this field. Owner-side
      // merge, ready flags and ACK publication still use the complete edges.
      mapping[home + slot] = expert < 0 || (deferW13 && matrix == 1) ? ~uint64_t(0) : uint64_t(expert / home);
    }
  }
  GlobalTensor<uint64_t> result;
  result.SetGlobalBuffer((__gm__ uint64_t *)output);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  DataCopy(result, local, kGradientWords);
}
}  // namespace

extern "C" void hmc_bounded_route_with_stride(void *stream, unsigned char *wire, unsigned char *candidates,
                                              unsigned char *rows, unsigned char *table, unsigned char *sorted,
                                              int rank, int tokens, int source_bound, int receive_bound, int cores,
                                              int setup, bool training, int execution_stride) {
  Select<<<4, nullptr, stream>>>(wire, candidates, cores, setup, source_bound, training, execution_stride);
  Lower<<<16, nullptr, stream>>>(wire, candidates, rows, receive_bound);
  Render<<<32, nullptr, stream>>>(wire, rows, table, sorted, rank, tokens, execution_stride);
  RequireAdmitted<<<1, nullptr, stream>>>(wire, rows, rank, tokens);
}
extern "C" void hmc_bounded_route(void *stream, unsigned char *wire, unsigned char *candidates, unsigned char *rows,
                                  unsigned char *table, unsigned char *sorted, int rank, int tokens, int source_bound,
                                  int receive_bound, int cores, int setup, bool training) {
  hmc_bounded_route_with_stride(stream, wire, candidates, rows, table, sorted, rank, tokens, source_bound,
                                receive_bound, cores, setup, training, stride);
}
extern "C" void hmc_bounded_gradients(void *stream, unsigned char *rows, unsigned char *headers, unsigned char *output,
                                      int rank) {
  GradientTable<<<1, nullptr, stream>>>(rows, headers, output, rank, false);
}

extern "C" void hmc_deferred_w13_gradients(void *stream, unsigned char *rows, unsigned char *headers,
                                           unsigned char *output, int rank) {
  GradientTable<<<1, nullptr, stream>>>(rows, headers, output, rank, true);
}

extern "C" void hmc_clear_empty_owners(void *stream, int *rows, float *first, float *second, int rank) {
  ClearEmptyOwners<false><<<2 * home, nullptr, stream>>>(rows, first, second, rank, nullptr, nullptr, 0);
}

extern "C" void hmc_prepare_w13(void *stream, int *rows, float *first, float *second, int *leases, int *acks,
                                int rank, int epoch) {
  ClearEmptyOwners<true><<<2 * home, nullptr, stream>>>(rows, first, second, rank, leases, acks, epoch);
}

extern "C" void hmc_drain_w13(void *stream, int *leases, int *acks) {
  DrainW13<<<home, nullptr, stream>>>(leases, acks);
}

extern "C" void hmc_require_replay(void *stream, int *votes) {
  RequireReplay<<<1, nullptr, stream>>>(votes);
}

extern "C" void hmc_restore_vector_workers(void *stream, unsigned char *runtime, unsigned char *gradient,
                                           uint32_t base_bytes) {
  RestoreVectorWorkers<<<1, nullptr, stream>>>(runtime, gradient, base_bytes);
}
