// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "kernel_operator.h"
#define HMC_PLAN_FN __aicore__ inline
#define HMC_PLAN_UB __ubuf__
#define HMC_ROLE_FN __aicore__ inline
#define HMC_ROLE_UB __ubuf__
#include "./a3_roles.h"
#include "./launch.h"

namespace {
using namespace AscendC;
using namespace A3Plan;
constexpr int kTile = 2048;
constexpr int kPlan = kRanks * kRowWords;
constexpr int kWork = kPlan + kRanks * (kExperts + 3);
static_assert(kRoleWords < kTile && kRoleWords % 8 == 0 && kGradientWords % 4 == 0, "aligned transfers");

template <HardEvent Event>
__aicore__ inline void Sync() {
  SetFlag<Event>(EVENT_ID0);
  WaitFlag<Event>(EVENT_ID0);
}

__global__ __aicore__ void RenderReplicaRoute(GM_ADDR raw, GM_ADDR plan, GM_ADDR packed, GM_ADDR sorted,
                                              GM_ADDR role, int rank, int experts, int tokens, int source_limit,
                                              int receive_limit, int slots, bool bf16) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, (kWork + kTile) * sizeof(int));
  auto local = storage.Get<int>();
  GlobalTensor<int> wire, rows, table, ids, result;
  wire.SetGlobalBuffer((__gm__ int *)raw);
  rows.SetGlobalBuffer((__gm__ int *)plan);
  table.SetGlobalBuffer((__gm__ int *)packed);
  ids.SetGlobalBuffer((__gm__ int *)sorted);
  result.SetGlobalBuffer((__gm__ int *)role);
  const int pitch = experts + 3, home = experts / kRanks, width = home + slots;
  DataCopy(local, rows, kPlan);
  DataCopy(local[kPlan], wire, kRanks * pitch);
  Sync<HardEvent::MTE2_S>();
  auto layout = (__ubuf__ int *)local.GetPhyAddr();
  auto headers = layout + kPlan;
  auto tile = layout + kWork;
  const int b = GetBlockIdx();
  bool admitted = layout[0] == kOk && layout[1] <= slots && layout[3] <= receive_limit &&
                  headers[rank * pitch + 1] == tokens;
  for (int r = 0; r < kRanks; ++r) admitted &= headers[r * pitch + 1] <= source_limit;
  // Every rank inspected the same gathered wire before any peer operation.
  if (!admitted) {
    Trap();
    return;
  }
  if (b < kRanks) {
    for (int dst = 0; dst < kRanks; ++dst) {
      const auto quota = layout + dst * kRowWords + kQuota + b * kStride;
      for (int s = 0; s < width; ++s) tile[dst * width + s] = quota[s];
    }
    Sync<HardEvent::S_MTE3>();
    DataCopy(table[b * kRanks * width], local[kWork], kRanks * width);
    Sync<HardEvent::MTE3_S>();
  } else if (b == kRanks) {
    Roles(layout, tile, rank, home, slots, bf16);
    // Monotone moves cannot turn an owner into a guest. This invariant
    // protects both the publication rendezvous and the shared dW bank.
    if (tile[0] && tile[1]) {
      Trap();
      return;
    }
    Publication(layout, tile, rank);
    Sync<HardEvent::S_MTE3>();
    DataCopy(result, local[kWork], kRoleWords);
    Sync<HardEvent::MTE3_S>();
  }
  for (int start = b * kTile; start < tokens * 8; start += GetBlockNum() * kTile) {
    const int end = Min(start + kTile, tokens * 8);
    SortedTile(layout, headers + rank * pitch + 3, tile, rank, experts, width, start, end);
    Sync<HardEvent::S_MTE3>();
    DataCopy(ids[start], local[kWork], end - start);
    Sync<HardEvent::MTE3_S>();
  }
}

__aicore__ inline void ClearPartial(__gm__ uint64_t *header, int slot, LocalTensor<uint64_t> local) {
  const int words = header[3] * header[4];
  GlobalTensor<float> target;
  target.SetGlobalBuffer((__gm__ float *)header[12] + slot * words);
  auto zero = local.ReinterpretCast<float>();
  Duplicate(zero, 0.0f, kTile);
  Sync<HardEvent::V_MTE3>();
  for (int i = 0; i < words; i += kTile) DataCopy(target[i], zero, Min(kTile, words - i));
}

// Fill the dynamic suffix once for W2 and W13. Independent blocks clear
// the few FP32 reduction inputs without a local matrix product.
__global__ __aicore__ void ReplicaBands(__gm__ int *role, __gm__ uint64_t *headers, GM_ADDR table, bool bf16) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int b = GetBlockIdx();
  if (b && !(role[4] & (1 << ((b - 1) % kHome)))) return;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, kGradientWords * sizeof(uint64_t));
  auto local = storage.Get<uint64_t>();
  if (b) {
    ClearPartial(headers + ((b - 1) / kHome) * kBandHeader, (b - 1) % kHome, local);
    return;
  }
  auto out = (__ubuf__ uint64_t *)local.GetPhyAddr();
  for (int i = 0; i < kGradientWords; ++i) out[i] = 0;
  out[0] = bf16 ? 3 : 2;
  out[1] = 3;
  out[2] = 3 + kBandRecord;
  const int n = role[0], length = 4 * n + role[2] + role[3];
  for (int m = 0; m < 2; ++m) {
    auto record = out + out[m + 1];
    for (int i = 0; i < kBandHeader; ++i) record[i] = headers[m * kBandHeader + i];
    record[11] = n;
    for (int i = 0; i < length; ++i) record[kBandHeader + i] = static_cast<uint64_t>(role[kRoleHeader + i]);
  }
  GlobalTensor<uint64_t> dest;
  dest.SetGlobalBuffer((__gm__ uint64_t *)table);
  Sync<HardEvent::S_MTE3>();
  DataCopy(dest, local, kGradientWords);
}

__global__ __aicore__ void RequireReplicaReplay(__gm__ int *votes, int required) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  const int first = votes[0];
  bool valid = (first & required) == required;
  for (int r = 1; r < kRanks; ++r) valid &= votes[r] == first;
  if (!valid) Trap();
}
}  // namespace

extern "C" int launch_a3_route_layout(void *stream, void *wire, void *rows, void *table, void *sorted, void *role,
                                       int rank, int experts, int tokens, int source_limit, int receive_limit,
                                       int slots, bool bf16) {
  RenderReplicaRoute<<<32, nullptr, stream>>>(
      (uint8_t *)wire, (uint8_t *)rows, (uint8_t *)table, (uint8_t *)sorted, (uint8_t *)role,
      rank, experts, tokens, source_limit, receive_limit, slots, bf16);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_a3_projection_bands(void *stream, void *role, void *headers, void *table, bool bf16) {
  const int blocks = bf16 ? 1 : 1 + 2 * A3Plan::kHome;
  ReplicaBands<<<blocks, nullptr, stream>>>((int *)role, (uint64_t *)headers, (uint8_t *)table, bf16);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int launch_a3_require_replay(void *stream, void *votes, int required) {
  RequireReplicaReplay<<<1, nullptr, stream>>>((int *)votes, required);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
