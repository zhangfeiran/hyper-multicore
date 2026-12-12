// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "acl/acl.h"
#include "kernel_operator.h"
#define HMC_PLAN_FN __aicore__ inline
#define HMC_PLAN_UB __ubuf__
#include "./a3_plan.h"
#include "./launch.h"

inline __gm__ struct OpSystemRunCfg g_opSystemRunCfg{0};

namespace {
using namespace AscendC;
using namespace A3Plan;
constexpr int kWireWords = kRanks * (kExperts + 3);
constexpr int kPlanWords = kCandidates * kCandidateWords;
static_assert((kWireWords | kCandidateWords | kRowWords) % 8 == 0, "all int32 transfers must be aligned");

template <HardEvent Event>
__aicore__ inline void Sync() {
  SetFlag<Event>(EVENT_ID0);
  WaitFlag<Event>(EVENT_ID0);
}

// The serial control uses the same targets and arithmetic as the parallel launch.
__global__ __aicore__ void SelectReplicaPrefixes(GM_ADDR raw, GM_ADDR plans, int experts, int cores, int setup,
                                                bool training, int budget, int limit, int modes) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, (kWireWords + kPlanWords + kScratchWords) * sizeof(int));
  auto local = storage.Get<int>();
  GlobalTensor<int> wire, output;
  const int begin = GetBlockIdx() * modes;
  wire.SetGlobalBuffer((__gm__ int *)raw);
  output.SetGlobalBuffer((__gm__ int *)plans + begin * kCandidateWords);
  DataCopy(local, wire, kRanks * (experts + 3));
  Sync<HardEvent::MTE2_S>();
  auto ptr = (__ubuf__ int *)local.GetPhyAddr();
  auto candidates = ptr + kWireWords;
  for (int i = 0; i < modes; ++i) {
    Search(ptr, candidates + i * kCandidateWords, candidates + kPlanWords, experts,
           begin + i, budget, cores, setup, training, limit);
  }
  Sync<HardEvent::S_MTE3>();
  DataCopy(output, local[kWireWords], modes * kCandidateWords);
}

__global__ __aicore__ void LowerReplicaQuotas(GM_ADDR raw, GM_ADDR plans, GM_ADDR rows, int experts) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr int base = kWireWords + kPlanWords;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, (base + kRowWords + kLowerScratchWords) * sizeof(int));
  auto local = storage.Get<int>();
  GlobalTensor<int> wire, input, output;
  wire.SetGlobalBuffer((__gm__ int *)raw);
  input.SetGlobalBuffer((__gm__ int *)plans);
  output.SetGlobalBuffer((__gm__ int *)rows + GetBlockIdx() * kRowWords);
  DataCopy(local, wire, kRanks * (experts + 3));
  DataCopy(local[kWireWords], input, kPlanWords);
  Sync<HardEvent::MTE2_S>();
  auto ptr = (__ubuf__ int *)local.GetPhyAddr();
  Lower(ptr, ptr + kWireWords, ptr + base, ptr + base + kRowWords, experts, GetBlockIdx());
  Sync<HardEvent::S_MTE3>();
  DataCopy(output, local[base], kRowWords);
}
}  // namespace

extern "C" int launch_a3_replica_plan(void *stream, void *wire, void *plans, void *rows, int experts,
                                       int cores, int setup, bool training, int budget, int limit, bool serial) {
  if ((experts != 96 && experts != A3Plan::kExperts) || (cores != 20 && cores != 24) ||
      setup < 0 || budget < 0 || budget > experts / A3Plan::kRanks || limit < -1) return ACL_ERROR_INVALID_PARAM;
  const int modes = serial ? A3Plan::kCandidates : 1;
  auto source = static_cast<uint8_t *>(wire);
  auto candidates = static_cast<uint8_t *>(plans);
  SelectReplicaPrefixes<<<A3Plan::kCandidates / modes, nullptr, stream>>>(
      source, candidates, experts, cores, setup, training, budget, limit, modes);
  auto status = aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  if (status != ACL_SUCCESS) return status;
  LowerReplicaQuotas<<<A3Plan::kRanks, nullptr, stream>>>(source, candidates, static_cast<uint8_t *>(rows), experts);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
