// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_MOE_REPLICA_WEIGHT_READY_H
#define HMC_MOE_REPLICA_WEIGHT_READY_H

#include "kernel_operator.h"
#include "common/mega_moe/replica_trace.h"
#include "replica_epoch.h"
#include "runtime/runtime_config.hpp"

namespace MulticoreMoE {

using MulticoreRuntime::kReplicaFlagLineBytes;
using MulticoreRuntime::WaitReplicaEpoch;

// Appended after the intact runtime and its explicit worker queues.
struct ReplicaLaunch {
  uint64_t magic, home, epoch;
  uint64_t ready[2], local[2], guest[2];
  uint64_t gradient;
};
constexpr uint64_t kReplicaLaunch = 0x4d4f4f4e45505752ULL;
constexpr uint32_t kReplicaLaunchVersion = 1;
static_assert(sizeof(ReplicaLaunch) == 80);

__aicore__ inline const __gm__ ReplicaLaunch *GetReplicaLaunch(GM_ADDR runtime, GM_ADDR tiling) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  using MulticoreRuntime::ATOMIC_ADD_VALUE_LEN;
  using MulticoreRuntime::RuntimeHeader;
  using MulticoreRuntime::WorkerQueue;
  using MulticoreRuntime::getAtomicAddValuesOffset;
  using MulticoreRuntime::getExtraValueFromTiling;
  using MulticoreRuntime::usesExplicitWorkerQueues;
  const auto header = reinterpret_cast<const __gm__ RuntimeHeader *>(runtime);
  uint64_t offset = getAtomicAddValuesOffset(runtime) + ATOMIC_ADD_VALUE_LEN * sizeof(int32_t);
  if (usesExplicitWorkerQueues(runtime)) {
    offset += (header->num_workers / 2 + header->num_workers) * sizeof(WorkerQueue);
  }
  offset = (offset + 7) & ~7ULL;
  constexpr uint32_t kRuntimeBytesTilingIndex = 6;
  const uint64_t bytes = getExtraValueFromTiling(tiling, kRuntimeBytesTilingIndex);
  if (header->extension_offset == 0 && header->extension_version == 0 && bytes <= offset) return nullptr;
  if (header->extension_version != kReplicaLaunchVersion || header->extension_offset != offset ||
      bytes < offset + sizeof(ReplicaLaunch)) AscendC::Trap();
  const auto record = reinterpret_cast<const __gm__ ReplicaLaunch *>(runtime + offset);
  if (record->magic != kReplicaLaunch) AscendC::Trap();
  return record;
#else
  return nullptr;
#endif
}

__aicore__ inline GM_ADDR ReplicaWeight(GM_ADDR ordinary, uint64_t matrix_bytes, uint32_t expert,
                                       uint32_t projection, const __gm__ ReplicaLaunch *launch,
                                       bool single_group, MulticoreRuntime::CycleTraceRecorder *trace,
                                       uint32_t profile_owner) {
  if (launch == nullptr) return ordinary;
  if (!single_group || launch->epoch == 0 || launch->epoch > 0x7fffffff ||
      launch->local[projection] == 0 || launch->guest[projection] == 0 ||
      launch->ready[projection] == 0) AscendC::Trap();
  if (expert < launch->home) {
    return reinterpret_cast<GM_ADDR>(launch->local[projection] + expert * matrix_bytes);
  }
  const uint32_t slot = expert - launch->home;
  const auto start = ReplicaTraceCycle(trace);
  WaitReplicaEpoch(launch->ready[projection] + slot * kReplicaFlagLineBytes, launch->epoch);
  RecordReplicaStage(trace, ReplicaTraceStage::WEIGHT_WAIT, projection, start, ReplicaTraceCycle(trace),
                     slot, profile_owner);
  return reinterpret_cast<GM_ADDR>(launch->guest[projection] + slot * matrix_bytes);
}

}  // namespace MulticoreMoE

#endif  // HMC_MOE_REPLICA_WEIGHT_READY_H
