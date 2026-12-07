// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_MOE_REPLICA_WEIGHT_READY_H
#define HMC_MOE_REPLICA_WEIGHT_READY_H

#include "kernel_operator.h"
#include "common/mega_moe/replica_trace.h"
#include "runtime/runtime_config.hpp"

namespace MulticoreMoE {

// Appended after the intact runtime and its explicit worker queues.
struct ReplicaLaunch {
  uint64_t magic, home, epoch;
  uint64_t ready[2], local[2], guest[2];
  uint64_t gradient;
};
constexpr uint64_t kReplicaLaunch = 0x4d4f4f4e45505752ULL;
static_assert(sizeof(ReplicaLaunch) == 80);

// The trainable bank retains its existing home indices. The frozen bank follows
// those homes in the route, then any of the trainable bank's guest slots.
struct FrozenExpertBank {
  uint64_t magic, home, weight[2];
};
constexpr uint64_t kFrozenExpertBank = 0x48594d4f4542414eULL;
static_assert(sizeof(FrozenExpertBank) == 32);

template <bool Producer = false>
__aicore__ inline void WaitReplicaEpoch(uint64_t address, uint64_t epoch) {
  const auto word = reinterpret_cast<const __gm__ volatile int32_t *>(address);
  AscendC::GlobalTensor<int32_t> flag;
  flag.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(address), 1);
  uint64_t refreshed = 0;
  do {
    // A producer can remain busy for many tiles. Keep waiting lanes from
    // continuously invalidating its cache line during that interval.
    const uint64_t now = Producer ? AscendC::GetSystemCycle() : 0;
    if (!Producer || now - refreshed >= 50) {
      AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(flag);
      refreshed = now;
    }
  } while (*word < static_cast<int32_t>(epoch));
}

__aicore__ inline uint64_t GetWeightExtensionOffset(GM_ADDR runtime) {
  using MulticoreRuntime::ATOMIC_ADD_VALUE_LEN;
  using MulticoreRuntime::RuntimeHeader;
  using MulticoreRuntime::WorkerQueue;
  using MulticoreRuntime::getAtomicAddValuesOffset;
  using MulticoreRuntime::usesExplicitWorkerQueues;
  const auto header = reinterpret_cast<const __gm__ RuntimeHeader *>(runtime);
  uint64_t offset = getAtomicAddValuesOffset(runtime) + ATOMIC_ADD_VALUE_LEN * sizeof(int32_t);
  if (usesExplicitWorkerQueues(runtime)) {
    offset += (header->num_workers / 2 + header->num_workers) * sizeof(WorkerQueue);
  }
  return (offset + 7) & ~7ULL;
}

__aicore__ inline const __gm__ ReplicaLaunch *GetReplicaLaunch(GM_ADDR runtime, GM_ADDR tiling) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  const auto offset = GetWeightExtensionOffset(runtime);
  const auto length = MulticoreRuntime::getExtraValueFromTiling(tiling, 6);
  constexpr uint64_t replica_bytes = sizeof(ReplicaLaunch);
  if (length == offset + replica_bytes || length == offset + replica_bytes + sizeof(FrozenExpertBank)) {
    const auto record = reinterpret_cast<const __gm__ ReplicaLaunch *>(runtime + offset);
    if (record->magic == kReplicaLaunch) return record;
  }
#endif
  return nullptr;
}

__aicore__ inline const __gm__ FrozenExpertBank *GetFrozenExpertBank(
    GM_ADDR runtime, GM_ADDR tiling, const __gm__ ReplicaLaunch *replica) {
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 2201
  const auto offset = GetWeightExtensionOffset(runtime) + (replica == nullptr ? 0 : sizeof(ReplicaLaunch));
  if (MulticoreRuntime::getExtraValueFromTiling(tiling, 6) == offset + sizeof(FrozenExpertBank)) {
    const auto bank = reinterpret_cast<const __gm__ FrozenExpertBank *>(runtime + offset);
    if (bank->magic == kFrozenExpertBank && bank->home != 0) return bank;
  }
#endif
  return nullptr;
}

__aicore__ inline uint32_t TrainableBankExpert(uint32_t expert, const __gm__ FrozenExpertBank *bank) {
  return bank != nullptr && expert >= 2 * bank->home ? expert - bank->home : expert;
}

__aicore__ inline GM_ADDR ReplicaWeight(GM_ADDR ordinary, uint64_t matrix_bytes, uint32_t expert,
                                       uint32_t projection, const __gm__ ReplicaLaunch *launch,
                                       bool single_group, MulticoreRuntime::CycleTraceRecorder *trace,
                                       uint32_t profile_owner) {
  if (launch == nullptr) return ordinary;
  if (!single_group || launch->epoch == 0 || launch->epoch > 0x7fffffff) AscendC::Trap();
  if (expert < launch->home) {
    return reinterpret_cast<GM_ADDR>(launch->local[projection] + expert * matrix_bytes);
  }
  const uint32_t slot = expert - launch->home;
  const auto start = ReplicaTraceCycle(trace);
  WaitReplicaEpoch(launch->ready[projection] + slot * MulticoreRuntime::DATA_CACHE_LINE_SIZE, launch->epoch);
  RecordReplicaStage(trace, ReplicaTraceStage::WEIGHT_WAIT, projection, start, ReplicaTraceCycle(trace),
                     slot, profile_owner);
  return reinterpret_cast<GM_ADDR>(launch->guest[projection] + slot * matrix_bytes);
}

__aicore__ inline GM_ADDR BankWeight(GM_ADDR ordinary, uint64_t matrix_bytes, uint32_t expert,
                                    uint32_t projection, const __gm__ ReplicaLaunch *replica,
                                    const __gm__ FrozenExpertBank *bank, bool single_group,
                                    MulticoreRuntime::CycleTraceRecorder *trace, uint32_t profile_owner) {
  if (bank != nullptr && expert >= bank->home && expert < 2 * bank->home) {
    if (!single_group) AscendC::Trap();
    return reinterpret_cast<GM_ADDR>(bank->weight[projection] + (expert - bank->home) * matrix_bytes);
  }
  return ReplicaWeight(ordinary, matrix_bytes, TrainableBankExpert(expert, bank), projection,
                       replica, single_group, trace, profile_owner);
}

}  // namespace MulticoreMoE

#endif  // HMC_MOE_REPLICA_WEIGHT_READY_H
