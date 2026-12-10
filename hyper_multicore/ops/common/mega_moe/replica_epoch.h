// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_MOE_REPLICA_EPOCH_H
#define HMC_MOE_REPLICA_EPOCH_H

#include "kernel_operator.h"

namespace MulticoreRuntime {

constexpr uint64_t kReplicaFlagLineBytes = 64;

__aicore__ inline void PublishReplicaEpoch(GM_ADDR address, int32_t epoch) {
  AscendC::GlobalTensor<int32_t> flag;
  flag.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(address), 1);
  AscendC::PipeBarrier<PIPE_ALL>();
  flag.SetValue(0, epoch);
  AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                    AscendC::DcciDst::CACHELINE_OUT>(flag);
  AscendC::PipeBarrier<PIPE_ALL>();
}

constexpr uint64_t kA3EpochPollCycles = 50;

__aicore__ inline void WaitReplicaEpoch(uint64_t address, uint64_t epoch) {
  const auto word = reinterpret_cast<const __gm__ volatile int32_t *>(address);
  AscendC::GlobalTensor<int32_t> flag;
  flag.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(address), 1);
  AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                    AscendC::DcciDst::CACHELINE_OUT>(flag);
  uint64_t refreshed = AscendC::GetSystemCycle();
  while (*word < static_cast<int32_t>(epoch)) {
    // Keep waiting lanes from continuously invalidating cache lines while a
    // peer SDMA write or producer tile is in flight.
    const uint64_t now = AscendC::GetSystemCycle();
    if (now - refreshed >= kA3EpochPollCycles) {
      AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                        AscendC::DcciDst::CACHELINE_OUT>(flag);
      refreshed = now;
    }
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace MulticoreRuntime

#endif  // HMC_MOE_REPLICA_EPOCH_H
