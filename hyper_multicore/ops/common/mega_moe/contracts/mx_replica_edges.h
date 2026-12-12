// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cstdint>

namespace MulticoreMx {
constexpr uint32_t kMxReplicaHelpers = 4;
constexpr uint32_t kMxHostWeightWords = 5;
constexpr uint32_t kMxDeviceWeightWords = 7;
constexpr uint32_t kMxDeviceGradientRecord = 10;
constexpr uint32_t kMxPipelinedGradientRecord = 11;
constexpr uint32_t kMxMappedGradientRecord = 12;
constexpr uint32_t kMxTeamGradientRecord = 13;
constexpr uint32_t kMxAdaptiveGradientRecord = 14;
constexpr uint32_t kMxMaxGradientTeams = 4;
constexpr uint32_t kMxForwardWeightPort = 31;
constexpr uint32_t kMxBackwardWeightPort = 37;
constexpr uint32_t kMxBackwardGroupsPort = 19;
constexpr uint32_t kMxBackwardReturnPort = 40;

// Weighted expert graphs append the probability workspace and origin after
// the replica records. Ordinary B0 and local expert graphs have neither record.
#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool HasMxReplicaTail(uint32_t count, uint32_t last_port) {
  return count == last_port + 1 || count == last_port + 3;
}

struct MxGradientTeam {
  uint32_t id, lane, count;
};

// The original four even helpers own team 0. Odd AIV 1 owns termination.
// Other odd workers may join only after their final QP0 operation and quiet.
#ifdef __NPU_ARCH__
__aicore__
#endif
inline MxGradientTeam MxGradientWorker(uint32_t worker) {
  if (worker % 2 == 0 || worker == 1) {
    return {0, worker == 1 ? kMxReplicaHelpers : worker / 2, 1};
  }
  const uint32_t ordinal = (worker - 3) / 2;
  return {1 + ordinal / kMxReplicaHelpers, ordinal % kMxReplicaHelpers, 1};
}

struct MxWeightReady {
  uint64_t epoch, ready[2], home, slots;
};

struct MxDeviceWeightReady {
  MxWeightReady base;
  uint64_t copies, credit;
};

// Forward only. The backward helpers reuse the same QPs for gradient return.
struct MxUdmaWeightReady {
  MxDeviceWeightReady base;
  uint64_t mode;
};

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxDeviceWeight(uint64_t bytes, uint32_t port) {
  return bytes == sizeof(MxDeviceWeightReady) ||
         (port == kMxForwardWeightPort && bytes == sizeof(MxUdmaWeightReady));
}

static_assert(sizeof(MxWeightReady) == kMxHostWeightWords * sizeof(uint64_t));
static_assert(sizeof(MxDeviceWeightReady) == kMxDeviceWeightWords * sizeof(uint64_t));
static_assert(sizeof(MxUdmaWeightReady) == (kMxDeviceWeightWords + 1) * sizeof(uint64_t));
}  // namespace MulticoreMx
