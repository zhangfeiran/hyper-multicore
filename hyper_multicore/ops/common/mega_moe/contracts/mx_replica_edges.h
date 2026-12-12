// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cstdint>

namespace MulticoreMx {
constexpr uint32_t kMxReplicaHelpers = 4;
constexpr uint32_t kMxHostWeightWords = 5;
constexpr uint32_t kMxDeviceWeightWords = 7;
constexpr uint32_t kMxDeviceGradientRecord = 10;
constexpr uint32_t kMxForwardWeightPort = 31;
constexpr uint32_t kMxBackwardWeightPort = 37;
constexpr uint32_t kMxBackwardReturnPort = 40;

// Weighted expert graphs append the probability workspace and origin after
// the replica records. Ordinary B0 and local expert graphs have neither record.
#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool HasMxReplicaTail(uint32_t count, uint32_t last_port) {
  return count == last_port + 1 || count == last_port + 3;
}

struct MxWeightReady {
  uint64_t epoch, ready[2], home, slots;
};

struct MxDeviceWeightReady {
  MxWeightReady base;
  uint64_t copies, credit;
};

static_assert(sizeof(MxWeightReady) == kMxHostWeightWords * sizeof(uint64_t));
static_assert(sizeof(MxDeviceWeightReady) == kMxDeviceWeightWords * sizeof(uint64_t));
}  // namespace MulticoreMx
