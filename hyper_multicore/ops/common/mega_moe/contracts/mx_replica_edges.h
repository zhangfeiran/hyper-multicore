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
constexpr uint32_t kMxGroupedGradientRecord = 17;
constexpr uint32_t kMxTwinUpGradientRecord = 18;
constexpr uint32_t kMxTwinBothGradientRecord = 19;

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool MxGroupedReturn(uint64_t version) {
  return version == kMxGroupedGradientRecord || version == kMxTwinUpGradientRecord ||
         version == kMxTwinBothGradientRecord;
}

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
  // Nonzero only when several peers contribute to one destination and other
  // destinations have independent writers. Otherwise use the peer ordinal.
  uint64_t targets = 0;
};

// Keep all contributions to one FP32 accumulator on a single team. Repeated
// destinations cost at least two reads, so assign them before singletons.
// Each lane visits its assigned peers in the original order in both projections.
struct MxGradientTargets {
  uint64_t seen = 0, repeated = 0;
  uint32_t distinct = 0, edges = 0;

#ifdef __NPU_ARCH__
  __aicore__
#endif
  inline void Add(uint32_t expert) {
    const uint64_t bit = 1ULL << expert;
    repeated |= seen & bit;
    distinct += (seen & bit) == 0;
    seen |= bit;
    ++edges;
  }

#ifdef __NPU_ARCH__
  __aicore__
#endif
  inline void Assign(MxGradientTeam &team, uint32_t workers) const {
    if (distinct < 2 || workers < 2 + 2 * kMxReplicaHelpers) return;
    const bool four = edges >= 4 && workers >= 2 + 6 * kMxReplicaHelpers;
    team.count = four && distinct > 2 ? (distinct < 4 ? distinct : 4) : 2;
    if (team.id >= team.count || !repeated) return;
    uint32_t load[kMxMaxGradientTeams] = {};
    for (uint32_t weight = 2; weight > 0; --weight) {
      uint64_t todo = weight == 2 ? repeated : seen ^ repeated;
      while (todo) {
        const uint64_t bit = todo & (0ULL - todo);
        uint32_t next = 0;
        for (uint32_t i = 1; i < team.count; ++i) {
          if (load[i] < load[next]) next = i;
        }
        load[next] += weight;
        if (team.id == next) team.targets |= bit;
        todo ^= bit;
      }
    }
  }
};

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool MxGradientAssigned(const MxGradientTeam &team, uint32_t expert, uint32_t ordinal) {
  if (team.targets) return (team.targets & (1ULL << expert)) != 0;
  return ordinal % team.count == team.id;
}

// The eligibility check and ACK must use the same ordered assignment. A
// third contribution disables paired reads, even for a repeated expert.
struct MxGradientPair {
  uint32_t count = 0, first = 0, second = 0;

#ifdef __NPU_ARCH__
  __aicore__
#endif
  inline void Add(uint32_t peer) {
    if (count == 0) first = peer;
    if (count == 1) second = peer;
    ++count;
  }

#ifdef __NPU_ARCH__
  __aicore__
#endif
  static inline bool Enabled(uint64_t version, uint32_t teams, bool up) {
    return teams == kMxMaxGradientTeams &&
           (version == kMxTwinBothGradientRecord || (up && version == kMxTwinUpGradientRecord));
  }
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

// Modes 1 and 2 are forward-only. Mode 3 transfers QP ownership to the
// backward gradient readers after both projections finish on the sender.
constexpr uint64_t kMxBackwardWeightBatch = 3;
struct MxUdmaWeightReady {
  MxDeviceWeightReady base;
  uint64_t mode;
};

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxDeviceWeight(uint64_t bytes, uint32_t port) {
  return bytes == sizeof(MxDeviceWeightReady) ||
         ((port == kMxForwardWeightPort || port == kMxBackwardWeightPort) && bytes == sizeof(MxUdmaWeightReady));
}

static_assert(sizeof(MxWeightReady) == kMxHostWeightWords * sizeof(uint64_t));
static_assert(sizeof(MxDeviceWeightReady) == kMxDeviceWeightWords * sizeof(uint64_t));
static_assert(sizeof(MxUdmaWeightReady) == (kMxDeviceWeightWords + 1) * sizeof(uint64_t));
}  // namespace MulticoreMx
