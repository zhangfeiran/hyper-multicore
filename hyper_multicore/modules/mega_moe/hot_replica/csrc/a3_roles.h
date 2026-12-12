// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "./a3_plan.h"

#ifndef HMC_ROLE_FN
#define HMC_ROLE_FN inline
#define HMC_ROLE_UB
#endif

namespace A3Plan {
// One rank's immutable role in an admitted plan. The tail is in the same
// order as the variable-length suffix of ReplicaGradientBandRecord.
constexpr int kRoleHeader = 8;
constexpr int kRoleWords = kRoleHeader + 4 * kExperts + kStride;
constexpr int kBandHeader = 16;
constexpr int kBandRecord = kBandHeader + kRoleWords - kRoleHeader;
constexpr int kGradientWords = (3 + 2 * kBandRecord + 3) / 4 * 4;
constexpr int kQuota = 8 + kStride;

HMC_ROLE_FN void Roles(const HMC_ROLE_UB int *rows, HMC_ROLE_UB int *role,
                       int rank, int home, int slots, bool bf16) {
  for (int i = 0; i < kRoleWords; ++i) role[i] = 0;
  int counts[kHome] = {}, cursor[kHome] = {}, last[kHome];
  const auto guests = rows + 8 + home;
  for (int peer = 0; peer < kRanks; ++peer) {
    for (int s = 0; s < slots; ++s) {
      const int e = guests[peer * kRowWords + s];
      if (e >= 0 && e / home == rank) ++counts[e % home];
    }
  }
  int n = 0;
  for (int i = 0; i < home; ++i) {
    cursor[i] = n;
    n += counts[i];
    last[i] = -1;
  }
  role[0] = n;
  role[2] = home;
  role[3] = slots;
  auto edges = role + kRoleHeader;
  int next = 0;
  for (int peer = 0; peer < kRanks; ++peer) {
    for (int s = 0; s < slots; ++s) {
      const int e = guests[peer * kRowWords + s];
      if (e < 0 || e / home != rank) continue;
      const int owner = e % home;
      // Stable group by owner for BF16. FP32 retains peer/slot order.
      const int idx = bf16 ? cursor[owner]++ : next++;
      edges[4 * idx] = peer;
      edges[4 * idx + 1] = s;
      edges[4 * idx + 2] = owner;
      last[owner] = idx;
    }
  }
  auto map = edges + 4 * n;
  int touched = 0;
  for (int i = 0; i < home; ++i) {
    if (last[i] < 0) continue;
    edges[4 * last[i] + 3] = 1;
    int active = 0;
    for (int src = 0; src < kRanks; ++src) active |= rows[rank * kRowWords + kQuota + src * kStride + i];
    // Empty owners have no local TN producer. Bits index compact scratch slots.
    if (!active) role[4] |= 1 << touched;
    map[i] = ++touched;
  }
  for (int s = 0; s < slots; ++s) {
    const int e = guests[rank * kRowWords + s];
    map[home + s] = e < 0 ? -1 : e / home;
    if (e >= 0) ++role[1];
  }
}

// Split only repeated matrices on a busy sender. A receiver gets one
// disjoint slice of each projection, then exchanges it with the other
// receivers of the same expert. Each guest holds an expert at most once.
// The guest has no owned gradient edges, so its otherwise unused edge
// storage can hold all (local slot, remote slot) pairs after the map.
constexpr int kExchangeThreshold = 5;
constexpr int kExchangeStart = kRoleHeader + kStride;
constexpr int kExchangeCount = 5;
constexpr int kExchangePeers = 6;
constexpr int kSplitExperts = 7;
static_assert(kExchangeStart + 4 * (kRanks - 2) * kHome <= kRoleWords);

HMC_ROLE_FN void Publication(const HMC_ROLE_UB int *rows, HMC_ROLE_UB int *role, int rank) {
  if (rows[2] < kExchangeThreshold || (!role[0] && !role[1])) return;
  const int home = role[2], slots = role[3];
  const auto guests = rows + 8 + home;
  if (role[0]) {
    if (role[0] < kExchangeThreshold) return;
    int seen = 0;
    for (int i = 0; i < role[0]; ++i) {
      const int bit = 1 << role[kRoleHeader + 4 * i + 2];
      role[kSplitExperts] |= seen & bit;
      seen |= bit;
    }
    return;
  }
  int sent[kRanks] = {};
  for (int r = 0; r < kRanks; ++r) {
    for (int s = 0; s < slots; ++s) {
      const int e = guests[r * kRowWords + s];
      if (e >= 0) ++sent[e / home];
    }
  }
  for (int local = 0; local < role[1]; ++local) {
    const int expert = guests[rank * kRowWords + local];
    if (sent[expert / home] < kExchangeThreshold) continue;
    const int start = role[kExchangeCount];
    int part = 0;
    for (int peer = 0; peer < kRanks; ++peer) {
      if (peer == rank) continue;
      for (int s = 0; s < slots; ++s) {
        if (guests[peer * kRowWords + s] != expert) continue;
        part += peer < rank;
        role[kExchangePeers] |= 1 << peer;
        auto edge = role + kExchangeStart + 4 * role[kExchangeCount]++;
        edge[0] = peer;
        edge[1] = s;
        edge[2] = local;
        break;
      }
    }
    const int count = role[kExchangeCount] - start + 1;
    for (int i = start; i < role[kExchangeCount]; ++i) {
      role[kExchangeStart + 4 * i + 3] = count * kRanks + part;
    }
  }
}

// Counting starts at the logical-expert prefix. The physical destinations
// consume consecutive occurrences in increasing rank and slot order.
HMC_ROLE_FN void SortedTile(const HMC_ROLE_UB int *rows, const HMC_ROLE_UB int *counts,
                            HMC_ROLE_UB int *tile, int src, int experts, int width, int start, int end) {
  int next[kExperts], offset = 0;
  for (int e = 0; e < experts; ++e) {
    next[e] = offset;
    offset += counts[e];
  }
  for (int dst = 0; dst < kRanks; ++dst) {
    auto row = rows + dst * kRowWords;
    for (int slot = 0; slot < width; ++slot) {
      const int n = row[kQuota + src * kStride + slot];
      if (!n) continue;
      const int e = row[8 + slot];
      const int first = next[e];
      next[e] += n;
      for (int i = Max(start, first); i < Min(end, next[e]); ++i) tile[i - start] = dst * width + slot;
    }
  }
}
}  // namespace A3Plan
#undef HMC_ROLE_FN
#undef HMC_ROLE_UB
