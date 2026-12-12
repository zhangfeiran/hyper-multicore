// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The Host tests and AIV kernels run the same bounded integer implementation.
#ifndef HMC_PLAN_FN
#define HMC_PLAN_FN inline
#define HMC_PLAN_UB
#endif

namespace A3Plan {
constexpr int kRanks = 16;
constexpr int kHome = 8;  // upper bound, E96 uses 6
constexpr int kExperts = kRanks * kHome;
constexpr int kStride = 2 * kHome;
constexpr int kLevels = 5;
constexpr int kCandidates = 2 * kLevels;
constexpr int kCandidateWords = 8 + 3 * kExperts;
constexpr int kRowWords = 8 + kStride * (kRanks + 1);
constexpr int kScratchWords = 2 * kExperts + 6 * kRanks;
constexpr int kScale = 177;
constexpr int kOk = 1, kInvalidWire = -1, kNoCapacity = -2, kNeedsRepair = -3;

HMC_PLAN_FN int Min(int x, int y) { return x < y ? x : y; }
HMC_PLAN_FN int Max(int x, int y) { return x > y ? x : y; }

// bf16_cost uses 18 H I FLOPs per training row and 6 H I for inference.
// Multiplying by 3*59 keeps both MTE phase prices integral for any core count.
HMC_PLAN_FN int Charge(int sent, int received, int cores, bool training) {
  if (!training) return 3 * 5920 * cores * Max(sent, received);
  return 1480 * cores * (2 * Max(sent, received) + Max(2 * sent, received));
}

HMC_PLAN_FN bool Wins(int gain, int width, int n, int peak, const HMC_PLAN_UB int *best) {
  if (gain != best[1]) return gain > best[1];
  if (width != best[2]) return width < best[2];
  if (n != best[3]) return n < best[3];
  return peak < best[4];
}

// Each pair evaluates one level with the configured budget and with one slot.
// Retain the same order on ties. Duplicate levels and identical one-slot
// searches can never replace an earlier, equal prefix.
HMC_PLAN_FN int Target(const HMC_PLAN_UB int *loads, HMC_PLAN_UB int *cold, int mean, int peak,
                       int level, int cores, int setup, bool training) {
  if (level == 0) return mean;
  if (level == 4) return (mean + peak) / 2;
  int n = 0, donor = -1;
  for (int r = 0; r < kRanks; ++r) {
    if (donor < 0 && loads[r] == peak) {
      donor = r;
      continue;
    }
    int i = n++;
    while (i > 0 && cold[i - 1] > loads[r]) {
      cold[i] = cold[i - 1];
      --i;
    }
    cold[i] = loads[r];
  }
  int best = 0, gain = setup, sum = peak;
  for (int k = 1; k < kRanks; ++k) {
    sum += cold[k - 1];
    const int target = Max(mean, (sum + k) / (k + 1));
    cold[k - 1] = target;
    const int saved = (peak - target) * kScale - Charge(k, 1, cores, training);
    if (saved > gain) {
      best = k;
      gain = saved;
    }
  }
  const int k = level == 1 ? best : (level == 2 ? best - 1 : best + 1);
  return best && k >= 1 && k < kRanks ? cold[k - 1] : mean;
}

// Candidate words are status, gain, compact width, edge count, peak, target,
// budget and original peak, followed by (guest, expert, rows) triples.
HMC_PLAN_FN void Search(const HMC_PLAN_UB int *wire, HMC_PLAN_UB int *out, HMC_PLAN_UB int *scratch,
                        int experts, int mode, int budget, int cores, int setup, bool training, int limit) {
  const int home = experts / kRanks, pitch = experts + 3;
  auto rest = scratch;
  auto used = rest + kExperts;
  auto loads = used + kExperts;
  auto sent = loads + kRanks;
  auto received = sent + kRanks;
  auto blocked = received + kRanks;
  auto cold = blocked + kRanks;
  for (int i = 0; i < kScratchWords; ++i) scratch[i] = 0;
  for (int i = 0; i < kCandidateWords; ++i) out[i] = 0;
  out[0] = kInvalidWire;
  int total = 0;
  constexpr int fence = 1 << 12;
  for (int s = 0; s < kRanks; ++s) {
    const auto row = wire + s * pitch;
    if (row[0] != 0 || row[1] < 0 || row[1] > 16384 || ((row[2] ^ wire[2]) & ~fence) ||
        (row[2] & ~(31 | (1 << 10) | fence))) return;
    int n = 0;
    for (int e = 0; e < experts; ++e) {
      const int count = row[3 + e];
      if (count < 0 || count > row[1]) return;
      rest[e] += count;
      n += count;
    }
    if (n != 8 * row[1]) return;
    total += n;
  }
  int peak = 0;
  for (int e = 0; e < experts; ++e) loads[e / home] += rest[e];
  for (int r = 0; r < kRanks; ++r) peak = Max(peak, loads[r]);
  const int mean = (total + kRanks - 1) / kRanks;
  out[4] = out[7] = peak;
  if (limit >= 0 && peak > limit) {
    out[0] = mean > limit ? kNoCapacity : kNeedsRepair;
    return;
  }
  out[0] = kOk;
  if (!budget || (peak - mean) * kScale <= setup) return;
  const int target = Target(loads, cold, mean, peak, mode / 2, cores, setup, training);
  const int slots = mode % 2 ? 1 : budget;
  out[5] = target;
  out[6] = slots;
  int width = 0, max_sent = 0, max_received = 0;
  for (int n = 0; n < kRanks * slots;) {
    int owner = -1;
    for (int r = 0; r < kRanks; ++r) {
      if (!blocked[r] && loads[r] > target && (owner < 0 || loads[r] > loads[owner])) owner = r;
    }
    if (owner < 0) break;
    int guest = -1, expert = -1, amount = 0, best = 0, local = 0, whole = 0;
    for (int r = 0; r < kRanks; ++r) {
      if (loads[r] >= target || received[r] >= slots) continue;
      const int cost = Charge(Max(max_sent, sent[owner] + 1), Max(max_received, received[r] + 1),
                              cores, training);
      const int room = Min(loads[owner] - target, target - loads[r]);
      // Neither rank can cross the target, so the moved rows are exactly the
      // relief. An equal score can still win on locality or whole experts.
      if (guest >= 0 && room * kScale - cost < best) continue;
      for (int e = owner * home; e < (owner + 1) * home; ++e) {
        const int moved = Min(room, rest[e]);
        if (!moved || (used[e] & (1 << r))) continue;
        const int score = moved * kScale - cost;
        if (guest >= 0 && score < best) continue;
        const int hit = Min(moved, wire[r * pitch + 3 + e]), full = moved == rest[e];
        const bool tie = hit > local || (hit == local &&
            (full > whole || (full == whole && guest >= 0 && loads[r] < loads[guest])));
        if (guest < 0 || score > best || (score == best && tie)) {
          guest = r;
          expert = e;
          amount = moved;
          best = score;
          local = hit;
          whole = full;
        }
      }
    }
    if (guest < 0) {
      blocked[owner] = 1;
      continue;
    }
    auto edge = out + 8 + 3 * n++;
    edge[0] = guest;
    edge[1] = expert;
    edge[2] = amount;
    loads[guest] += amount;
    loads[owner] -= amount;
    rest[expert] -= amount;
    used[expert] |= 1 << guest;
    max_sent = Max(max_sent, ++sent[owner]);
    max_received = Max(max_received, ++received[guest]);
    if (received[guest] > width) width = Min(budget, Max(1, width * 2));
    int after = 0;
    for (int r = 0; r < kRanks; ++r) after = Max(after, loads[r]);
    const int price = Charge(max_sent, max_received, cores, training);
    const int gain = (peak - after) * kScale - price;
    if (gain > setup && Wins(gain, width, n, after, out)) {
      out[1] = gain;
      out[2] = width;
      out[3] = n;
      out[4] = after;
    }
    // Future prefixes cannot lower the peak past target, lower the price or
    // shrink the compact width. A tie has strictly more edges.
    if ((peak - target) * kScale - price <= Max(setup, out[1])) break;
  }
}

// One destination produces the sorted physical slot list and its per-source
// quotas. Rank-local rows are consumed first. On this single node the other
// source/destination pairs are matched in increasing rank order.
constexpr int kLowerScratchWords = kExperts + kStride * kRanks;
static_assert(kLowerScratchWords >= kScratchWords, "Host checks reuse one scratch array");
HMC_PLAN_FN void Lower(const HMC_PLAN_UB int *wire, const HMC_PLAN_UB int *plans, HMC_PLAN_UB int *row,
                       HMC_PLAN_UB int *scratch, int experts, int rank) {
  for (int i = 0; i < kRowWords; ++i) row[i] = 0;
  for (int i = 0; i < kStride; ++i) row[8 + i] = -1;
  row[0] = plans[0];
  if (plans[0] != kOk) return;
  auto best = plans;
  for (int i = 1; i < kCandidates; ++i) {
    auto cand = plans + i * kCandidateWords;
    if (Wins(cand[1], cand[2], cand[3], cand[4], best)) best = cand;
  }
  row[1] = best[2];
  row[2] = best[3];
  row[3] = best[4];
  const int pitch = experts + 3, home = experts / kRanks;
  // Each AIV owns a destination. Only its home and borrowed experts require
  // a full vector of destination quotas, even for a dense source matrix.
  auto slot_of = scratch;
  auto quotas = scratch + kExperts;
  for (int e = 0; e < experts; ++e) slot_of[e] = -1;
  for (int i = 0; i < home; ++i) {
    const int e = rank * home + i;
    row[8 + i] = e;
    slot_of[e] = i;
  }
  for (int i = 0; i < best[3]; ++i) {
    auto move = best + 8 + 3 * i;
    if (move[0] == rank) slot_of[move[1]] = kStride;
  }
  int next = home;
  for (int e = 0; e < experts; ++e) {
    if (slot_of[e] == kStride) {
      row[8 + next] = e;
      slot_of[e] = next++;
    }
  }
  for (int i = 0; i < next * kRanks; ++i) quotas[i] = 0;
  for (int i = 0; i < best[3]; ++i) {
    auto move = best + 8 + 3 * i;
    const int slot = slot_of[move[1]];
    if (slot >= 0) quotas[slot * kRanks + move[0]] = move[2];
  }
  auto dispatch = row + 8 + kStride;
  for (int slot = 0; slot < next; ++slot) {
    const int e = row[8 + slot];
    const int owner = e / home;
    auto quota = quotas + slot * kRanks;
    int total = 0, borrowed = 0;
    for (int d = 0; d < kRanks; ++d) {
      total += wire[d * pitch + 3 + e];
      borrowed += quota[d];
    }
    if (!borrowed) {
      for (int s = 0; s < kRanks; ++s) dispatch[s * kStride + slot] = wire[s * pitch + 3 + e];
      continue;
    }
    quota[owner] = total - borrowed;
    int left = 0, local[kRanks];
    for (int d = 0; d < kRanks; ++d) {
      local[d] = Min(quota[d], wire[d * pitch + 3 + e]);
      if (d < rank) left += quota[d] - local[d];
    }
    int right = left + quota[rank] - local[rank], offset = 0;
    for (int s = 0; s < kRanks; ++s) {
      const int end = offset + wire[s * pitch + 3 + e] - local[s];
      dispatch[s * kStride + slot] = Max(0, Min(end, right) - Max(offset, left)) + (s == rank ? local[s] : 0);
      offset = end;
    }
  }
}
}  // namespace A3Plan
#undef HMC_PLAN_FN
#undef HMC_PLAN_UB
