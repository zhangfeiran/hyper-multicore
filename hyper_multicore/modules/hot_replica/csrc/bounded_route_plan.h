// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Single-node EP16 placement with the BF16 MTE cost model from _planner/receive.py.
#pragma once
#ifndef FN
#define FN inline
#define UB
#endif
namespace bounded_route {
constexpr int ranks = 16, experts = 128, home = 8, stride = 16, wire_len = 16 * 131;
constexpr int native_guest_slots = 2 * home / 3;
constexpr int native_partials_mask = 1 << 11;
constexpr int candidate_len = 8 + 128 * 4, candidates = 4, row_len = 8 + 16 + 16 * 16;
FN int smaller(int a, int b) { return a < b ? a : b; }
FN int larger(int a, int b) { return a > b ? a : b; }
// Multiply costs by 59 to compare integer row savings without FP roundoff.
// The MTE edge cost is 5920 * cores / 59. Training splits it into two transfer phases.
FN int price(int sent, int recv, int cores, bool training) {
  if (!training) return 5920 * cores * larger(sent, recv);
  return 1480 * cores * (2 * larger(sent, recv) + larger(2 * sent, recv));
}
FN bool wins(int gain, int width, int n, int peak, int oldGain, int oldWidth, int oldN, int oldPeak) {
  if (gain != oldGain) return gain > oldGain;
  if (width != oldWidth) return width < oldWidth;
  if (n != oldN) return n < oldN;
  return peak < oldPeak;
}
// scratch: far below 1 AIV's UB. Input counts are bounded before accumulation.
FN void search(const UB int *wire, UB int *out, UB int *scratch, int mode, int cores, int setup59, int source_bound,
               bool training) {
  UB int *rest = scratch;
  UB int *loads = rest + 128;
  UB int *sent = loads + 16;
  UB int *recv = sent + 16;
  UB int *blocked = recv + 16;
  UB int *guests = blocked + 16;  // one rank bitmask per logical expert
  for (int i = 0; i < 128 + 4 * 16 + 128; i++) scratch[i] = 0;
  for (int i = 0; i < candidate_len; i++) out[i] = 0;
  int total = 0, peak = 0;
  for (int s = 0; s < ranks; s++) {
    auto row = wire + s * 131;
    if (row[0] != 0 || row[1] < 0 || row[1] > source_bound || row[2] != wire[2] || (row[2] & (32 | 64 | 512))) return;
    int sum = 0;
    for (int e = 0; e < experts; e++) {
      int n = row[3 + e];
      if (n < 0 || n > row[1]) return;
      rest[e] += n;
      sum += n;
    }
    if (sum != 8 * row[1]) return;
    total += sum;
  }
  for (int e = 0; e < experts; e++) loads[e / home] += rest[e];
  for (int r = 0; r < ranks; r++) peak = larger(peak, loads[r]);
  out[0] = 1;
  out[4] = peak;
  int mean = (total + 15) / 16;
  if (59 * (peak - mean) <= setup59) return;
  // Native gradients use FP32 bands for at most floor(2 * home / 3) active guests.
  // Wider native placements have a different BF16 rounding contract.
  const int guest_limit = (wire[2] & native_partials_mask) ? native_guest_slots : home;
  int target = mode < 2 ? mean : (mean + peak + 1) / 2, slots = (mode % 2 == 0) ? guest_limit : 1;
  int width = 0, maxsent = 0, maxrecv = 0;
  for (int moves = 0; moves < ranks * slots;) {
    int owner = -1;
    for (int r = 0; r < ranks; r++)
      if (!blocked[r] && loads[r] > target && (owner < 0 || loads[r] > loads[owner])) owner = r;
    if (owner < 0) break;
    int dst = -1, expert = -1, nrows = 0, bscore = 0, blocal = 0, bwhole = 0;
    for (int r = 0; r < ranks; r++) {
      if (loads[r] >= target || recv[r] >= slots) continue;
      int transfer = price(larger(maxsent, sent[owner] + 1), larger(maxrecv, recv[r] + 1), cores, training);
      // A rank stays on its side of target. Gradient return uses the disjoint
      // owner and guest roles to share one FP32 band in the local expert bank.
      int room = smaller(loads[owner] - target, target - loads[r]);
      for (int e = owner * home; e < (owner + 1) * home; e++) {
        int n = smaller(room, rest[e]);
        if (!n || (guests[e] & (1 << r))) continue;
        int relief = loads[owner] - larger(loads[owner] - n, loads[r] + n);
        int score = 59 * relief - transfer, local = smaller(n, wire[131 * r + 3 + e]), whole = (n == rest[e]);
        // Ascending rank and expert resolve final equal keys.
        bool tie = local > blocal ||
                   (local == blocal && (whole > bwhole || (whole == bwhole && loads[r] < loads[dst < 0 ? 0 : dst])));
        if (dst < 0 || score > bscore || (score == bscore && tie)) {
          dst = r;
          expert = e;
          nrows = n;
          bscore = score;
          blocal = local;
          bwhole = whole;
        }
      }
    }
    if (dst < 0) {
      blocked[owner] = 1;
      continue;
    }
    auto m = out + 8 + 4 * moves;
    m[0] = owner;
    m[1] = dst;
    m[2] = expert;
    m[3] = nrows;
    moves++;
    rest[expert] -= nrows;
    loads[owner] -= nrows;
    loads[dst] += nrows;
    guests[expert] |= 1 << dst;
    maxsent = larger(maxsent, ++sent[owner]);
    maxrecv = larger(maxrecv, ++recv[dst]);
    if (recv[dst] > width) width = larger(1, 2 * width);
    int after = 0;
    for (int r = 0; r < ranks; r++) after = larger(after, loads[r]);
    int gain = 59 * (peak - after) - price(maxsent, maxrecv, cores, training);
    if (gain > setup59 && wins(gain, width, moves, after, out[1], out[2], out[3], out[4])) {
      out[1] = gain;
      out[2] = width;
      out[3] = moves;
      out[4] = after;
    }
  }
}
// One destination block emits sorted guest publication slots and the 16 source quotas.
// Row: [valid,width,nmoves,peak,0..0] + 16 logical slots + dispatch[source][local_slot].
FN void lower(const UB int *wire, const UB int *all, UB int *row, UB int *scratch, int rank, int receive_bound) {
  for (int i = 0; i < row_len; i++) row[i] = 0;
  for (int i = 0; i < 16; i++) row[8 + i] = -1;
  if (!all[0]) return;
  auto best = all;
  for (int a = 1; a < candidates; a++) {
    auto cand = all + a * candidate_len;
    if (wins(cand[1], cand[2], cand[3], cand[4], best[1], best[2], best[3], best[4])) best = cand;
  }
  if (best[4] > receive_bound) return;
  row[0] = 1;
  row[1] = best[2];
  row[2] = best[3];
  row[3] = best[4];
  UB int *guestRows = scratch;  // [expert][rank]
  for (int i = 0; i < 128 * 16; i++) guestRows[i] = 0;
  for (int i = 0; i < best[3]; i++) {
    auto move = best + 8 + 4 * i;
    guestRows[16 * move[2] + move[1]] = move[3];
  }
  int next = 8;
  for (int e = 0; e < 128; e++) {
    int owner = e / 8;
    if (owner != rank && !guestRows[e * 16 + rank]) continue;
    int slot = owner == rank ? e % 8 : next++;
    row[8 + slot] = e;
    int quota[16], local[16], total = 0, borrowed = 0;
    for (int d = 0; d < 16; d++) {
      total += wire[d * 131 + 3 + e];
      quota[d] = guestRows[e * 16 + d];
      borrowed += quota[d];
    }
    if (!borrowed) {
      for (int s = 0; s < 16; s++) row[24 + s * 16 + slot] = wire[s * 131 + 3 + e];
      continue;
    }
    quota[owner] = total - borrowed;
    int left = 0;
    for (int d = 0; d < 16; d++) {
      local[d] = smaller(quota[d], wire[d * 131 + 3 + e]);
      if (d < rank) left += quota[d] - local[d];
    }
    int right = left + quota[rank] - local[rank], offset = 0;
    for (int s = 0; s < 16; s++) {
      int end = offset + wire[s * 131 + 3 + e] - local[s];
      row[24 + s * 16 + slot] = larger(0, smaller(end, right) - larger(offset, left)) + (s == rank ? local[s] : 0);
      offset = end;
    }
  }
}
}  // namespace bounded_route
