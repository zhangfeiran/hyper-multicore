// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

namespace ReplicaHost {
using PhasePrices = std::vector<std::pair<double, double>>;

inline double TransferCost(double sent, double received, const PhasePrices& phases) {
  double cost = 0.;
  for (auto [owner, guest] : phases) cost += std::max(owner * sent, guest * received);
  return cost;
}

struct PrefixMove {
  int owner, guest, expert;
  int64_t first, last, peak;
  double sent, received, charge;
};

using PrefixKey = std::tuple<double, int, double, size_t, int64_t>;

struct PrefixSelection {
  int64_t peak;
  int64_t best_seen;
  bool has_best;
  PrefixKey best;
  std::vector<PrefixMove> moves;
};

struct PrefixScore {
  int64_t capacity;
  double compute, setup;
};

inline int CompactWidth(int max_occupied, int slots) {
  if (max_occupied <= 0) return 0;
  int width = 1;
  while (width < max_occupied) width *= 2;
  return std::min(slots, width);
}

inline PrefixMove FindBestPrefixMove(
    int owner, int home, int slots, int64_t target, double multiplier, const PhasePrices& phases,
    const std::vector<int64_t>& remaining, const std::vector<int64_t>& loads,
    const std::vector<int64_t>& nodes, const std::vector<std::vector<int64_t>>& counts,
    const std::vector<int>& occupied, const std::vector<std::vector<bool>>& guests,
    const std::vector<double>& sent, const std::vector<double>& received,
    double max_sent, double max_received) {
  const int ranks = loads.size();
  const auto excess = loads[owner] - target;
  using Key = std::tuple<double, double, int64_t, bool, int64_t, int, int>;
  Key best{};
  PrefixMove selected{};
  selected.guest = -1;
  for (int guest = 0; guest < ranks; ++guest) {
    const auto load = loads[guest], room = target - load;
    if (room <= 0 || occupied[guest] >= slots) continue;
    const double charge = nodes[owner] == nodes[guest] ? 1.0 : multiplier;
    const double outgoing = std::max(max_sent, sent[owner] + charge);
    const double incoming = std::max(max_received, received[guest] + charge);
    const auto transfer = TransferCost(outgoing, incoming, phases);
    if (selected.guest >= 0 && std::min(room, (loads[owner] - load) / 2) - transfer < std::get<0>(best)) continue;
    for (int e = owner * home; e < (owner + 1) * home; ++e) {
      const auto end = remaining[e];
      if (end == 0 || guests[guest][e]) continue;
      const auto start = std::max<int64_t>(0, end - std::min(excess, room));
      const auto moved = end - start;
      if (moved <= 0) continue;
      const auto relief = loads[owner] - std::max(loads[owner] - moved, load + moved);
      Key key(relief - transfer, -charge, std::min(moved, counts[guest][e]), start == 0, -load, -guest, -e);
      if (selected.guest < 0 || key > best) {
        best = key;
        selected = {owner, guest, e, start, end, 0, outgoing, incoming, charge};
      }
    }
  }
  return selected;
}

// Record every legal move, including equal-peak prefixes. Selection and the hard-capacity
// repair use the same score and materializer in receive.py for all execution paths.
inline std::vector<PrefixMove> SearchPrefixes(
    std::vector<int64_t> remaining, std::vector<int64_t> loads, const std::vector<int64_t>& nodes,
    const std::vector<std::vector<int64_t>>& counts, int slots, int64_t target,
    double multiplier, const PhasePrices& phases) {
  const int ranks = loads.size();
  const int home = remaining.size() / ranks;
  std::vector<int> occupied(ranks);
  std::vector<std::vector<bool>> guests(ranks, std::vector<bool>(remaining.size()));
  std::vector<double> sent(ranks), received(ranks);
  double max_sent = 0, max_received = 0;
  std::priority_queue<std::pair<int64_t, int>> donors;
  std::vector<PrefixMove> moves;
  for (int r = 0; r < ranks; ++r) {
    if (loads[r] > target) donors.emplace(loads[r], -r);
  }
  while (!donors.empty()) {
    const int owner = -donors.top().second;
    donors.pop();
    auto selected = FindBestPrefixMove(owner, home, slots, target, multiplier, phases, remaining, loads,
                                       nodes, counts, occupied, guests, sent, received, max_sent, max_received);
    if (selected.guest < 0) continue;
    const auto moved = selected.last - selected.first;
    const auto guest = selected.guest;
    loads[owner] -= moved;
    loads[guest] += moved;
    ++occupied[guest];
    guests[guest][selected.expert] = true;
    remaining[selected.expert] = selected.first;
    sent[owner] += selected.charge;
    received[guest] += selected.charge;
    max_sent = selected.sent;
    max_received = selected.received;
    if (loads[owner] > target) donors.emplace(loads[owner], -owner);
    selected.peak = *std::max_element(loads.begin(), loads.end());
    moves.push_back(selected);
  }
  return moves;
}

struct GuestShare {
  int guest;
  int64_t share;
};

struct WaterfillScratch {
  std::vector<int> parts, order, bfs_queue, act_occ;
  std::vector<int64_t> bg;
  std::vector<std::vector<int>> adj;
  std::vector<double> act_sent, act_recd;

  explicit WaterfillScratch(int ranks)
      : act_occ(ranks), adj(ranks), act_sent(ranks), act_recd(ranks) {
    parts.reserve(ranks);
    order.reserve(ranks);
    bg.reserve(ranks);
    bfs_queue.reserve(ranks);
  }
};

inline bool WaterfillExpert(int expert, int home, int64_t weight, std::vector<int64_t>* loads,
                            std::vector<int64_t>* owner_share,
                            std::vector<std::vector<GuestShare>>* guest_shares,
                            WaterfillScratch* scratch) {
  const int owner = expert / home;
  auto& gs = (*guest_shares)[expert];
  const int m = static_cast<int>(gs.size()) + 1;
  auto& parts = scratch->parts;
  auto& bg = scratch->bg;
  auto& order = scratch->order;
  parts.resize(m);
  bg.resize(m);
  order.resize(m);
  parts[0] = owner;
  bg[0] = (*loads)[owner] - (*owner_share)[expert];
  for (int i = 0; i < static_cast<int>(gs.size()); ++i) {
    parts[i + 1] = gs[i].guest;
    bg[i + 1] = (*loads)[gs[i].guest] - gs[i].share;
  }
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return bg[a] != bg[b] ? bg[a] < bg[b] : parts[a] < parts[b];
  });
  int64_t pref = 0;
  int j = 0;
  for (int pos = 0; pos < m; ++pos) {
    const int64_t b = bg[order[pos]];
    if (pos > 0 && static_cast<int64_t>(pos) * b - pref > weight) break;
    pref += b;
    j = pos + 1;
  }
  const int64_t total_fill = weight + pref;
  const int64_t q = total_fill / j;
  const int64_t rem = total_fill % j;
  bool changed = false;
  for (int pos = 0; pos < m; ++pos) {
    const int idx = order[pos];
    const int rank = parts[idx];
    const int64_t new_load = pos < j ? q + (pos < rem ? 1 : 0) : bg[idx];
    const int64_t new_share = new_load - bg[idx];
    if (idx == 0) {
      if (new_share != (*owner_share)[expert]) changed = true;
      (*owner_share)[expert] = new_share;
    } else {
      if (new_share != gs[idx - 1].share) changed = true;
      gs[idx - 1].share = new_share;
    }
    (*loads)[rank] = new_load;
  }
  return changed;
}

inline void RebalanceActiveExperts(const std::vector<int>& active_experts, int home,
                                   const std::vector<int64_t>& totals, std::vector<int64_t>* loads,
                                   std::vector<int64_t>* owner_share,
                                   std::vector<std::vector<GuestShare>>* guest_shares,
                                   WaterfillScratch* scratch) {
  const int max_passes = active_experts.size() <= 1 ? 1 : 8;
  for (int pass = 0; pass < max_passes; ++pass) {
    bool changed = false;
    for (const int expert : active_experts) {
      if (WaterfillExpert(expert, home, totals[expert], loads, owner_share, guest_shares, scratch)) {
        changed = true;
      }
    }
    if (!changed) break;
  }
}

inline int PeakCluster(int owner, int ranks, int home, const std::vector<int64_t>& loads,
                       const std::vector<int>& active_experts,
                       const std::vector<std::vector<GuestShare>>& guest_shares,
                       std::vector<bool>* in_cluster, WaterfillScratch* scratch) {
  in_cluster->assign(ranks, false);
  const int64_t thresh = loads[owner] - 1;
  auto& adj = scratch->adj;
  for (int r = 0; r < ranks; ++r) adj[r].clear();
  for (const int expert : active_experts) {
    const int o = expert / home;
    if (loads[o] < thresh) continue;
    for (const auto& gs : guest_shares[expert]) {
      if (gs.share > 0 && loads[gs.guest] >= thresh) {
        adj[o].push_back(gs.guest);
        adj[gs.guest].push_back(o);
      }
    }
  }
  auto& q = scratch->bfs_queue;
  q.clear();
  (*in_cluster)[owner] = true;
  q.push_back(owner);
  for (size_t head = 0; head < q.size(); ++head) {
    const int u = q[head];
    for (const int v : adj[u]) {
      if (!(*in_cluster)[v]) {
        (*in_cluster)[v] = true;
        q.push_back(v);
      }
    }
  }
  return static_cast<int>(q.size());
}

inline bool SearchWaterfill(const std::vector<int64_t>& totals, const std::vector<int64_t>& init_loads,
                            const std::vector<int64_t>& nodes,
                            const std::vector<std::vector<int64_t>>& counts, int budget, int max_slots,
                            double multiplier, const PrefixScore& score, bool compare_slots,
                            const PhasePrices& phases, PrefixSelection* selection, int* max_width) {
  const int ranks = static_cast<int>(init_loads.size());
  const int experts = static_cast<int>(totals.size());
  const int home = experts / ranks;
  if (budget <= 0 || ranks <= 1) return true;
  std::vector<int64_t> loads = init_loads;
  int64_t total = 0;
  for (const auto l : loads) total += l;
  const int64_t mean = (total + ranks - 1) / ranks;
  std::vector<int64_t> owner_share = totals;
  std::vector<std::vector<GuestShare>> guest_shares(experts);
  std::vector<int> active_experts;
  std::vector<int> occupied(ranks);
  std::vector<std::vector<bool>> has_guest(ranks, std::vector<bool>(experts));
  std::vector<double> sent(ranks), received(ranks);
  double max_sent = 0., max_received = 0.;
  std::vector<bool> in_cluster(ranks);
  std::vector<int64_t> expert_peak_w(home);
  std::vector<int> donors;
  donors.reserve(ranks);
  WaterfillScratch scratch(ranks);
  const int max_steps = ranks * budget;

  for (int step = 0; step < max_steps; ++step) {
    const int64_t cur_peak = *std::max_element(loads.begin(), loads.end());
    if (cur_peak <= mean) break;
    donors.clear();
    for (int r = 0; r < ranks; ++r) {
      if (init_loads[r] > mean && loads[r] >= cur_peak - 1 && occupied[r] == 0) donors.push_back(r);
    }
    std::sort(donors.begin(), donors.end(), [&](int a, int b) {
      return loads[a] != loads[b] ? loads[a] > loads[b] : a < b;
    });
    const size_t pure_count = donors.size();
    for (int r = 0; r < ranks; ++r) {
      if (init_loads[r] > mean && loads[r] > mean &&
          !(loads[r] >= cur_peak - 1 && occupied[r] == 0)) {
        donors.push_back(r);
      }
    }
    std::sort(donors.begin() + pure_count, donors.end(), [&](int a, int b) {
      return loads[a] != loads[b] ? loads[a] > loads[b] : a < b;
    });

    const double cur_tr = TransferCost(max_sent, max_received, phases);
    using Key = std::tuple<double, double, int64_t, bool, int64_t, int, int>;
    Key best_key{};
    int best_owner = -1, best_guest = -1, best_expert = -1;
    double best_charge = 0., best_ns = 0., best_nr = 0.;

    for (const int owner : donors) {
      const int m = PeakCluster(owner, ranks, home, loads, active_experts, guest_shares, &in_cluster, &scratch);
      const int64_t lo = loads[owner];
      for (int offset = 0; offset < home; ++offset) {
        const int e = owner * home + offset;
        int64_t w_pk = owner_share[e];
        for (const auto& gs : guest_shares[e]) {
          if (in_cluster[gs.guest]) w_pk += gs.share;
        }
        expert_peak_w[offset] = w_pk;
      }
      for (int guest = 0; guest < ranks; ++guest) {
        if (guest == owner || occupied[guest] >= budget || in_cluster[guest]) continue;
        const int64_t lg = loads[guest];
        if (lg >= lo - 1) continue;
        const double charge = nodes[owner] == nodes[guest] ? 1.0 : multiplier;
        const double ns = std::max(max_sent, sent[owner] + charge);
        const double nr = std::max(max_received, received[guest] + charge);
        const double delta_tr = TransferCost(ns, nr, phases) - cur_tr;
        if (!std::isfinite(delta_tr)) return false;
        const double eq_drop = static_cast<double>(lo - lg) / static_cast<double>(m + 1);
        const int64_t deq = (static_cast<int64_t>(m) * (lo - lg)) / (m + 1);
        if (deq <= 0) continue;
        const double max_relief = eq_drop * score.compute;
        if (best_guest >= 0 && max_relief - delta_tr < std::get<0>(best_key)) continue;
        for (int offset = 0; offset < home; ++offset) {
          const int64_t w_pk = expert_peak_w[offset];
          const int e = owner * home + offset;
          if (w_pk <= 0 || has_guest[guest][e]) continue;
          const int64_t moved = std::min(deq, w_pk);
          const double relief =
              std::min(static_cast<double>(w_pk) / static_cast<double>(m), eq_drop) * score.compute;
          const int64_t local_tok = std::min(moved, counts[guest][e]);
          const Key key(relief - delta_tr, -charge, local_tok, moved == w_pk, -lg, -guest, -e);
          if (best_guest < 0 || key > best_key) {
            best_key = key;
            best_owner = owner;
            best_guest = guest;
            best_expert = e;
            best_charge = charge;
            best_ns = ns;
            best_nr = nr;
          }
        }
      }
      if (best_guest >= 0) break;
    }
    if (best_guest < 0) break;

    if (guest_shares[best_expert].empty()) active_experts.push_back(best_expert);
    guest_shares[best_expert].push_back({best_guest, 0});
    has_guest[best_guest][best_expert] = true;
    ++occupied[best_guest];
    sent[best_owner] += best_charge;
    received[best_guest] += best_charge;
    max_sent = best_ns;
    max_received = best_nr;
    if (compare_slots && occupied[best_guest] > *max_width) {
      *max_width = std::min(max_slots, std::max(1, *max_width * 2));
    }

    RebalanceActiveExperts(active_experts, home, totals, &loads, &owner_share, &guest_shares, &scratch);
    const int64_t after_peak = *std::max_element(loads.begin(), loads.end());
    selection->best_seen = std::min(selection->best_seen, after_peak);
    if (score.capacity >= 0 && after_peak > score.capacity) continue;

    auto& act_sent = scratch.act_sent;
    auto& act_recd = scratch.act_recd;
    auto& act_occ = scratch.act_occ;
    std::fill(act_sent.begin(), act_sent.end(), 0.);
    std::fill(act_recd.begin(), act_recd.end(), 0.);
    std::fill(act_occ.begin(), act_occ.end(), 0);
    double act_we = 0.;
    size_t act_edges = 0;
    for (const int e : active_experts) {
      const int o = e / home;
      for (const auto& gs : guest_shares[e]) {
        if (gs.share <= 0) continue;
        const double ch = nodes[o] == nodes[gs.guest] ? 1.0 : multiplier;
        act_sent[o] += ch;
        act_recd[gs.guest] += ch;
        ++act_occ[gs.guest];
        act_we += ch;
        ++act_edges;
      }
    }
    if (act_edges == 0) continue;
    const double act_max_sent = *std::max_element(act_sent.begin(), act_sent.end());
    const double act_max_recd = *std::max_element(act_recd.begin(), act_recd.end());
    const int act_width = compare_slots
        ? CompactWidth(*std::max_element(act_occ.begin(), act_occ.end()), max_slots)
        : 0;
    const double delta = (after_peak - selection->peak) * score.compute + score.setup +
        TransferCost(act_max_sent, act_max_recd, phases);
    if (!std::isfinite(delta) || !std::isfinite(act_we)) return false;
    const PrefixKey key(delta, act_width, act_we, act_edges, after_peak);
    if (!selection->has_best || key < selection->best) {
      selection->best = key;
      selection->has_best = true;
      selection->moves.clear();
      selection->moves.reserve(act_edges);
      for (const int e : active_experts) {
        const int o = e / home;
        int64_t cursor = totals[e];
        for (const auto& gs : guest_shares[e]) {
          if (gs.share <= 0) continue;
          const double ch = nodes[o] == nodes[gs.guest] ? 1.0 : multiplier;
          selection->moves.push_back(
              {o, gs.guest, e, cursor - gs.share, cursor, after_peak, act_max_sent, act_max_recd, ch});
          cursor -= gs.share;
        }
      }
    }
  }
  return true;
}
}  // namespace ReplicaHost
