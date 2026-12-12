// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include "prefix_search.h"

namespace ReplicaHost {

// A3 Push uses the same stable physical columns as planner/_dispatch.py.
// Only the selected prefix reaches this builder. No planner score is changed.
struct PushLayout {
  int ranks, home, guest, width, columns;
  std::vector<int32_t> logical, counts, loads, slots;
  std::vector<int32_t> mapping;
  std::vector<uint8_t> metadata;
  bool all_active = true;

  PushLayout(int ranks, int home, int guest)
      : ranks(ranks), home(home), guest(guest), width(home + guest), columns(ranks * width),
        logical(columns, -1), counts(ranks * columns), loads(ranks), slots(columns) {}

  // One expert can appear at most once per destination. Fill the intersection
  // with the source rank, then its node, before consuming ordered remainders.
  void Assign(int expert, std::vector<int32_t>& pending, std::vector<int32_t>& remaining,
              const std::vector<int64_t>& nodes, std::vector<int>& physical) {
    const int owner = expert / home;
    bool split = false;
    for (int dest = 0; dest < ranks; ++dest) {
      int slot = dest * width + expert % home;
      if (dest != owner) {
        if (!remaining[dest]) continue;
        split = true;
        slot = physical[dest]++;
      }
      logical[slot] = expert;
      slots[slot] = remaining[dest];
      loads[dest] += remaining[dest];
      const int local = std::min(remaining[dest], pending[dest]);
      counts[dest * columns + slot] = local;
      remaining[dest] -= local;
      pending[dest] -= local;
    }
    if (!split) {
      for (int source = 0; source < ranks; ++source) {
        counts[source * columns + owner * width + expert % home] += pending[source];
      }
      return;
    }
    for (int pass = 0; pass < 2; ++pass) {
      for (int source = 0; source < ranks; ++source) {
        for (int dest = 0; dest < ranks && pending[source]; ++dest) {
          if (!remaining[dest] || (!pass && nodes[source] != nodes[dest])) continue;
          const int slot = dest == owner ? owner * width + expert % home : physical[dest] - 1;
          const int n = std::min(remaining[dest], pending[source]);
          counts[source * columns + slot] += n;
          pending[source] -= n;
          remaining[dest] -= n;
        }
      }
    }
  }

  void Distribute(const std::vector<std::vector<int64_t>>& matrix, const std::vector<int64_t>& nodes,
                  const std::vector<int64_t>& totals, const std::vector<PrefixMove>& moves) {
    std::vector<int32_t> quotas(totals.size() * ranks);
    for (int e = 0; e < static_cast<int>(totals.size()); ++e) quotas[e * ranks + e / home] = totals[e];
    for (const auto& m : moves) {
      const auto rows = m.last - m.first;
      quotas[m.expert * ranks + m.owner] -= rows;
      quotas[m.expert * ranks + m.guest] += rows;
    }
    std::vector<int> physical(ranks);
    for (int d = 0; d < ranks; ++d) physical[d] = d * width + home;
    std::vector<int32_t> pending(ranks), remaining(ranks);
    for (int e = 0; e < static_cast<int>(totals.size()); ++e) {
      for (int s = 0; s < ranks; ++s) pending[s] = matrix[s][e];
      std::copy_n(quotas.data() + e * ranks, ranks, remaining.data());
      Assign(e, pending, remaining, nodes, physical);
    }
  }

  // Equal logical IDs are ordered by physical column. Count each segment
  // once and evaluate both maps without sorting any token IDs on the Host.
  void MakeMapping(const std::vector<int64_t>& source, int rank, bool indexed) {
    std::vector<int32_t> cursor(source.size());
    const int rows = std::accumulate(source.begin(), source.end(), 0);
    std::exclusive_scan(source.begin(), source.end(), cursor.begin(), int32_t{0});
    mapping.resize(indexed ? 2 * rows : rows);
    int offset = 0;
    for (int slot = 0; slot < columns; ++slot) {
      const int n = counts[rank * columns + slot];
      if (!n) continue;
      int& start = cursor[logical[slot]];
      if (indexed) {
        std::iota(mapping.begin() + start, mapping.begin() + start + n, offset);
        std::iota(mapping.begin() + rows + offset, mapping.begin() + rows + offset + n, start);
      } else {
        std::fill_n(mapping.begin() + start, n, slot);
      }
      start += n;
      offset += n;
    }
  }

  template <class T>
  void Append(const std::vector<T>& values, int alignment) {
    const size_t start = metadata.size(), bytes = values.size() * sizeof(T);
    metadata.resize((start + bytes + alignment - 1) / alignment * alignment);
    std::memcpy(metadata.data() + start, values.data(), bytes);
  }

  // Match route._pack_host_route byte for byte. The large row mapping stays
  // in separate storage so saving metadata for backward cannot retain it.
  bool Pack(int rank, int hidden, int alignment) {
    std::vector<int64_t> source(ranks), target(ranks), groups(width);
    std::vector<std::vector<int64_t>> offsets(4, std::vector<int64_t>(columns));
    std::vector<std::vector<int32_t>> sizes(2, std::vector<int32_t>(columns));
    for (int slot = 0; slot < columns; ++slot) {
      const int dest = slot / width;
      for (int s = 0; s < ranks; ++s) {
        const int32_t n = counts[s * columns + slot];
        if (n > INT32_MAX / hidden) return false;
        if (s == rank) {
          offsets[0][slot] = source[s];
          offsets[1][slot] = target[dest];
          sizes[0][slot] = n;
        }
        if (dest == rank) {
          const int k = s * width + slot % width;
          offsets[2][k] = target[dest];
          offsets[3][k] = source[s];
          sizes[1][k] = n;
        }
        source[s] += n;
        target[dest] += n;
      }
      if (dest == rank) {
        groups[slot % width] = target[dest];
        all_active &= slots[slot] > 0;
      }
    }
    std::vector<int32_t> guests(ranks * guest);
    for (int r = 0; r < ranks; ++r) {
      std::copy_n(logical.data() + r * width + home, guest, guests.data() + r * guest);
    }
    metadata.reserve((counts.size() + guests.size()) * 4 + 80 * columns + 8 * width + 15 * alignment);
    Append(counts, alignment);
    Append(guests, alignment);
    for (auto& field : offsets) Append(field, alignment);
    Append(groups, alignment);
    for (auto& field : sizes) Append(field, alignment);
    for (auto& field : offsets) {
      for (auto& x : field) x *= hidden;
      Append(field, alignment);
    }
    for (auto& field : sizes) {
      for (auto& x : field) x *= hidden;
      Append(field, alignment);
    }
    return true;
  }
};
}  // namespace ReplicaHost
