// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "contracts/mx_row_wave.h"

namespace hyper_multicore::moe_route {
// Preserve source order and split at most one sender per home. For each
// nonempty half the first/last sender contributes the missing zero-length
// credits, so every nonempty send must finish before the counter reaches P.
// Only the local task posts the credits of an entirely empty half.
template <typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void HomePrefixRow(Tensor counts, Tensor parts, int32_t peers, int32_t pitch,
                          int32_t slot, int32_t rank, int32_t peer, int32_t rows) {
    const int32_t cut = static_cast<int32_t>(MulticoreMx::MxRowWaveCut(rows));
    int32_t cursor = 0, left = 0, right = 0, start = 0;
    for (int32_t s = 0; s < peers; ++s) {
        const int32_t n = counts.GetValue(s * pitch + slot);
        if (s == rank) start = cursor;
        left += n && cursor < cut;
        cursor += n;
        right += n && cursor > cut;
    }
    const int32_t size = counts.GetValue(rank * pitch + slot);
    const int32_t first = start >= cut ? 0 : (start + size <= cut ? size : cut - start);
    const int32_t a = first ? 1 + (start == 0 ? peers - left : 0) : (!cut && rank == peer ? peers : 0);
    const int32_t b = size > first ? 1 + (start + size == rows ? peers - right : 0) :
                                     (cut == rows && rank == peer ? peers : 0);
    parts.SetValue(2 * slot, first);
    parts.SetValue(2 * slot + 1, a | (b << 16));
}

// One 32-byte record per source. The two logical offsets are relative to
// the sender's original interval. Physical offsets are absolute row indices.
// Split each interval at most once. Two sources sharing a K64 group must
// send that entire group in the same wave, in the original order.
template <typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void SplitK64Intervals(Tensor counts, Tensor bands, int32_t peers, int32_t pitch,
                              int32_t slot, int32_t start, int32_t rows, int32_t cut, bool spread) {
    int32_t cursor = rows, base = 0, slack = 0;
    bool early = false;
    // Keep the final partial group at the end. Each eligible interval
    // changes wave once, so only complete groups may move between waves.
    for (int32_t s = peers - 1; s >= 0; --s) {
        const int32_t n = counts.GetValue(s * pitch + slot);
        const int32_t hi = cursor;
        cursor -= n;
        const int64_t left = (static_cast<int64_t>(cursor) + 63) / 64 * 64;
        const int32_t right = hi / 64 * 64;
        const bool toggle = n > 0 && left <= right;
        const int32_t fixed = toggle ? (early ? hi - right : static_cast<int32_t>(left) - cursor) : (early ? n : 0);
        const int32_t movable = toggle ? right - static_cast<int32_t>(left) : 0;
        bands.SetValue(8 * s, fixed);
        bands.SetValue(8 * s + 1, movable / 64);
        bands.SetValue(8 * s + 2, static_cast<int32_t>(toggle && early));
        base += fixed;
        slack += movable;
        if (toggle) early = !early;
    }
    const bool mix = spread && base <= cut && cut <= base + slack;
    const int32_t width = slack ? slack / 64 : 1;
    const int32_t target = (cut - base) / 64;
    int32_t a = start, b = start + cut, assigned = 0, seen = 0;
    for (int32_t s = 0; s < peers; ++s) {
        const int32_t n = counts.GetValue(s * pitch + slot);
        const int32_t i = 8 * s;
        int32_t first = cut <= cursor ? 0 : (cut - cursor < n ? cut - cursor : n);
        const bool reverse = mix && bands.GetValue(i + 2);
        if (mix) {
            seen += bands.GetValue(i + 1);
            const int32_t upto = static_cast<int32_t>((static_cast<int64_t>(seen) * target + width / 2) / width);
            first = bands.GetValue(i) + (upto - assigned) * 64;
            assigned = upto;
        }
        bands.SetValue(i, reverse ? n - first : 0);
        bands.SetValue(i + 1, reverse ? 0 : first);
        bands.SetValue(i + 2, a);
        bands.SetValue(i + 3, b);
        bands.SetValue(i + 4, first);
        bands.SetValue(i + 5, n - first);
        bands.SetValue(i + 6, 0);
        bands.SetValue(i + 7, 0);
        cursor += n;
        a += first;
        b += n - first;
    }
}

template <typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void GuestBandRows(Tensor counts, Tensor bands, int32_t peers, int32_t pitch,
                          int32_t slot, int32_t start, int32_t rows) {
    SplitK64Intervals(counts, bands, peers, pitch, slot, start, rows,
                      static_cast<int32_t>(MulticoreMx::MxRowWaveCut(rows)), rows >= 4096);
}

// Recursively partition the source intervals. Keep the original owner and
// guest totals. Each source sends at most one contiguous run to each slot.
// The output is private to the logical-offset path (one record per source).
template <typename Tensor>
#ifdef __NPU_ARCH__
__aicore__
#endif
inline void SpreadReplicaRows(Tensor counts, Tensor parts, Tensor guests, int32_t peers,
                              int32_t rows, int32_t lower, int32_t upper) {
    SplitK64Intervals(counts, parts, peers, 8, 0, 0, rows, lower, true);
    if (upper < rows) {
        SplitK64Intervals(parts, guests, peers, 8, 5, 0, rows - lower, upper - lower, true);
    }
    for (int32_t s = 0; s < peers; ++s) {
        const int32_t i = 8 * s;
        const int32_t owner_last = parts.GetValue(i) > 0;
        const int32_t swap_guests = upper < rows && guests.GetValue(i) > 0;
        parts.SetValue(i, parts.GetValue(i + 4));
        parts.SetValue(i + 1, upper < rows ? guests.GetValue(i + 4) : parts.GetValue(i + 5));
        parts.SetValue(i + 2, owner_last);
        parts.SetValue(i + 3, swap_guests);
    }
}
}  // namespace hyper_multicore::moe_route
