// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "kernel_operator.h"

namespace hyper_multicore::moe_route {
// Both the planner and the final physical wire enforce the live group mean.
// The unpadded reservation is an independent upper bound. The host limits
// the group row count and the percentage to INT32, so their product fits.
__aicore__ inline int32_t ReplicaReceiveLimit(int64_t rows, int32_t peers, int32_t percent, int32_t reserved) {
    if (percent == 0) return reserved;
    const int64_t divisor = 100LL * peers;
    const auto limit = (rows * percent + divisor - 1) / divisor;
    return limit < reserved ? static_cast<int32_t>(limit) : reserved;
}

// Exact routing performs its validation on the host summary.
struct ExactReplicaRouteValidation {
    __aicore__ inline int32_t Source(AscendC::LocalTensor<int32_t>, int64_t) const { return 0; }
    __aicore__ inline void Count(int32_t, int32_t) const {}
    __aicore__ inline void SourceTotal(int64_t, int32_t) const {}
    __aicore__ inline void CheckDestination(int64_t, AscendC::LocalTensor<int32_t>, int32_t, int32_t) const {}
};

// The owner blocks validate the gathered header and all rows before expert
// execution on the same stream. No host size estimate can authorize an overflow.
struct ReplicaRouteValidation {
    static constexpr int32_t prefer_whole = 1 << 12;
    static constexpr int32_t optional_edge = 1 << 13;
    static constexpr int32_t balanced_share = 1 << 14;
    static constexpr int32_t second_edge = 1 << 15;
    static constexpr int32_t volume_shift = 16;
    static constexpr int32_t volume_mask = 15 << volume_shift;
    static constexpr int32_t policy_shift = 20;
    static constexpr int32_t policy_mask = 1023 << policy_shift;
    static constexpr int32_t multi_owner = 1 << 30;
    static constexpr int32_t mapped_peers = 1 << policy_shift;
    static constexpr int32_t second_guest = 2 << policy_shift;
    static constexpr int32_t soft_target = 4 << policy_shift;
    static constexpr int32_t limit_training = 8 << policy_shift;
    static constexpr int32_t one_expert = 16 << policy_shift;
    static constexpr int32_t forward_only = 32 << policy_shift;
    static constexpr int32_t logical_source = 64 << policy_shift;
    static constexpr int32_t slot_window = 128 << policy_shift;
    static constexpr int32_t parallel_search = 256 << policy_shift;
    static constexpr int32_t local_empty_dispatch = 512 << policy_shift;

    // The four-bit parameter is a row price only for parallel bound search.
    // Ordered fill can adjust cuts, then lay out rows across or within slots.
    __aicore__ static inline bool ExchangeGuests(int32_t flags) {
        return !(flags & parallel_search) && (flags & volume_mask) == (12 << volume_shift);
    }
    __aicore__ static inline bool LocalSources(int32_t flags) {
        const int32_t layout = (flags & volume_mask) >> volume_shift;
        return !(flags & parallel_search) && (layout == 8 || layout == 10 || ExchangeGuests(flags));
    }
    __aicore__ static inline bool GuestBands(int32_t flags) {
        return LocalSources(flags) || (!(flags & parallel_search) && (flags & (1 << volume_shift)));
    }
    __aicore__ static inline bool BalanceLinks(int32_t flags) {
        return !(flags & parallel_search) && (flags & volume_mask) == (13 << volume_shift);
    }
    __aicore__ static inline bool PrefixRecenter(int32_t flags) {
        const int32_t layout = (flags & volume_mask) >> volume_shift;
        return !(flags & parallel_search) && (layout == 9 || layout == 10 || ExchangeGuests(flags));
    }
    __aicore__ static inline bool HomePrefix(int32_t flags) {
        return LocalSources(flags) || PrefixRecenter(flags) || BalanceLinks(flags) ||
            (!(flags & parallel_search) && (flags & volume_mask) == (15 << volume_shift));
    }
    __aicore__ static inline bool SpreadSources(int32_t flags) {
        return HomePrefix(flags) || (!(flags & parallel_search) && (flags & (2 << volume_shift)));
    }
    __aicore__ static inline bool Recenter(int32_t flags) {
        return PrefixRecenter(flags) ||
            (!(flags & parallel_search) && (flags & (4 << volume_shift)) && !HomePrefix(flags));
    }
    __aicore__ static inline bool DomainSpread(int32_t flags) {
        return !(flags & parallel_search) && (flags & volume_mask) == (11 << volume_shift);
    }

    int32_t max_source_tokens;
    int32_t max_receive_rows;
    int32_t top_k;
    int32_t receive_percent;

    __aicore__ inline int32_t Source(AscendC::LocalTensor<int32_t> wire, int64_t base, bool logical = false) const {
        constexpr int32_t participation_mask = 0x1f | (1 << 8) | balanced_share | optional_edge |
                                                second_edge | volume_mask | policy_mask | multi_owner | prefer_whole;
        const int32_t flags = wire.GetValue(base + 2);
        const bool multi = flags & multi_owner;
        const bool ordered = multi && (flags & logical_source);
        const int32_t argument = (flags & policy_mask) & ~(ordered ? logical_source : 0);
        const int32_t cuts = mapped_peers | second_guest;
        const int32_t elastic = cuts | soft_target;
        const bool valid_multi = (flags & prefer_whole) ? argument == mapped_peers :
            (argument == cuts || argument == elastic || argument == (elastic | limit_training) ||
             argument == (elastic | one_expert) || argument == (elastic | one_expert | forward_only) ||
             argument == (elastic | one_expert | slot_window) ||
             (ordered && argument == (elastic | one_expert | parallel_search)) ||
             (ordered && argument == (elastic | one_expert | local_empty_dispatch)));
        const int32_t tokens = wire.GetValue(base + 1);
        if (wire.GetValue(base) != 0 || tokens < 0 || tokens > max_source_tokens ||
            (flags & ~participation_mask) != 0 || flags != wire.GetValue(2) ||
            ordered != logical || (ordered && !(argument & second_guest)) ||
            ((flags & volume_mask) && !(argument & parallel_search) &&
             !(ordered && ((flags & volume_mask) <= (7 << volume_shift) ||
                           ((DomainSpread(flags) || HomePrefix(flags)) && !(argument & local_empty_dispatch))) &&
               (argument & ~local_empty_dispatch) == (elastic | one_expert))) ||
            ((flags & optional_edge) && !(flags & balanced_share)) ||
            ((flags & second_edge) && !(flags & optional_edge)) ||
            ((flags & prefer_whole) && !multi) ||
            (argument && !(multi && valid_multi)) ||
            (multi && !(flags & second_edge))) {
            AscendC::Trap();
        }
        return tokens;
    }
    __aicore__ inline void Count(int32_t rows, int32_t tokens) const {
        if (rows < 0 || rows > tokens) AscendC::Trap();
    }
    __aicore__ inline void SourceTotal(int64_t rows, int32_t tokens) const {
        if (rows != static_cast<int64_t>(tokens) * top_k) AscendC::Trap();
    }
    __aicore__ inline int32_t ReceiveLimit(AscendC::LocalTensor<int32_t> tokens, int32_t peers,
                                           int32_t stride) const {
        if (receive_percent == 0) return max_receive_rows;
        int64_t total = 0;
        for (int32_t i = 0; i < peers; ++i) {
            const int32_t n = tokens.GetValue(i * stride);
            if (n < 0 || n > max_source_tokens) AscendC::Trap();
            total += n;
        }
        return ReplicaReceiveLimit(total * top_k, peers, receive_percent, max_receive_rows);
    }
    __aicore__ inline void CheckDestination(int64_t rows, AscendC::LocalTensor<int32_t> wire,
                                           int32_t peers, int32_t stride) const {
        if (rows > ReceiveLimit(wire[1], peers, stride)) AscendC::Trap();
    }
};
}  // namespace hyper_multicore::moe_route
