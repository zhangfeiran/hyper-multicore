// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace hyper_multicore::moe_route {
// Each owner and its guests are a disjoint group. Guests have one extra
// slot each and never forward any rows. Their home slots are immutable.
template <typename Tensor>
struct ReplicaCuts {
    Tensor totals, keep;
    Tensor first, next, base, largest;
    int32_t home;

    // For a proposed bound on (row count + longest slot), each guest has
    // an independent upper limit. Give it as many complete groups as fit,
    // leaving at least one group for a second guest. This minimizes every
    // retained prefix simultaneously. Only the first guest may take a tail.
    template <bool write>
#ifdef __NPU_ARCH__
    __aicore__
#endif
    inline bool Fit(int32_t owner, int32_t cap, int64_t bound) {
        int32_t rows = 0, longest = 0;
        for (int32_t e = owner * home; e < (owner + 1) * home; ++e) {
            int32_t n = totals.GetValue(e);
            for (int32_t g = first.GetValue(e); g >= 0; g = next.GetValue(g)) {
                const int32_t fixed = base.GetValue(g);
                const int64_t left = bound - fixed;
                int64_t space = left - largest.GetValue(g);
                if (space > left / 2) space = left / 2;
                if (space > cap - fixed) space = cap - fixed;
                if (space <= 0) return false;
                const int64_t reserve = next.GetValue(g) < 0 ? 0 : 64;
                const int64_t prefix = n > space ? (n - space + 63) / 64 * 64 : 0;
                const int64_t cut = prefix < reserve ? reserve : prefix;
                if (cut >= n) return false;
                n = static_cast<int32_t>(cut);
                if constexpr (write) keep.SetValue(g, n);
            }
            rows += n;
            if (n > longest) longest = n;
        }
        return rows <= cap && int64_t{rows} + longest <= bound;
    }

#ifdef __NPU_ARCH__
    __aicore__
#endif
    inline void Adjust(Tensor copies, int32_t peers) {
        for (int32_t p = 0; p < peers; ++p) {
            int32_t rows = 0, longest = 0;
            for (int32_t e = p * home; e < (p + 1) * home; ++e) {
                const int32_t n = totals.GetValue(e);
                first.SetValue(e, -1);
                rows += n;
                if (n > longest) longest = n;
            }
            base.SetValue(p, rows);
            largest.SetValue(p, longest);
        }
        // Higher prefix first, independent of peer numbering.
        for (int32_t g = 0; g < peers; ++g) {
            const int32_t e = copies.GetValue(g);
            if (e < 0) continue;
            const int32_t prev = first.GetValue(e);
            if (prev < 0 || keep.GetValue(g) > keep.GetValue(prev)) {
                first.SetValue(e, g);
                next.SetValue(g, prev);
            } else {
                next.SetValue(prev, g);
                next.SetValue(g, -1);
            }
        }
        for (int32_t p = 0; p < peers; ++p) {
            int32_t rows = base.GetValue(p), cap = 0;
            for (int32_t e = p * home; e < (p + 1) * home; ++e) {
                int32_t n = totals.GetValue(e);
                for (int32_t g = first.GetValue(e); g >= 0; g = next.GetValue(g)) {
                    const int32_t cut = keep.GetValue(g);
                    const int32_t moved = n - cut;
                    const int32_t load = base.GetValue(g) + moved;
                    if (load > cap) cap = load;
                    rows -= moved;
                    n = cut;
                }
            }
            if (!cap) continue;
            if (rows > cap) cap = rows;
            // The accepted plan witnesses feasibility at twice its peak.
            int64_t lo = 0, hi = 2LL * cap;
            while (lo < hi) {
                const int64_t mid = (lo + hi) / 2;
                if (Fit<false>(p, cap, mid)) hi = mid;
                else lo = mid + 1;
            }
            Fit<true>(p, cap, hi);
        }
    }
};
}  // namespace hyper_multicore::moe_route
