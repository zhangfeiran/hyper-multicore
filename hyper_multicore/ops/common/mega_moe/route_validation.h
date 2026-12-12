// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include "kernel_operator.h"

namespace hyper_multicore::moe_route {
// Exact routing performs its validation on the host summary.
struct ExactRouteValidation {
    __aicore__ inline int32_t Source(AscendC::LocalTensor<int32_t>, int64_t) const { return 0; }
    __aicore__ inline void Count(int32_t, int32_t) const {}
    __aicore__ inline void SourceTotal(int64_t, int32_t) const {}
    __aicore__ inline void DestinationTotal(int64_t) const {}
};

// The owner blocks validate the gathered header and all rows before expert
// execution on the same stream. No host size estimate can authorize an overflow.
struct BoundedRouteValidation {
    static constexpr int32_t optional_edge = 1 << 13;
    static constexpr int32_t balanced_share = 1 << 14;
    static constexpr int32_t second_edge = 1 << 15;

    int32_t max_source_tokens;
    int32_t max_receive_rows;
    int32_t top_k;

    __aicore__ inline int32_t Source(AscendC::LocalTensor<int32_t> wire, int64_t base) const {
        constexpr int32_t participation_mask = 0x1f | (1 << 8) | balanced_share | optional_edge | second_edge;
        const int32_t flags = wire.GetValue(base + 2);
        const int32_t tokens = wire.GetValue(base + 1);
        if (wire.GetValue(base) != 0 || tokens < 0 || tokens > max_source_tokens ||
            (flags & ~participation_mask) != 0 || flags != wire.GetValue(2) ||
            ((flags & optional_edge) && !(flags & balanced_share)) ||
            ((flags & second_edge) && !(flags & optional_edge))) {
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
    __aicore__ inline void DestinationTotal(int64_t rows) const {
        if (rows > max_receive_rows) AscendC::Trap();
    }
};
}  // namespace hyper_multicore::moe_route
