// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#if defined(__GNUC__)
#define ASCEND_HOT_REPLICA_EXPORT __attribute__((visibility("default")))
#else
#define ASCEND_HOT_REPLICA_EXPORT
#endif

extern "C" ASCEND_HOT_REPLICA_EXPORT int hmc_hot_replica_prefetch_weight_kernel_do(
    void* stream, uint8_t* home, uint8_t* slots, uint8_t* copies,
    int64_t experts, int64_t hidden, int64_t projection, int64_t local_slots,
    int64_t blocks, bool publish, bool finish);

extern "C" ASCEND_HOT_REPLICA_EXPORT int launch_a3_ordered_replica_route_v2(
    void* stream, void* ids, void* hist, void* payload, void* inverse, void* sorted,
    int rows, int flags, int input_bytes, int experts, int top_k);

extern "C" ASCEND_HOT_REPLICA_EXPORT int launch_a3_replica_plan(
    void* stream, void* wire, void* plans, void* rows, int experts,
    int cores, int setup, bool training, int budget, int limit, bool serial);

extern "C" ASCEND_HOT_REPLICA_EXPORT int launch_a3_route_layout(
    void* stream, void* wire, void* rows, void* table, void* sorted, void* role,
    int rank, int experts, int tokens, int source_limit, int receive_limit, int slots, bool bf16);

extern "C" ASCEND_HOT_REPLICA_EXPORT int launch_a3_projection_bands(
    void* stream, void* role, void* headers, void* table, bool bf16);

extern "C" ASCEND_HOT_REPLICA_EXPORT int launch_a3_publish(
    void* stream, void* role, void* peers, void* first, void* second,
    int rank, int epoch, int area, int lanes);

extern "C" ASCEND_HOT_REPLICA_EXPORT int launch_a3_require_replay(
    void* stream, void* votes, int required);
