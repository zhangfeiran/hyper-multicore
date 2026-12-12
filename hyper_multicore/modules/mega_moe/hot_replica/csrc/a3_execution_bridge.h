// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "./a3_roles.h"
#include "./launch.h"

namespace A3Execution {
using at::Tensor;
using namespace A3Plan;

inline void CheckRuntime(int64_t rank, int64_t ranks) {
    TORCH_CHECK(rank == aclshmem_my_pe(), "expert-transfer rank differs from active MegaMoE SHMEM PE");
    TORCH_CHECK(ranks == aclshmem_n_pes(), "expert-transfer world differs from active MegaMoE SHMEM root");
}

inline void Check(const Tensor &t, at::ScalarType dtype, at::IntArrayRef shape, at::Device device) {
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1 && t.device() == device &&
                t.scalar_type() == dtype && t.is_contiguous() && t.sizes() == shape,
                "Invalid A3 replica operand ", t.sizes(), " ", t.scalar_type(), " ", t.device());
}

inline std::vector<Tensor> Render(Tensor wire, Tensor rows, int rank, int tokens, int source_limit,
                                   int receive_limit, int slots, bool bf16) {
    TORCH_CHECK(wire.dim() == 2 && (wire.size(1) == 99 || wire.size(1) == 131), "Expected E96 or E128");
    const int experts = wire.size(1) - 3, home = experts / kRanks;
    Check(wire, at::kInt, {kRanks, experts + 3}, wire.device());
    Check(rows, at::kInt, {kRanks, kRowWords}, wire.device());
    TORCH_CHECK(rank >= 0 && rank < kRanks && tokens >= 0 && tokens <= INT_MAX / 8 &&
                source_limit >= 1 && source_limit <= 16384 && receive_limit > 0 &&
                slots > 0 && slots <= home, "Invalid A3 route bounds or rank");
    c10::DeviceGuard guard(wire.device());
    auto table = at::empty({kRanks, kRanks * (home + slots)}, wire.options());
    auto sorted = at::empty({tokens * 8}, wire.options());
    auto role = at::empty({kRoleWords}, wire.options());
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto handle = stream.stream(false);
    at_npu::native::OpCommand::RunOpApi("HmcA3ReplicaRoute", [=]() -> int {
        return launch_a3_route_layout(handle, wire.data_ptr(), rows.data_ptr(), table.data_ptr(),
                                      sorted.data_ptr(), role.data_ptr(), rank, experts, tokens,
                                      source_limit, receive_limit, slots, bf16);
    });
    return {table, sorted, role};
}

inline Tensor Bands(Tensor role, Tensor headers, bool bf16) {
    Check(role, at::kInt, {kRoleWords}, role.device());
    Check(headers, at::kByte, {2 * kBandHeader * 8}, role.device());
    c10::DeviceGuard guard(role.device());
    auto table = at::empty({kGradientWords * 8}, headers.options());
    const auto handle = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("HmcA3ReplicaBands", [=]() -> int {
        return launch_a3_projection_bands(handle, role.data_ptr(), headers.data_ptr(), table.data_ptr(), bf16);
    });
    return table;
}

inline std::vector<int64_t> PeerBases(Tensor signals, Tensor first, Tensor second, int rank) {
    CheckRuntime(rank, kRanks);
    c10::DeviceGuard guard(signals.device());
    std::vector<int64_t> bases;
    bases.reserve(3 * kRanks);
    for (int peer = 0; peer < kRanks; ++peer) {
        for (const auto &t : {signals, first, second}) {
            TORCH_CHECK(t.device() == signals.device() && t.is_contiguous(), "Invalid A3 symmetric bank");
            auto ptr = aclshmem_ptr(t.data_ptr(), peer);
            TORCH_CHECK(ptr, "Expected direct A3 heap mapping for rank ", peer);
            bases.push_back(reinterpret_cast<int64_t>(ptr));
        }
    }
    return bases;
}

inline void Publish(Tensor role, Tensor bases, Tensor first, Tensor second, int rank, int epoch, int lanes) {
    Check(role, at::kInt, {kRoleWords}, role.device());
    Check(bases, at::kLong, {3 * kRanks}, role.device());
    CheckRuntime(rank, kRanks);
    TORCH_CHECK(epoch > 0 && lanes >= kHome && lanes <= 48, "Invalid A3 publication epoch or AIV count");
    c10::DeviceGuard guard(role.device());
    for (const auto &t : {first, second}) {
        TORCH_CHECK(t.dim() == 3 && t.is_contiguous() && t.device() == role.device() &&
                    t.scalar_type() == at::kBFloat16 && t.data_ptr(), "Expected materialized BF16 expert weights");
    }
    const int64_t home = first.size(0);
    TORCH_CHECK((home == 6 || home == 8) && second.size(0) == home &&
                first.numel() == 2 * second.numel(), "Invalid A3 owner projections");
    const int64_t area = second.numel() / home;
    TORCH_CHECK(area > 0 && area <= INT_MAX / (2 * home) && area % 16 == 0, "Unaligned A3 projections");
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto handle = stream.stream(false);
    // FSDP may resize the unsharded storage before the queued callback.
    // Capture its live addresses now and keep their reuse stream ordered.
    auto *w13 = first.data_ptr();
    auto *w2 = second.data_ptr();
    c10_npu::NPUCachingAllocator::recordStream(first.storage().data_ptr(), stream);
    c10_npu::NPUCachingAllocator::recordStream(second.storage().data_ptr(), stream);
    at_npu::native::OpCommand::RunOpApi("HmcA3PublishWeights", [=]() -> int {
        return launch_a3_publish(handle, role.data_ptr(), bases.data_ptr(), w13, w2, rank, epoch, area, lanes);
    });
}

inline void RequireReplay(Tensor votes, int required) {
    Check(votes, at::kInt, {kRanks}, votes.device());
    c10::DeviceGuard guard(votes.device());
    const auto handle = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApi("HmcA3ReplicaReplay", [=]() -> int {
        return launch_a3_require_replay(handle, votes.data_ptr(), required);
    });
}
}  // namespace A3Execution
