// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Bind expert transfers to the same SHMEM library used by MegaMoE.
#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "shmem.h"   // NOLINT(build/include_subdir)
#include "csrc/a3_plan.h"
#include "csrc/launch.h"

static void check_runtime(int64_t rank, int64_t ranks) {
    TORCH_CHECK(rank == aclshmem_my_pe(), "expert-transfer rank differs from active MegaMoE SHMEM PE");
    TORCH_CHECK(ranks == aclshmem_n_pes(), "expert-transfer world differs from active MegaMoE SHMEM root");
}

static void prefetch(torch::Tensor home, torch::Tensor slots, torch::Tensor copies,
                     int64_t rank, int64_t ranks, int64_t blocks, bool publish, bool finish) {
    check_runtime(rank, ranks);
    TORCH_CHECK(home.is_contiguous() && slots.is_contiguous() && copies.is_contiguous(),
                "expert transfer requires contiguous tensors");
    TORCH_CHECK(home.scalar_type() == at::kBFloat16 && slots.scalar_type() == at::kBFloat16,
                "prefetch weights must be BF16");
    TORCH_CHECK(copies.scalar_type() == at::kInt && copies.dim() == 1,
                "prefetch copies must be INT32 slots");
    TORCH_CHECK(home.dim() == 3 && slots.dim() == 3 && home.size(0) % 2 == 0
                    && home.size(0) / 2 >= slots.size(0),
                "prefetch home/slot geometry changed");
    TORCH_CHECK(home.size(1) == slots.size(1) && home.size(2) == slots.size(2)
                    && copies.numel() == slots.size(0),
                "prefetch projection shape changed");
    // Match prefetch_weight_kernel's reserved SHMEM region and double-buffer
    // geometry. Keep this guard on the host so unsupported shapes fail before
    // the kernel's collective barriers, rather than silently skipping a copy.
    constexpr int64_t ub_limit_bytes = 188 * 1024;
    constexpr int64_t scratch_offset = 64;
    constexpr int64_t alignment = 32;
    constexpr int64_t buffers = 2;
    const int64_t slot_count = slots.size(0);
    TORCH_CHECK(slot_count > 0 && slot_count <= (ub_limit_bytes - scratch_offset) / (2 * sizeof(int32_t)),
                "HotReplica prefetch UB budget cannot hold the expert copy table");
    const int64_t table_end = scratch_offset + 2 * slot_count * sizeof(int32_t);
    const int64_t data_offset = (table_end + alignment - 1) / alignment * alignment;
    const int64_t remaining_bytes = ub_limit_bytes - data_offset;
    TORCH_CHECK(remaining_bytes > 0, "HotReplica prefetch UB budget has no staging space");
    const int64_t buffer_bytes = remaining_bytes / buffers / alignment * alignment;
    TORCH_CHECK(home.size(1) > 0 && home.size(2) > 0,
                "HotReplica prefetch projection dimensions must be positive");
    TORCH_CHECK(buffer_bytes / home.element_size() / home.size(2) > 0,
                "HotReplica prefetch UB budget cannot hold one BF16 projection row: width=", home.size(2),
                ", buffer_bytes=", buffer_bytes);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    // OpCommand may execute after this binding returns; own the tensor handles.
    auto run = [=]() -> int {
        // The device kernel publishes home writes and completes all peer reads.
        return hmc_hot_replica_prefetch_weight_kernel_do(stream, static_cast<uint8_t*>(home.data_ptr()),
            static_cast<uint8_t*>(slots.data_ptr()), static_cast<uint8_t*>(copies.data_ptr()),
            ranks*(home.size(0)/2), home.size(1), home.size(2), slots.size(0), blocks, publish, finish);
    };
    at_npu::native::OpCommand::RunOpApi("HyperMulticoreHotReplicaPrefetch", run);
}

static std::tuple<at::Tensor, at::Tensor, at::Tensor> ordered_route(
    const at::Tensor& ids, int64_t experts, int64_t mask) {
    TORCH_CHECK(ids.device().type() == c10::DeviceType::PrivateUse1 && ids.dim() == 2 &&
                (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) &&
                experts >= 1 && experts <= 512 && ids.size(1) >= 1 && ids.size(1) <= 8 &&
                ids.size(1) <= experts && ids.size(0) > 0 && ids.size(0) <= 16384 &&
                mask >= 0 && mask <= INT32_MAX, "Invalid ordered replica route");
    c10::DeviceGuard guard(ids.device());
    auto source = ids.contiguous();
    const auto options = ids.options().dtype(at::kInt);
    // 32 blocks, one invalid-ID sentinel and an eight-element DMA alignment.
    auto partials = at::empty({32, (experts + 8) / 8 * 8}, options);
    auto payload = at::empty({experts + 3}, options);
    auto inverse = at::empty({ids.numel()}, options);
    auto order = at::empty({ids.numel()}, options);
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto handle = stream.stream(false);
    c10_npu::NPUCachingAllocator::recordStream(source.storage().data_ptr(), stream);
    auto run = [=]() -> int {
        return launch_a3_ordered_replica_route_v2(
            handle, source.data_ptr(), partials.data_ptr(), payload.data_ptr(), inverse.data_ptr(),
            order.data_ptr(), source.size(0), mask, source.element_size(), experts, source.size(1));
    };
    at_npu::native::OpCommand::RunOpApi("HmcA3OrderedReplicaRoute", run);
    return {payload, inverse, order};
}

// A destination-major allocation belongs to one invocation. Its status and
// quota rows may be inspected by tests or consumed on the device.
static at::Tensor plan_quotas(const at::Tensor& wire, int cores, int setup, bool training,
                              int budget, int limit, bool serial) {
    constexpr int ranks = A3Plan::kRanks;
    TORCH_CHECK(wire.device().type() == c10::DeviceType::PrivateUse1 && wire.dim() == 2 &&
                wire.scalar_type() == at::kInt && wire.is_contiguous() && wire.size(0) == ranks &&
                (wire.size(1) == 99 || wire.size(1) == 131), "Expected an EP16 E96/E128 NPU int32 count wire");
    const int experts = wire.size(1) - 3;
    TORCH_CHECK((cores == 20 || cores == 24) && setup >= 0 && budget >= 0 && budget <= experts / ranks &&
                limit >= -1, "Invalid A3 planner geometry or budget");
    c10::DeviceGuard guard(wire.device());
    auto candidates = at::empty({A3Plan::kCandidates, A3Plan::kCandidateWords}, wire.options());
    auto rows = at::empty({ranks, A3Plan::kRowWords}, wire.options());
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto handle = stream.stream(false);
    c10_npu::NPUCachingAllocator::recordStream(wire.storage().data_ptr(), stream);
    auto run = [=]() -> int {
        return launch_a3_replica_plan(handle, wire.data_ptr(), candidates.data_ptr(), rows.data_ptr(),
                                      experts, cores, setup, training, budget, limit, serial);
    };
    at_npu::native::OpCommand::RunOpApi("HmcA3ReplicaQuotas", run);
    return rows;
}

#include "csrc/a3_execution_bridge.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("replica_route", &A3Execution::Render);
    module.def("replica_bands", &A3Execution::Bands);
    module.def("replica_bases", &A3Execution::PeerBases);
    module.def("publish_weights", &A3Execution::Publish);
    module.def("require_replay", &A3Execution::RequireReplay);
    module.def("plan_quotas", &plan_quotas);
    module.def("ordered_route", &ordered_route);
    module.def("prefetch", &prefetch, pybind11::arg("home"), pybind11::arg("slots"),
               pybind11::arg("copies"), pybind11::arg("rank"), pybind11::arg("ranks"),
               pybind11::arg("blocks"),
               pybind11::arg("publish") = true, pybind11::arg("finish") = true);
    module.def("runtime_state", []() { return std::vector<int>{aclshmem_my_pe(), aclshmem_n_pes()}; });
}
