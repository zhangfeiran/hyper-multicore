// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

#include "bounded_route_plan.h"
extern "C" void hmc_bounded_route_with_stride(void *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, uint8_t *, int, int,
                                              int, int, int, int, bool, int);
extern "C" void hmc_bounded_publish(void *, int *, uint64_t *, int *, int *, int, int, int, int, int);
extern "C" void hmc_bounded_gradients(void *, uint8_t *, uint8_t *, uint8_t *, int);
extern "C" void hmc_deferred_w13_gradients(void *, uint8_t *, uint8_t *, uint8_t *, int);
extern "C" void hmc_clear_empty_owners(void *, int *, float *, float *, int);
extern "C" void hmc_prepare_w13(void *, int *, float *, float *, int *, int *, int, int);
extern "C" void hmc_drain_w13(void *, int *, int *);

extern "C" void hmc_require_replay(void *, int *);
extern "C" void hmc_restore_vector_workers(void *, uint8_t *, uint8_t *, uint32_t);

namespace bounded_bridge {
using Tensor = torch::Tensor;
inline uint8_t *bytes(const Tensor &tensor) { return static_cast<uint8_t *>(tensor.data_ptr()); }
inline void check(const Tensor &tensor, at::ScalarType dtype, at::IntArrayRef shape, at::Device device) {
  TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1 && tensor.device() == device &&
                tensor.scalar_type() == dtype && tensor.is_contiguous() && tensor.sizes() == shape,
              "Invalid bounded HotReplica operand: ", tensor.sizes(), " ", tensor.scalar_type(), " ", tensor.device());
}
template <bool NativePartials>
inline std::vector<Tensor> route(Tensor wire, int rank, int tokens, int source_bound, int receive_bound, int cores,
                                 int setup, bool training) {
  check(wire, at::kInt, {16, 131}, wire.device());
  TORCH_CHECK(rank >= 0 && rank < 16 && tokens >= 0 && tokens <= INT_MAX / 8 && source_bound > 0 &&
                source_bound <= 12288 && receive_bound > 0 && receive_bound <= INT_MAX / 4096 &&
                (cores == 20 || cores == 24) && setup > 0,
              "Invalid bounded HotReplica geometry");
  c10::DeviceGuard guard(wire.device());
  auto scratch = at::empty({4, 520}, wire.options());
  auto rows = at::empty({16, 280}, wire.options());
  constexpr int width = bounded_route::home + (NativePartials ? bounded_route::native_guest_slots : bounded_route::home);
  auto table = at::empty({16, 16 * width}, wire.options());
  auto ids = at::empty({tokens * 8}, wire.options());
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("HyperMulticoreBoundedRoute", [=]() -> int {
    hmc_bounded_route_with_stride(stream, bytes(wire), bytes(scratch), bytes(rows), bytes(table), bytes(ids), rank,
                                  tokens, source_bound, receive_bound, cores, setup, training, width);
    return 0;
  });
  return {rows, table, ids};
}
inline std::vector<int64_t> peer_bases(Tensor signals, Tensor first, Tensor second, int rank) {
  check_runtime(rank, 16);
  std::vector<int64_t> addresses;
  for (int peer = 0; peer < 16; ++peer) {
    for (const auto &tensor : {signals, first, second}) {
      auto ptr = aclshmem_ptr(tensor.data_ptr(), peer);
      TORCH_CHECK(ptr != nullptr, "HotReplica requires an EP-local mapped heap on peer ", peer);
      addresses.push_back(reinterpret_cast<int64_t>(ptr));
    }
  }
  return addresses;
}
inline void publish(Tensor rows, Tensor peers, Tensor first, Tensor second, int rank, int epoch) {
  check(rows, at::kInt, {16, 280}, rows.device());
  check(peers, at::kLong, {48}, rows.device());
  check_runtime(rank, 16);
  TORCH_CHECK(epoch > 0, "Invalid replica epoch");
  for (const auto &weight : {first, second}) {
    TORCH_CHECK(weight.device() == rows.device() && weight.scalar_type() == at::kBFloat16 && weight.is_contiguous() &&
                  weight.dim() == 3 && weight.size(0) == 8,
                "Expected eight contiguous BF16 owner matrices");
  }
  constexpr int area = 4096 * 1408;
  TORCH_CHECK(first.numel() == 16 * area && second.numel() == 8 * area, "Invalid replica projection shape");
  c10::DeviceGuard guard(rows.device());
  const auto npu_stream = c10_npu::getCurrentNPUStream();
  const auto stream = npu_stream.stream(false);
  // FSDP can resize the unsharded storage as soon as the caller returns.
  // Snapshot the current allocation and order its reuse after the MTE reads.
  auto *first_data = static_cast<int *>(first.data_ptr());
  auto *second_data = static_cast<int *>(second.data_ptr());
  TORCH_CHECK(first_data && second_data, "Bounded publication requires materialized expert weights");
  c10_npu::NPUCachingAllocator::recordStream(first.storage().data_ptr(), npu_stream);
  c10_npu::NPUCachingAllocator::recordStream(second.storage().data_ptr(), npu_stream);
  at_npu::native::OpCommand::RunOpApi("HyperMulticoreBoundedPublish", [=]() -> int {
    hmc_bounded_publish(stream, rows.data_ptr<int>(), reinterpret_cast<uint64_t *>(peers.data_ptr()), first_data,
                        second_data, rank, epoch, area, area / 2, 8);
    return 0;
  });
}
inline void require_replay(Tensor votes) {
  check(votes, at::kInt, {16}, votes.device());
  c10::DeviceGuard guard(votes.device());
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("HyperMulticoreRequireReplay", [=]() -> int {
    hmc_require_replay(stream, votes.data_ptr<int>());
    return 0;
  });
}
inline void check_bands(const Tensor &rows, const Tensor &first, const Tensor &second, int rank) {
  constexpr int area = 4096 * 1408;
  check(rows, at::kInt, {16, 280}, rows.device());
  check(first, at::kFloat, {8, 2 * area}, rows.device());
  check(second, at::kFloat, {8, area}, rows.device());
  TORCH_CHECK(rank >= 0 && rank < 16, "Invalid owner rank");
}
inline void clear_empty_owners(Tensor rows, Tensor first, Tensor second, int rank) {
  check_bands(rows, first, second, rank);
  c10::DeviceGuard guard(rows.device());
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("HyperMulticoreClearEmptyOwners", [=]() -> int {
    hmc_clear_empty_owners(stream, rows.data_ptr<int>(), first.data_ptr<float>(), second.data_ptr<float>(), rank);
    return 0;
  });
}
inline void check_leases(const Tensor &leases, const Tensor &acks, at::Device device) {
  check(leases, at::kInt, {8, 16}, device);
  check(acks, at::kInt, {2 * 16 * 8 * 16}, device);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(leases.data_ptr()) % 64 == 0 &&
                reinterpret_cast<uintptr_t>(acks.data_ptr()) % 64 == 0, "Expected aligned W13 lease and ACK lines");
}
inline void prepare_w13(Tensor rows, Tensor first, Tensor second, Tensor leases, Tensor acks, int rank, int epoch) {
  check_bands(rows, first, second, rank);
  check_leases(leases, acks, rows.device());
  TORCH_CHECK(epoch > 0, "Invalid W13 lease epoch");
  c10::DeviceGuard guard(rows.device());
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("HyperMulticorePrepareW13", [=]() -> int {
    hmc_prepare_w13(stream, rows.data_ptr<int>(), first.data_ptr<float>(), second.data_ptr<float>(),
                    leases.data_ptr<int>(), acks.data_ptr<int>(), rank, epoch);
    return 0;
  });
}
inline void drain_w13(Tensor leases, Tensor acks) {
  check_leases(leases, acks, leases.device());
  c10::DeviceGuard guard(leases.device());
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("HyperMulticoreDrainW13", [=]() -> int {
    hmc_drain_w13(stream, leases.data_ptr<int>(), acks.data_ptr<int>());
    return 0;
  });
}
template <bool deferW13>
inline Tensor gradients(Tensor rows, Tensor headers, int rank) {
  check(rows, at::kInt, {16, 280}, rows.device());
  check(headers, at::kByte, {256}, rows.device());
  TORCH_CHECK(rank >= 0 && rank < 16, "Invalid gradient rank");
  c10::DeviceGuard guard(rows.device());
  auto output = at::empty({1092}, rows.options().dtype(at::kLong));
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("HyperMulticoreBoundedGradientTable", [=]() -> int {
    auto launch = deferW13 ? hmc_deferred_w13_gradients : hmc_bounded_gradients;
    launch(stream, bytes(rows), bytes(headers), bytes(output), rank);
    return 0;
  });
  return output;
}

inline void restore_vector_workers(Tensor runtime, Tensor gradient, int64_t base_bytes) {
  check(gradient, at::kLong, {1092}, runtime.device());
  TORCH_CHECK(base_bytes >= 64 && base_bytes <= UINT32_MAX, "Invalid bounded backward runtime size");
  // The caller owns this invocation's copy of the runtime and its 80-byte replica extension.
  check(runtime, at::kByte, {((base_bytes + 7) / 8) * 8 + 80}, gradient.device());
  c10::DeviceGuard guard(runtime.device());
  auto stream = c10_npu::getCurrentNPUStream().stream(false);
  at_npu::native::OpCommand::RunOpApi("HyperMulticoreBoundedVectorWorkers", [=]() -> int {
    hmc_restore_vector_workers(stream, bytes(runtime), bytes(gradient), static_cast<uint32_t>(base_bytes));
    return 0;
  });
}
}  // namespace bounded_bridge
