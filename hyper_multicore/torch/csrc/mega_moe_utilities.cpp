// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Framework bindings for component-owned MoE utility providers.
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl.h>
#include <algorithm>
#include <cstdint>
#include <optional>
#include <tuple>

#include "ATen/ATen.h"
#include "ATen/MemoryOverlap.h"
extern "C" void HmcLaunchZeroCold_arch2201(unsigned blocks, void* stream, uint8_t* first, uint8_t* second,
                                  uint8_t* cumulative, int64_t first_bytes, int64_t second_bytes, int64_t experts);
extern "C" void HmcLaunchZeroCold_arch3510(unsigned blocks, void* stream, uint8_t* first, uint8_t* second,
                                  uint8_t* cumulative, int64_t first_bytes, int64_t second_bytes, int64_t experts);
#if HMC_UTILITY_ARCH2201
#define HMC_UTILITY_ARCH22(name) (&name##_arch2201)
#else
#define HMC_UTILITY_ARCH22(name) (static_cast<decltype(&name##_arch2201)>(nullptr))
#endif
#if HMC_UTILITY_ARCH3510
#define HMC_UTILITY_ARCH35(name) (&name##_arch3510)
#else
#define HMC_UTILITY_ARCH35(name) (static_cast<decltype(&name##_arch3510)>(nullptr))
#endif
extern "C" void HmcLaunchBoundedReplicaPlan_arch2201(unsigned, void *, uint8_t *, uint8_t *, uint8_t *,
    uint8_t *, uint8_t *, uint8_t *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
extern "C" void HmcLaunchBoundedReplicaPlan_arch3510(unsigned, void *, uint8_t *, uint8_t *, uint8_t *,
    uint8_t *, uint8_t *, uint8_t *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
extern "C" decltype(HmcLaunchBoundedReplicaPlan_arch2201) HmcLaunchParallelReplicaPlan_arch2201;
extern "C" decltype(HmcLaunchBoundedReplicaPlan_arch3510) HmcLaunchParallelReplicaPlan_arch3510;
extern "C" decltype(HmcLaunchBoundedReplicaPlan_arch2201) HmcLaunchSplitReplicaPlan_arch2201;
extern "C" decltype(HmcLaunchBoundedReplicaPlan_arch3510) HmcLaunchSplitReplicaPlan_arch3510;
extern "C" decltype(HmcLaunchBoundedReplicaPlan_arch2201) HmcLaunchSearchReplicaPlan_arch2201;
extern "C" decltype(HmcLaunchBoundedReplicaPlan_arch3510) HmcLaunchSearchReplicaPlan_arch3510;
extern "C" decltype(HmcLaunchBoundedReplicaPlan_arch2201) HmcLaunchSpreadReplicaPlan_arch2201;
extern "C" decltype(HmcLaunchBoundedReplicaPlan_arch3510) HmcLaunchSpreadReplicaPlan_arch3510;
extern "C" void HmcLaunchReplicaSlotIds_arch2201(unsigned, void *, uint8_t *, uint8_t *, uint8_t *, uint8_t *,
                                                 int32_t, int32_t, int32_t, int32_t, int32_t, bool);
extern "C" decltype(HmcLaunchReplicaSlotIds_arch2201) HmcLaunchReplicaSlotIds_arch3510;
extern "C" void HmcLaunchTopEight_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, bool);

namespace {
int64_t UtilityArchitecture(int32_t device) {
  int64_t npu_arch = 0;
  // Older PTA-bundled ACL headers omit the enum name; CANN's public attribute
  // number matches _loader._ACL_DEV_ATTR_NPU_ARCH and is supported by the runtime.
  constexpr auto kNpuArchAttribute = static_cast<aclrtDevAttr>(601);
  const auto status = aclrtGetDeviceInfo(device, kNpuArchAttribute, &npu_arch);
  TORCH_CHECK(status == ACL_SUCCESS, "cannot query NPU architecture for device ", device, ": ", status);
  return npu_arch;
}

template <typename Fn> Fn SelectUtility(int32_t device, Fn arch22, Fn arch35) {
  switch (const auto npu_arch = UtilityArchitecture(device)) {
    case 2201:
      TORCH_CHECK(arch22 != nullptr, "MoE utility provider is missing arch22 (Atlas A2/A3 series)");
      return arch22;
    case 3510:
      TORCH_CHECK(arch35 != nullptr, "MoE utility provider is missing arch35 (Ascend950)");
      return arch35;
    default:
      TORCH_CHECK(false, "unsupported NPU architecture for MoE utility: ", npu_arch);
  }
}
using Outputs = std::tuple<at::Tensor&, at::Tensor&>;

at::Tensor TopEightMeta(const at::Tensor& rows, const at::Tensor& mapping, bool expand) {
  const bool packet = expand && rows.scalar_type() == at::kChar;
  TORCH_CHECK(rows.dim() == 2 && (rows.scalar_type() == at::kBFloat16 || packet) && rows.is_contiguous(),
              "Top8 rows must be a contiguous BF16 matrix or, for expansion only, an INT8 packet matrix");
  TORCH_CHECK(mapping.dim() == 1 && mapping.scalar_type() == at::kInt && mapping.is_contiguous() &&
                  mapping.device() == rows.device(),
              "Top8 mapping must be a contiguous int32 vector on the input device");
  TORCH_CHECK(mapping.numel() % 8 == 0 && rows.size(0) == mapping.numel() / (expand ? 8 : 1),
              "Top8 mapping length does not match row count");
  // Expansion only uses DMA. Packet strides count opaque 16-bit words and
  // need one 32-byte copy unit. BF16 arithmetic keeps its vector alignment.
  const auto words = packet ? rows.size(1) / 2 : rows.size(1);
  TORCH_CHECK(words > 0 && words <= 5120 && rows.size(1) % (packet ? 32 : 64) == 0 &&
                  mapping.numel() <= UINT32_MAX / words,
              "Top8 needs 32-byte aligned packets up to 10240 bytes or 64-aligned BF16 rows up to 5120, "
              "and 32-bit word offsets");
  return at::empty({mapping.numel() / (expand ? 1 : 8), rows.size(1)}, rows.options());
}

at::Tensor TopEightNpu(const at::Tensor& rows, const at::Tensor& mapping, bool expand) {
  const c10::DeviceGuard guard(rows.device());
  auto output = TopEightMeta(rows, mapping, expand);
  if (output.numel() == 0) return output;
  auto launch = HMC_UTILITY_ARCH35(HmcLaunchTopEight);
  TORCH_CHECK(launch && UtilityArchitecture(rows.get_device()) == 3510, "Top8 rows require the A5 utility provider");
  int64_t cores = 0;
  const auto status = aclrtGetDeviceInfo(rows.get_device(), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
  TORCH_CHECK(status == ACL_SUCCESS && cores > 0, "cannot query NPU vector cores for Top8 rows");
  auto stream = c10_npu::getCurrentNPUStream(rows.get_device()).stream(false);
  auto run = [=]() -> int {
    const auto tokens = mapping.numel() / 8;
    launch(std::min(cores, tokens), stream, static_cast<uint8_t*>(output.data_ptr()),
           static_cast<uint8_t*>(rows.data_ptr()), static_cast<uint8_t*>(mapping.data_ptr()),
           tokens, rows.scalar_type() == at::kChar ? rows.size(1) / 2 : rows.size(1), expand);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcTopEightRows", run);
  return output;
}

void Check(const at::Tensor& first, const at::Tensor& second, const at::Tensor& groups) {
  TORCH_CHECK(first.dim() == 3 && second.dim() == 3 && groups.dim() == 1,
              "expert gradients must be [E,*,*] and cumulative groups must be [E]");
  TORCH_CHECK(first.size(0) == groups.numel() && second.size(0) == groups.numel(),
              "gradient expert count must match cumulative groups");
  TORCH_CHECK(first.scalar_type() == second.scalar_type() &&
                  (first.scalar_type() == at::kBFloat16 || first.scalar_type() == at::kFloat),
              "expert gradients must share BF16 or FP32 dtype");
  TORCH_CHECK(groups.scalar_type() == at::kLong, "cumulative groups must be INT64");
  TORCH_CHECK(first.device() == second.device() && first.device() == groups.device(),
              "expert gradients and groups must share a device");
  TORCH_CHECK(first.is_contiguous() && second.is_contiguous() && groups.is_contiguous(),
              "expert gradient outputs and cumulative groups must be contiguous");
}

Outputs ZeroEmptyNpu(at::Tensor& first, at::Tensor& second, const at::Tensor& groups) {
  Check(first, second, groups);
  TORCH_CHECK(first.device().type() == c10::DeviceType::PrivateUse1, "expert gradients must be on NPU");
  at::assert_no_overlap(first, second);
  at::assert_no_overlap(first, groups);
  at::assert_no_overlap(second, groups);
  if (groups.numel() == 0 || (first.numel() == 0 && second.numel() == 0)) {
    return {first, second};
  }
  const c10::DeviceGuard guard(first.device());
  const int32_t device = first.get_device();
  int64_t cores = 0;
  const auto status = aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
  TORCH_CHECK(status == ACL_SUCCESS && cores > 0, "cannot query current NPU vector-core count: ", status);
  const int64_t experts = groups.numel();
  const int64_t first_bytes = first.numel() * first.element_size() / experts;
  const int64_t second_bytes = second.numel() * second.element_size() / experts;
  // RunOpApi submits this launch after the preceding Torch operations on the
  // same task queue. No host synchronization or group-list readback is needed.
  auto stream = c10_npu::getCurrentNPUStream(device).stream(false);
  auto run = [=]() -> int {
    auto launch = SelectUtility(device, HMC_UTILITY_ARCH22(HmcLaunchZeroCold), HMC_UTILITY_ARCH35(HmcLaunchZeroCold));
    launch(cores, stream, static_cast<uint8_t*>(first.data_ptr()), static_cast<uint8_t*>(second.data_ptr()),
           static_cast<uint8_t*>(groups.data_ptr()), first_bytes, second_bytes, experts);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcZeroEmptyExpertGrad", run);
  return {first, second};
}

Outputs ZeroEmptyMeta(at::Tensor& first, at::Tensor& second, const at::Tensor& groups) {
  Check(first, second, groups);
  return {first, second};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("zero_empty_expert_grad_(Tensor(a!) first, Tensor(b!) second, Tensor groups) -> (Tensor(a!), Tensor(b!))");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) { m.impl("zero_empty_expert_grad_", &ZeroEmptyNpu); }
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) { m.impl("zero_empty_expert_grad_", &ZeroEmptyMeta); }

extern "C" void HmcLaunchRouteMetadata_arch2201(unsigned blocks, void* stream, uint8_t* counts, uint8_t* offsets,
                                       uint8_t* sizes, uint8_t* summary, int32_t ep, int32_t experts,
                                       int32_t rank, int32_t stride, int32_t group,
                                       int32_t programs, int32_t bytes, int32_t row_stride, int32_t hidden_size,
                                       int32_t max_source_tokens, int32_t max_receive_rows, int32_t top_k);
extern "C" void HmcLaunchRouteMetadata_arch3510(unsigned blocks, void* stream, uint8_t* counts, uint8_t* offsets,
                                       uint8_t* sizes, uint8_t* summary, int32_t ep, int32_t experts,
                                       int32_t rank, int32_t stride, int32_t group,
                                       int32_t programs, int32_t bytes, int32_t row_stride, int32_t hidden_size,
                                       int32_t max_source_tokens, int32_t max_receive_rows, int32_t top_k);
extern "C" decltype(HmcLaunchRouteMetadata_arch2201) HmcLaunchParallelRouteMetadata_arch2201;
extern "C" decltype(HmcLaunchRouteMetadata_arch3510) HmcLaunchParallelRouteMetadata_arch3510;
extern "C" void HmcLaunchLogicalRouteMetadata_arch2201(
    unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint8_t*, int32_t);
extern "C" decltype(HmcLaunchLogicalRouteMetadata_arch2201) HmcLaunchLogicalRouteMetadata_arch3510;
namespace {
struct RouteBounds {
  int64_t max_source_tokens = 0;
  int64_t max_receive_rows = 0;
  int64_t top_k = 0;
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> RouteMetadata(const at::Tensor& counts, int64_t rank, int64_t ub,
                                                          int64_t hidden_size, bool include_summary,
                                                          RouteBounds bounds = {}, bool parallel = false,
                                                          const at::Tensor& logical_map = {}, int32_t bands = 0) {
  TORCH_CHECK(counts.dim() == 2 && counts.scalar_type() == at::kInt && counts.stride(1) == 1,
              "expected row-contiguous int32 [source,expert]");
  const bool bounded = bounds.max_receive_rows != 0;
  const int64_t p = counts.size(0), e = counts.size(1) - (include_summary || bounded ? 3 : 0);
  TORCH_CHECK(p > 0 && e > 0 && e % p == 0 && rank >= 0 && rank < p && p <= INT32_MAX && e <= INT32_MAX / p,
              "invalid geometry");
  const auto row_stride = counts.stride(0);
  TORCH_CHECK(row_stride >= counts.size(1) && row_stride <= INT32_MAX, "invalid count row stride");
  const auto span = (p - 1) * row_stride + counts.size(1);
  TORCH_CHECK(span <= INT32_MAX, "count matrix span exceeds the native bound");
  const auto local = e / p, stride = (e + (bands ? p : 0) + 31) / 32 * 32;
  TORCH_CHECK(!bands || (parallel && logical_map.defined() && local >= 2), "invalid banded guest geometry");
  auto aligned = [](int64_t x) { return (x + 7) / 8 * 8; };
  const auto pitch = aligned(local);
  const auto extra = logical_map.defined() ? 2 * aligned(e - p) : 0;
  const auto stripe = std::max(8 + aligned(e + 3) + extra, p * pitch + (bands ? 8 * p : 0)) +
                      3 * stride + 4 * pitch;
  const auto bytes = (parallel ? std::max(stripe, 2 * p * pitch) : aligned(span) + 3 * stride + 2 * pitch) * 4;
  TORCH_CHECK(ub > 0 && bytes <= ub / 4 * 3 && bytes <= INT32_MAX, "route offset scratch exceeds device UB");
  TORCH_CHECK(!parallel || (bounded && !include_summary && p <= 4095 && row_stride <= INT32_MAX / 4 &&
                            bytes <= INT32_MAX / 8), "unsupported parallel route transfer geometry");
  TORCH_CHECK(hidden_size > 0 && hidden_size <= INT32_MAX, "invalid hidden size");
  if (bounded) {
    TORCH_CHECK(bounds.top_k > 0 && bounds.top_k <= e && bounds.max_source_tokens > 0 &&
                    bounds.max_source_tokens <= INT32_MAX / std::max(hidden_size, bounds.top_k) &&
                    bounds.max_receive_rows > 0 && bounds.max_receive_rows <= INT32_MAX,
                "invalid bounded route geometry");
  }
  const int64_t copies = hidden_size == 1 ? 1 : 2;
  c10::DeviceGuard guard(counts.device());
  int64_t group = 1;
  while ((group * local) % 16 != 0) ++group;
  int64_t cores = 0;
  if (include_summary || bounded) {
    const auto status = aclrtGetDeviceInfo(counts.get_device(), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
    TORCH_CHECK(status == ACL_SUCCESS && cores >= 2, "cannot query current NPU vector-core count: ", status);
    if (bounded) {
      const auto limit = cores / 2;
      group *= (p + group * limit - 1) / (group * limit);
    }
  }
  const auto programs = (p + group - 1) / group;
  int64_t blocks = 2 * programs;
  if (include_summary) {
    const auto summary_blocks = std::min(p, cores - blocks);
    // Each offset block scans its group twice. Keep each summary block within
    // two groups of rows and use a separate reduction when no such slots remain.
    if (summary_blocks < (p + 2 * group - 1) / (2 * group)) {
      return {};
    }
    blocks += summary_blocks;
  }
  auto offsets = at::empty({copies * (4 * stride + local)}, counts.options().dtype(at::kLong));
  const auto home_words = bands == 2 ? 2 * p * pitch : 0;
  auto sizes = at::empty({copies * (2 * stride + home_words)}, counts.options());
  // The callback owns the aligned peer rows until both launches have been enqueued.
  // Do not retain scratch in the route saved for backward.
  auto aux = parallel ? at::empty({2 * p * pitch + (bands ? 8 * p : 0)}, offsets.options()) :
             include_summary ? at::empty({p, 8}, offsets.options()) : at::Tensor();
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto run = [=]() -> int {
    if (logical_map.defined()) {
      auto ordered = SelectUtility(counts.get_device(), HMC_UTILITY_ARCH22(HmcLaunchLogicalRouteMetadata),
                                   HMC_UTILITY_ARCH35(HmcLaunchLogicalRouteMetadata));
      ordered(blocks, stream, static_cast<uint8_t*>(counts.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
              static_cast<uint8_t*>(sizes.data_ptr()), static_cast<uint8_t*>(aux.data_ptr()),
              p, e, rank, stride, group, programs, bytes, row_stride, hidden_size,
              bounds.max_source_tokens, bounds.max_receive_rows, bounds.top_k,
              static_cast<uint8_t*>(logical_map.data_ptr()), bands);
      return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    }
    auto launch = parallel ?
        SelectUtility(counts.get_device(), HMC_UTILITY_ARCH22(HmcLaunchParallelRouteMetadata),
                      HMC_UTILITY_ARCH35(HmcLaunchParallelRouteMetadata)) :
        SelectUtility(counts.get_device(), HMC_UTILITY_ARCH22(HmcLaunchRouteMetadata),
                      HMC_UTILITY_ARCH35(HmcLaunchRouteMetadata));
    launch(blocks, stream, static_cast<uint8_t*>(counts.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
           static_cast<uint8_t*>(sizes.data_ptr()), aux.defined() ? static_cast<uint8_t*>(aux.data_ptr()) : nullptr,
           p, e, rank, stride, group, programs, bytes, row_stride, hidden_size,
           bounds.max_source_tokens, bounds.max_receive_rows, bounds.top_k);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi(parallel ? "HmcParallelRouteOffsets" : "HmcRouteOffsets", run);
  return {offsets, sizes, include_summary ? aux : at::Tensor()};
}

std::tuple<at::Tensor, at::Tensor> RouteOffsets(const at::Tensor& counts, int64_t rank, int64_t ub,
                                             int64_t hidden_size) {
  auto metadata = RouteMetadata(counts, rank, ub, hidden_size, false);
  return {std::get<0>(metadata), std::get<1>(metadata)};
}

using OptionalTensor = std::optional<at::Tensor>;

std::tuple<OptionalTensor, OptionalTensor, OptionalTensor> RouteOffsetsAndSummary(
    const at::Tensor& payload, int64_t rank, int64_t ub, int64_t hidden_size) {
  auto [offsets, sizes, summary] = RouteMetadata(payload, rank, ub, hidden_size, true);
  if (!summary.defined()) {
    return {};
  }
  return {offsets, sizes, summary};
}

template <bool Parallel>
std::tuple<at::Tensor, at::Tensor> BoundedRouteOffsets(
    const at::Tensor& payload, int64_t rank, int64_t ub, int64_t hidden_size,
    int64_t max_source_tokens, int64_t max_receive_rows, int64_t top_k) {
  TORCH_CHECK(max_receive_rows > 0, "bounded route requires a positive receive limit");
  auto [offsets, sizes, unused] = RouteMetadata(payload, rank, ub, hidden_size, false,
                                                {max_source_tokens, max_receive_rows, top_k}, Parallel);
  return {offsets, sizes};
}

template <bool Parallel, bool Split = false, bool Search = false, bool Spread = false>
std::tuple<OptionalTensor, OptionalTensor, OptionalTensor> BoundedReplicaPlan(
    const at::Tensor& payload, const at::Tensor& nodes, const at::Tensor& edges,
    int64_t rank, int64_t ub, int64_t cap, int64_t source_cap, int64_t top_k) {
  TORCH_CHECK(payload.dim() == 2 && payload.is_contiguous() && payload.scalar_type() == at::kInt,
              "bounded replica planning needs a contiguous INT32 count wire");
  const auto peers = payload.size(0), experts = payload.size(1) - 3;
  TORCH_CHECK(peers > 1 && experts >= peers && experts % peers == 0 && rank >= 0 && rank < peers &&
                  cap > 0 && cap <= INT32_MAX && source_cap > 0 && source_cap <= INT32_MAX &&
                  top_k > 0 && top_k <= experts,
              "invalid bounded replica topology");
  TORCH_CHECK(nodes.dim() == 1 && nodes.size(0) == peers && edges.dim() == 2 &&
                  edges.size(0) == peers && edges.size(1) == peers &&
                  nodes.is_contiguous() && edges.is_contiguous() &&
                  nodes.scalar_type() == at::kInt && edges.scalar_type() == at::kInt &&
                  nodes.device() == payload.device() && edges.device() == payload.device(),
              "replica node and MTE tables must be contiguous INT32 on the route device");
  const auto aligned = [](int64_t value) { return (value + 7) / 8 * 8; };
  const auto width = experts + peers + 3;
  const auto shared = aligned(experts) + aligned(edges.numel()) + 6 * aligned(peers);
  const auto full = shared + aligned(payload.numel()) + aligned(peers * width) + aligned(3 * experts);
  // A compact launch streams one source at a time and returns the retained
  // prefix per guest. The device tensor renderer expands these into the wire.
  const bool compact = !Parallel && full * 4 > ub / 4 * 3;
  const auto decision = shared + aligned(experts + 3) + aligned(3 * peers);
  constexpr int64_t fields = Split ? 5 : 3;
  const auto render = aligned(experts + 3) + aligned(experts) + 2 * aligned(peers) +
                      aligned(width) + aligned(fields * experts) + (Spread ? 8 * peers : 0);
  const auto spread = Spread ? 2 * aligned(peers) + 24 * peers : 0;
  const auto words = Parallel ? std::max({decision, render, spread, (peers + 1) * 16}) : (compact ? decision : full);
  TORCH_CHECK(ub > 0 && words * 4 <= ub / 4 * 3 && words * 4 <= INT32_MAX &&
                  source_cap <= INT32_MAX / top_k / peers,
              "bounded replica planner exceeds device UB or INT32 row capacity");
  const c10::DeviceGuard guard(payload.device());
  // Prefix stripes, source rows and the temporary keep table begin on
  // independent cache lines. Return only the logical columns to the caller.
  const auto pitch = Parallel ? (width + 15) / 16 * 16 : width;
  auto wire = compact ? at::Tensor() : at::empty({peers, pitch}, payload.options());
  auto copies = at::empty({peers, 1}, payload.options());
  at::Tensor mapping;
  static_assert(!Search || (Parallel && Split));
  static_assert(!Spread || (Parallel && Split && !Search));
  constexpr unsigned trials = Search ? 32 : 0;
  if constexpr (Parallel) {
    // A trial owns its copies, K64 cut points and one score cache line.
    // Keep all scratch outside the logical source map visible to callers.
    const auto stride = (peers + 15) / 16 * 16;
    const auto scratch = Spread ? stride + 8 * peers * peers :
                         Search ? stride + trials * (2 * stride + 16) : peers;
    // All remote source offsets must see that source's owner/guest orientation.
    const auto map_words = (Spread ? peers : 1) * ((fields * experts + 15) / 16 * 16) + scratch;
    wire = wire.narrow(1, 0, width);
    mapping = at::empty({map_words}, payload.options()).narrow(0, 0, fields * experts).view({fields, experts});
  } else {
    mapping = compact ? at::empty({peers}, payload.options()) : at::empty({3, experts}, payload.options());
  }
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto run = [=]() -> int {
    auto launch = Spread ?
        SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchSpreadReplicaPlan),
                      HMC_UTILITY_ARCH35(HmcLaunchSpreadReplicaPlan)) : Search ?
        SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchSearchReplicaPlan),
                      HMC_UTILITY_ARCH35(HmcLaunchSearchReplicaPlan)) : Split ?
        SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchSplitReplicaPlan),
                      HMC_UTILITY_ARCH35(HmcLaunchSplitReplicaPlan)) : Parallel ?
        SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchParallelReplicaPlan),
                      HMC_UTILITY_ARCH35(HmcLaunchParallelReplicaPlan)) :
        SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchBoundedReplicaPlan),
                      HMC_UTILITY_ARCH35(HmcLaunchBoundedReplicaPlan));
    const unsigned blocks = Search ? trials : (Parallel ? (experts + 15) / 16 : 1);
    launch(blocks, stream, static_cast<uint8_t*>(payload.data_ptr()), static_cast<uint8_t*>(nodes.data_ptr()),
           static_cast<uint8_t*>(edges.data_ptr()), compact ? nullptr : static_cast<uint8_t*>(wire.data_ptr()),
           static_cast<uint8_t*>(copies.data_ptr()), static_cast<uint8_t*>(mapping.data_ptr()),
           peers, experts / peers, rank, cap, source_cap, top_k, words * 4);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  const char* name = Search ? "HmcSearchReplicaPlan" :
      (Split ? "HmcSplitReplicaPlan" : (Parallel ? "HmcParallelReplicaPlan" : "HmcBoundedReplicaPlan"));
  at_npu::native::OpCommand::RunOpApi(name, run);
  if (compact) return {std::nullopt, copies, mapping};
  return {wire, copies, mapping};
}

// Keep the source order private to this invocation. The offset kernel can
// only consume the validated plan which generated its own physical wire.
template <bool Search, int32_t Bands = 0, bool Spread = false>
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> LogicalReplicaRoute(
    const at::Tensor& payload, const at::Tensor& nodes, const at::Tensor& edges,
    int64_t rank, int64_t ub, int64_t cap, int64_t source_cap, int64_t top_k, int64_t hidden_size) {
  auto [wire, copies, map] =
      BoundedReplicaPlan<true, true, Search, Spread>(payload, nodes, edges, rank, ub, cap, source_cap, top_k);
  auto [offsets, sizes, unused] = RouteMetadata(*wire, rank, ub, hidden_size, false,
                                                {source_cap, cap, top_k}, true, *map, Bands);
  return {*wire, *copies, offsets, sizes};
}

at::Tensor ReplicaSlotIds(const at::Tensor& ids, const at::Tensor& inverse, const at::Tensor& mapping,
                          int64_t home, int64_t ub) {
  TORCH_CHECK(ids.dim() == 1 && ids.is_contiguous() && (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong) &&
                  inverse.dim() == 1 && inverse.is_contiguous() && inverse.scalar_type() == at::kInt &&
                  mapping.dim() == 2 && mapping.is_contiguous() && mapping.scalar_type() == at::kInt &&
                  (mapping.size(0) == 3 || mapping.size(0) == 5) &&
                  inverse.numel() == ids.numel() && ids.numel() <= INT32_MAX &&
                  ids.device() == mapping.device() && inverse.device() == ids.device(),
              "invalid replica slot indices or local map");
  const int64_t experts = mapping.size(1);
  constexpr int64_t tile = 512;
  TORCH_CHECK(home > 0 && experts >= home && experts % home == 0 && experts <= INT32_MAX / 16 && ub > 0 &&
                  ((mapping.numel() + 7) / 8 * 8 + 2 * tile) * 4 + tile * ids.element_size() <= ub / 4 * 3,
              "invalid replica slot geometry or insufficient device UB");
  const c10::DeviceGuard guard(ids.device());
  auto out = at::empty_like(inverse);
  if (ids.numel() == 0) return out;
  const unsigned blocks = std::min<int64_t>((ids.numel() + tile - 1) / tile, 64);
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto run = [=]() -> int {
    auto launch = SelectUtility(ids.get_device(), HMC_UTILITY_ARCH22(HmcLaunchReplicaSlotIds),
                                HMC_UTILITY_ARCH35(HmcLaunchReplicaSlotIds));
    launch(blocks, stream, static_cast<uint8_t*>(ids.data_ptr()),
           static_cast<uint8_t*>(inverse.data_ptr()), static_cast<uint8_t*>(mapping.data_ptr()),
           static_cast<uint8_t*>(out.data_ptr()), experts, home, ids.numel(), tile, mapping.size(0),
           ids.scalar_type() == at::kLong);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcReplicaSlotIds", run);
  return out;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("replica_slot_ids(Tensor ids, Tensor inverse, Tensor mapping, int home, int ub) -> Tensor");
  m.def("route_offsets(Tensor counts, int rank, int ub, int hidden_size=1) -> (Tensor, Tensor)");
  m.def("route_offsets_and_summary(Tensor payload, int rank, int ub, int hidden_size) -> "
        "(Tensor?, Tensor?, Tensor?)");
  m.def("bounded_route_offsets(Tensor payload, int rank, int ub, int hidden_size, "
        "int max_source_tokens, int max_receive_rows, int top_k) -> (Tensor, Tensor)");
  m.def("parallel_bounded_route_offsets(Tensor payload, int rank, int ub, int hidden_size, "
        "int max_source_tokens, int max_receive_rows, int top_k) -> (Tensor, Tensor)");
  m.def("bounded_replica_plan_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k) -> (Tensor?, Tensor?, Tensor?)");
  m.def("parallel_replica_plan_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k) -> (Tensor?, Tensor?, Tensor?)");
  m.def("split_replica_plan_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k) -> (Tensor?, Tensor?, Tensor?)");
  m.def("logical_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("searched_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("banded_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("spread_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("spread_banded_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size) -> (Tensor, Tensor, Tensor, Tensor)");
  m.def("prefixed_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size) -> (Tensor, Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("route_offsets", RouteOffsets);
  m.impl("route_offsets_and_summary", RouteOffsetsAndSummary);
  m.impl("bounded_route_offsets", BoundedRouteOffsets<false>);
  m.impl("parallel_bounded_route_offsets", BoundedRouteOffsets<true>);
  m.impl("bounded_replica_plan_k64", BoundedReplicaPlan<false>);
  m.impl("parallel_replica_plan_k64", BoundedReplicaPlan<true>);
  m.impl("split_replica_plan_k64", (BoundedReplicaPlan<true, true>));
  m.impl("logical_replica_route_k64", LogicalReplicaRoute<false>);
  m.impl("searched_replica_route_k64", LogicalReplicaRoute<true>);
  m.impl("banded_replica_route_k64", LogicalReplicaRoute<false, true>);
  m.impl("spread_replica_route_k64", LogicalReplicaRoute<false, false, true>);
  m.impl("spread_banded_replica_route_k64", LogicalReplicaRoute<false, true, true>);
  m.impl("prefixed_replica_route_k64", LogicalReplicaRoute<false, 2, true>);
  m.impl("replica_slot_ids", ReplicaSlotIds);
}

#if HMC_UTILITY_ARCH3510
namespace {
void PublishMxProjectionReady(const at::Tensor& flag, const at::Tensor& epoch) {
  TORCH_CHECK(flag.scalar_type() == at::kInt && epoch.scalar_type() == at::kInt &&
              flag.numel() == 1 && epoch.numel() == 1 && flag.is_contiguous() && epoch.is_contiguous() &&
              flag.device() == epoch.device() && flag.device().type() == c10::DeviceType::PrivateUse1,
              "MX projection readiness requires two INT32 device scalars");
  const c10::DeviceGuard guard(flag.device());
  auto stream = c10_npu::getCurrentNPUStream(flag.get_device()).stream(false);
  auto run = [=]() -> int {
    return aclrtMemcpyAsync(flag.data_ptr(), sizeof(int32_t), epoch.data_ptr(),
                            sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
  };
  // A data-move command can run while the fused consumer occupies all AIVs.
  at_npu::native::OpCommand::RunOpApi("HmcPublishMxProjectionReady", run);
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("hot_replica_publish_mx_projection_ready_(Tensor(a!) flag, Tensor epoch) -> ()");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("hot_replica_publish_mx_projection_ready_", &PublishMxProjectionReady);
}
#endif

extern "C" void HmcLaunchPermuteFromMapping_arch2201(unsigned blocks, void* stream, uint8_t* tokens, uint8_t* mapping,
                                            uint8_t* probabilities, uint8_t* output, uint8_t* output_probabilities,
                                            int64_t token_count, int64_t row_bytes, int64_t top_k);
extern "C" void HmcLaunchPermuteFromMapping_arch3510(unsigned blocks, void* stream, uint8_t* tokens, uint8_t* mapping,
                                            uint8_t* probabilities, uint8_t* output, uint8_t* output_probabilities,
                                            int64_t token_count, int64_t row_bytes, int64_t top_k);
namespace {
inline void CheckPermutationShapes(const at::Tensor& tokens, const at::Tensor& mapping, const at::Tensor& probabilities,
                                   const at::Tensor& output, const at::Tensor& output_probabilities) {
  TORCH_CHECK(
      tokens.dim() == 2 && mapping.dim() == 1 && probabilities.dim() == 2 && output.dim() == 2 &&
          output_probabilities.dim() == 1,
      "expected tokens/output [rows, hidden], mapping/output probabilities [slots], probabilities [tokens, top_k]");
  TORCH_CHECK(tokens.size(1) > 0 && probabilities.size(1) > 0 && probabilities.size(0) == tokens.size(0) &&
                  output.size(0) == probabilities.numel() && output.size(1) == tokens.size(1) &&
                  mapping.numel() == probabilities.numel() && output_probabilities.numel() == mapping.numel(),
              "permutation shapes must describe the same complete Top-K route");
}

void CheckPermutation(const at::Tensor& tokens, const at::Tensor& mapping, const at::Tensor& probabilities,
                      const at::Tensor& output, const at::Tensor& output_probabilities) {
  CheckPermutationShapes(tokens, mapping, probabilities, output, output_probabilities);
  TORCH_CHECK(mapping.scalar_type() == at::kInt && probabilities.scalar_type() == at::kFloat &&
                  output_probabilities.scalar_type() == at::kFloat,
              "mapping must be INT32 and probabilities must be FP32");
  TORCH_CHECK(output.scalar_type() == tokens.scalar_type() &&
                  (tokens.scalar_type() == at::kHalf || tokens.scalar_type() == at::kBFloat16 ||
                   tokens.scalar_type() == at::kFloat),
              "token rows must share FP16, BF16 or FP32 dtype");
  TORCH_CHECK(tokens.device() == mapping.device() && tokens.device() == probabilities.device() &&
                  tokens.device() == output.device() && tokens.device() == output_probabilities.device(),
              "permutation inputs and outputs must share a device");
  TORCH_CHECK(tokens.is_contiguous() && mapping.is_contiguous() && probabilities.is_contiguous() &&
                  output.is_contiguous() && output_probabilities.is_contiguous(),
              "permutation inputs and outputs must be contiguous");
}

Outputs PermuteFromMappingNpu(const at::Tensor& tokens, const at::Tensor& mapping, const at::Tensor& probabilities,
                              at::Tensor& output, at::Tensor& output_probabilities) {
  CheckPermutation(tokens, mapping, probabilities, output, output_probabilities);
  TORCH_CHECK(tokens.device().type() == c10::DeviceType::PrivateUse1, "token rows must be on NPU");
  for (const auto& input : {tokens, mapping, probabilities}) {
    at::assert_no_overlap(output, input);
    at::assert_no_overlap(output_probabilities, input);
  }
  at::assert_no_overlap(output, output_probabilities);
  if (tokens.size(0) == 0) {
    return {output, output_probabilities};
  }
  const c10::DeviceGuard guard(tokens.device());
  int64_t cores = 0;
  const auto status = aclrtGetDeviceInfo(tokens.get_device(), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores);
  TORCH_CHECK(status == ACL_SUCCESS && cores > 0, "cannot query current NPU vector-core count: ", status);
  auto stream = c10_npu::getCurrentNPUStream(tokens.get_device()).stream(false);
  auto run = [=]() -> int {
    auto launch = SelectUtility(tokens.get_device(), HMC_UTILITY_ARCH22(HmcLaunchPermuteFromMapping),
                                HMC_UTILITY_ARCH35(HmcLaunchPermuteFromMapping));
    launch(cores, stream, static_cast<uint8_t*>(tokens.data_ptr()), static_cast<uint8_t*>(mapping.data_ptr()),
           static_cast<uint8_t*>(probabilities.data_ptr()), static_cast<uint8_t*>(output.data_ptr()),
           static_cast<uint8_t*>(output_probabilities.data_ptr()), tokens.size(0),
           tokens.size(1) * tokens.element_size(),
           probabilities.size(1));
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcPermuteFromMapping", run);
  return {output, output_probabilities};
}

Outputs PermuteFromMappingMeta(const at::Tensor& tokens, const at::Tensor& mapping, const at::Tensor& probabilities,
                               at::Tensor& output, at::Tensor& output_probabilities) {
  CheckPermutation(tokens, mapping, probabilities, output, output_probabilities);
  return {output, output_probabilities};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def(
      "moe_token_permute_from_mapping_out(Tensor tokens, Tensor mapping, Tensor probabilities, "
      "Tensor(a!) output, Tensor(b!) output_probabilities) -> (Tensor(a!), Tensor(b!))");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("moe_token_permute_from_mapping_out", &PermuteFromMappingNpu);
}
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) { m.impl("moe_token_permute_from_mapping_out", &PermuteFromMappingMeta); }

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("mx_top8_rows(Tensor rows, Tensor mapping, bool expand) -> Tensor");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) { m.impl("mx_top8_rows", &TopEightNpu); }
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) { m.impl("mx_top8_rows", &TopEightMeta); }
