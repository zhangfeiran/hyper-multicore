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
#include <vector>

#include "ATen/ATen.h"
#include "ATen/MemoryOverlap.h"
extern "C" void HmcLaunchZeroCold_arch2201(unsigned blocks, void* stream, uint8_t* first, uint8_t* second,
                                  uint8_t* cumulative, uint8_t* guest_experts, int64_t first_bytes,
                                  int64_t second_bytes, int64_t experts);
extern "C" void HmcLaunchZeroCold_arch3510(unsigned blocks, void* stream, uint8_t* first, uint8_t* second,
                                  uint8_t* cumulative, uint8_t* guest_experts, int64_t first_bytes,
                                  int64_t second_bytes, int64_t experts);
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
namespace {
template <int32_t Attribute>
int64_t UtilityDeviceAttribute(int32_t device, const char* name) {
  // Cache immutable device attributes on the calling thread, keyed by the
  // logical device. Dynamic execution limits are read separately by the plan.
  thread_local int32_t previous_device = INT32_MIN;
  thread_local int64_t previous_value = 0;
  if (device == previous_device) return previous_value;
  int64_t value = 0;
  const auto status = aclrtGetDeviceInfo(device, static_cast<aclrtDevAttr>(Attribute), &value);
  TORCH_CHECK(status == ACL_SUCCESS && value > 0, "cannot query NPU ", name, " for device ", device,
              ": status=", status, ", value=", value);
  previous_device = device;
  previous_value = value;
  return value;
}

// Older PTA-bundled ACL headers omit the NPU architecture attribute name.
constexpr int32_t kNpuArchAttribute = 601;

template <typename Fn> Fn SelectUtility(int32_t device, Fn arch22, Fn arch35) {
  const auto npu_arch = UtilityDeviceAttribute<kNpuArchAttribute>(device, "architecture");
  switch (npu_arch) {
    case 2201:
      TORCH_CHECK(arch22 != nullptr, "MoE utility provider is missing for NPU_ARCH=2201");
      return arch22;
    case 3510:
      TORCH_CHECK(arch35 != nullptr, "MoE utility provider is missing for NPU_ARCH=3510");
      return arch35;
    default:
      TORCH_CHECK(false, "unsupported NPU architecture for MoE utility: ", npu_arch);
  }
}
using Outputs = std::tuple<at::Tensor&, at::Tensor&>;

void Check(const at::Tensor& first, const at::Tensor& second, const at::Tensor& groups,
           const std::optional<at::Tensor>& guest_experts) {
  TORCH_CHECK(first.dim() == 3 && second.dim() == 3 && groups.dim() == 1,
              "expert gradients must be [E,*,*] and cumulative groups must be one-dimensional");
  if (guest_experts) {
    const auto& ids = *guest_experts;
    TORCH_CHECK(ids.device() == first.device() && ids.scalar_type() == at::kInt &&
                    ids.dim() == 1 && ids.numel() == first.size(0) && ids.is_contiguous(),
                "guest expert IDs must be a contiguous local INT32 vector on the gradient device");
  }
  TORCH_CHECK(first.size(0) == second.size(0) && groups.numel() == first.size(0) + guest_experts.has_value(),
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

Outputs ZeroEmptyNpu(at::Tensor& first, at::Tensor& second, const at::Tensor& groups,
                     const std::optional<at::Tensor>& guest_experts) {
  Check(first, second, groups, guest_experts);
  TORCH_CHECK(first.device().type() == c10::DeviceType::PrivateUse1, "expert gradients must be on NPU");
  at::assert_no_overlap(first, second);
  at::assert_no_overlap(first, groups);
  at::assert_no_overlap(second, groups);
  if (guest_experts) {
    at::assert_no_overlap(first, *guest_experts);
    at::assert_no_overlap(second, *guest_experts);
  }
  if (first.size(0) == 0 || (first.numel() == 0 && second.numel() == 0)) {
    return {first, second};
  }
  const c10::DeviceGuard guard(first.device());
  const int32_t device = first.get_device();
  const auto cores = UtilityDeviceAttribute<ACL_DEV_ATTR_VECTOR_CORE_NUM>(device, "vector-core count");
  const int64_t experts = first.size(0);
  const int64_t first_bytes = first.numel() * first.element_size() / experts;
  const int64_t second_bytes = second.numel() * second.element_size() / experts;
  // RunOpApi submits this launch after the preceding Torch operations on the
  // same task queue. No host synchronization or group-list readback is needed.
  auto stream = c10_npu::getCurrentNPUStream(device).stream(false);
  auto run = [=]() -> int {
    auto launch = SelectUtility(device, HMC_UTILITY_ARCH22(HmcLaunchZeroCold), HMC_UTILITY_ARCH35(HmcLaunchZeroCold));
    launch(cores, stream, static_cast<uint8_t*>(first.data_ptr()), static_cast<uint8_t*>(second.data_ptr()),
           static_cast<uint8_t*>(groups.data_ptr()),
           guest_experts ? static_cast<uint8_t*>(guest_experts->data_ptr()) : nullptr,
           first_bytes, second_bytes, experts);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi("HmcZeroEmptyExpertGrad", run);
  return {first, second};
}

Outputs ZeroEmptyMeta(at::Tensor& first, at::Tensor& second, const at::Tensor& groups,
                     const std::optional<at::Tensor>& guest_experts) {
  Check(first, second, groups, guest_experts);
  return {first, second};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("zero_empty_expert_grad_(Tensor(a!) first, Tensor(b!) second, Tensor groups, "
        "Tensor? guest_experts=None) -> (Tensor(a!), Tensor(b!))");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) { m.impl("zero_empty_expert_grad_", &ZeroEmptyNpu); }
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) { m.impl("zero_empty_expert_grad_", &ZeroEmptyMeta); }

extern "C" void HmcLaunchRouteMetadata_arch2201(unsigned blocks, void* stream, uint8_t* counts, uint8_t* offsets,
                                       uint8_t* sizes, int32_t ep, int32_t experts,
                                       int32_t rank, int32_t stride, int32_t group,
                                       int32_t programs, int32_t bytes, int32_t row_stride, int32_t hidden_size);
extern "C" void HmcLaunchRouteMetadata_arch3510(unsigned blocks, void* stream, uint8_t* counts, uint8_t* offsets,
                                       uint8_t* sizes, int32_t ep, int32_t experts,
                                       int32_t rank, int32_t stride, int32_t group,
                                       int32_t programs, int32_t bytes, int32_t row_stride, int32_t hidden_size);
extern "C" void HmcLaunchRoutePreparation_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
extern "C" void HmcLaunchRoutePreparation_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
extern "C" void HmcLaunchBoundedRoute_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, int32_t);
extern "C" void HmcLaunchBoundedRoute_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, int32_t);
#if defined(HMC_UTILITY_ARCH3510)
extern "C" void HmcLaunchBoundedIndexedRoute_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t, uint8_t*, int32_t, int32_t, int32_t, int32_t);
#endif
namespace {
using PreparedRoute = std::tuple<at::Tensor, at::Tensor, at::Tensor>;
using RouteBuffers = std::tuple<at::Tensor, at::Tensor>;
struct RouteLayout {
  int64_t peers, experts, local, stride, row_stride, bytes, group, programs, copies;
};
RouteLayout CheckRouteLayout(const at::Tensor& input, int64_t rank, int64_t ub,
                            int64_t hidden_size, int64_t header, bool bounded = false) {
  TORCH_CHECK(input.dim() == 2 && input.scalar_type() == at::kInt && input.stride(1) == 1,
              "expected row-contiguous int32 [source,expert] or [source,header+expert]");
  const int64_t p = input.size(0), e = input.size(1) - header;
  TORCH_CHECK(p > 0 && e > 0 && e % p == 0 && rank >= 0 && rank < p && p <= INT32_MAX && e <= INT32_MAX / p,
              "invalid geometry");
  const auto row_stride = input.stride(0);
  TORCH_CHECK(row_stride >= e + header && row_stride <= INT32_MAX, "invalid count row stride");
  const auto span = (p - 1) * row_stride + e + header;
  TORCH_CHECK(span <= INT32_MAX, "count matrix span exceeds the native bound");
  const auto local = e / p, stride = (e + 31) / 32 * 32;
  auto aligned = [](int64_t x) { return (x + 7) / 8 * 8; };
  int64_t group = 1;
  while ((group * local) % 16 != 0) ++group;
  const int64_t programs = (p + group - 1) / group;
  int64_t counts_words = aligned(span);
  if (bounded && programs > 1) {
    // Source programs load their rows and the global header. Destination
    // programs load their columns, with each local row aligned by DataCopyPad.
    const auto source_words = aligned((group - 1) * row_stride + e + header + 8);
    const auto destination_words = p * aligned(group * local);
    counts_words = std::max(source_words, std::min(counts_words, destination_words));
  }
  const auto bytes = (counts_words + 3 * stride + 2 * aligned(local)) * 4;
  TORCH_CHECK(ub > 0 && bytes <= ub / 4 * 3 && bytes <= INT32_MAX, "route offset scratch exceeds device UB");
  TORCH_CHECK(hidden_size > 0 && hidden_size <= INT32_MAX, "invalid hidden size");
  return {p, e, local, stride, row_stride, bytes, group, programs, hidden_size == 1 ? 1 : 2};
}
// Shared storage/stream lifetime only. Entry-specific contracts and native
// arguments remain in RouteOffsets, PrepareRoute and BoundedRoute below.
template <typename Launch>
RouteBuffers BuildRouteMetadata(const at::Tensor& input, const RouteLayout& layout,
                                const char* name, Launch launch) {
  c10::DeviceGuard guard(input.device());
  auto offsets = at::empty({layout.copies * (4 * layout.stride + layout.local)}, input.options().dtype(at::kLong));
  auto sizes = at::empty({layout.copies * 2 * layout.stride}, input.options());
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto run = [=]() -> int {
    launch(offsets, sizes, stream);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi(name, run);
  return {offsets, sizes};
}
RouteBuffers RouteOffsets(const at::Tensor& counts, int64_t rank, int64_t ub, int64_t hidden_size) {
  const auto g = CheckRouteLayout(counts, rank, ub, hidden_size, 0);
  return BuildRouteMetadata(counts, g, "HmcRouteOffsets", [=](const auto& offsets, const auto& sizes, void* stream) {
    auto launch = SelectUtility(counts.get_device(), HMC_UTILITY_ARCH22(HmcLaunchRouteMetadata),
                                HMC_UTILITY_ARCH35(HmcLaunchRouteMetadata));
    launch(2 * g.programs, stream, static_cast<uint8_t*>(counts.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
           static_cast<uint8_t*>(sizes.data_ptr()), g.peers, g.experts, rank, g.stride, g.group,
           g.programs, g.bytes, g.row_stride, hidden_size);
  });
}
PreparedRoute PrepareRoute(const at::Tensor& payload, int64_t rank, int64_t ub, int64_t hidden_size) {
  const auto g = CheckRouteLayout(payload, rank, ub, hidden_size, 3);
  c10::DeviceGuard guard(payload.device());
  auto summary = at::empty({g.peers, 8}, payload.options().dtype(at::kLong));
  auto buffers = BuildRouteMetadata(payload, g, "HmcPrepareRoute",
      [=](const auto& offsets, const auto& sizes, void* stream) {
    auto launch = SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchRoutePreparation),
                                HMC_UTILITY_ARCH35(HmcLaunchRoutePreparation));
    launch(2 * g.programs, stream, static_cast<uint8_t*>(payload.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
           static_cast<uint8_t*>(sizes.data_ptr()), static_cast<uint8_t*>(summary.data_ptr()), g.peers, g.experts,
           rank, g.stride, g.group, g.programs, g.bytes, g.row_stride, hidden_size);
  });
  return {std::get<0>(buffers), std::get<1>(buffers), summary};
}
void CheckIndexedRouteOperands(const at::Tensor& payload, const RouteLayout& g, int64_t workers,
    int64_t routes, int64_t layout_routes, int64_t wave_compute_rows, const c10::optional<at::Tensor>& ids,
    const c10::optional<at::Tensor>& probabilities, const c10::optional<at::Tensor>& mapping,
    const c10::optional<at::Tensor>& index_scratch) {
  TORCH_CHECK(UtilityDeviceAttribute<kNpuArchAttribute>(payload.get_device(), "architecture") == 3510,
              "Indexed route requires NPU_ARCH=3510");
  TORCH_CHECK(probabilities && mapping && index_scratch &&
              workers >= 2 && workers <= 64 && workers % 2 == 0, "invalid indexed route launch");
  const int64_t index_words = 8 * ((layout_routes + 7) / 8 * 8) +
      (wave_compute_rows ? 2 * g.experts : 3 * g.peers);
  TORCH_CHECK(index_words <= INT32_MAX, "indexed route layout exceeds int32 addressable words");
  TORCH_CHECK((ids->scalar_type() == at::kInt || ids->scalar_type() == at::kLong) &&
              probabilities->scalar_type() == at::kFloat && mapping->scalar_type() == at::kInt &&
              index_scratch->scalar_type() == at::kInt && ids->numel() == routes &&
              probabilities->numel() == routes && mapping->numel() == routes &&
              index_scratch->numel() >= index_words,
              "invalid indexed route operands");
  for (const auto* tensor : {&*ids, &*probabilities, &*mapping, &*index_scratch}) {
    TORCH_CHECK(tensor->device() == payload.device() && tensor->is_contiguous(),
                "indexed route operands must be contiguous on the routing device");
  }
}

void CheckBoundedRouteLimits(int64_t capacity, int64_t tokens, int64_t topk, int64_t hidden_size,
    int64_t experts, int64_t scratch_bytes, bool pull, bool indexed, int64_t wave_compute_rows,
    int64_t source_token_bound) {
  TORCH_CHECK(capacity > 0 && capacity <= INT32_MAX / hidden_size && tokens >= 0 &&
              tokens <= INT32_MAX / hidden_size && topk > 0 && topk <= experts &&
              tokens <= INT32_MAX / topk, "invalid device route capacity or input bound");
  TORCH_CHECK(scratch_bytes >= 0 && scratch_bytes <= INT32_MAX && scratch_bytes % 4 == 0,
              "invalid route scratch size");
  TORCH_CHECK(wave_compute_rows == 0 || (!pull && indexed && (wave_compute_rows == 256 || wave_compute_rows == 512)),
              "invalid indexed Push Wave row split");
  TORCH_CHECK(source_token_bound == 0 || (indexed && source_token_bound > 0 &&
              source_token_bound <= INT32_MAX / std::max(hidden_size, topk)),
              "invalid indexed source token bound");
}

std::vector<at::Tensor> BoundedRoute(const at::Tensor& payload, int64_t rank,
    int64_t ub, int64_t hidden_size, int64_t capacity, int64_t tokens, int64_t topk, int64_t scratch_bytes,
    const c10::optional<at::Tensor>& ids, const c10::optional<at::Tensor>& probabilities,
    const c10::optional<at::Tensor>& mapping, const c10::optional<at::Tensor>& index_scratch, int64_t workers,
    bool pull, int64_t wave_compute_rows, int64_t source_token_bound) {
  const auto g = CheckRouteLayout(payload, rank, ub, hidden_size, 3, true);
  CheckBoundedRouteLimits(capacity, tokens, topk, hidden_size, g.experts, scratch_bytes,
                          pull, ids.has_value(), wave_compute_rows, source_token_bound);
  const int64_t layout_routes = pull && source_token_bound ? source_token_bound * topk : tokens * topk;
  at::Tensor scratch;
  if (scratch_bytes) {
    scratch = at::empty({scratch_bytes}, payload.options().dtype(at::kByte));
  }
  if (ids) {
    CheckIndexedRouteOperands(payload, g, workers, tokens * topk, layout_routes, wave_compute_rows,
                              ids, probabilities, mapping, index_scratch);
  }
  auto buffers = BuildRouteMetadata(payload, g, ids ? "HmcBoundedIndexedRoute" : "HmcBoundedRoute",
      [=](const auto& offsets, const auto& sizes, void* stream) {
    if (ids) {
#if defined(HMC_UTILITY_ARCH3510)
      auto address = [](const at::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
      HmcLaunchBoundedIndexedRoute_arch3510(workers, stream, address(payload), address(offsets), address(sizes),
          g.peers, g.experts, rank, g.stride, g.group, g.programs, g.bytes, g.row_stride, hidden_size,
          capacity, tokens, topk, address(*ids), address(*probabilities), address(*mapping), address(*index_scratch),
          ids->scalar_type() == at::kLong, scratch_bytes ? address(scratch) : nullptr, scratch_bytes,
          wave_compute_rows, source_token_bound, layout_routes);
      return;
#else
      TORCH_CHECK(false, "Indexed route requires NPU_ARCH=3510");
#endif
    }
    auto launch = SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchBoundedRoute),
                                HMC_UTILITY_ARCH35(HmcLaunchBoundedRoute));
    launch(2 * g.programs, stream, static_cast<uint8_t*>(payload.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
           static_cast<uint8_t*>(sizes.data_ptr()), g.peers, g.experts, rank, g.stride, g.group,
           g.programs, g.bytes, g.row_stride, hidden_size, capacity, tokens, topk,
           scratch_bytes ? scratch.data_ptr<uint8_t>() : nullptr, scratch_bytes);
  });
  const auto& offsets = std::get<0>(buffers);
  const auto& sizes = std::get<1>(buffers);
  std::vector<at::Tensor> views;
  views.reserve(g.copies * 7 + (scratch_bytes != 0));
  for (int64_t unit = 0; unit < g.copies; ++unit) {
    const auto off = unit * (4 * g.stride + g.local), len = unit * 2 * g.stride;
    auto combine_source = offsets.narrow(0, off + 2 * g.stride, g.experts);
    auto combine_target = offsets.narrow(0, off + 3 * g.stride, g.experts);
    auto combine_size = sizes.narrow(0, len + g.stride, g.experts);
    views.push_back(pull ? combine_target : offsets.narrow(0, off, g.experts));
    views.push_back(pull ? combine_source : offsets.narrow(0, off + g.stride, g.experts));
    views.push_back(pull ? combine_size : sizes.narrow(0, len, g.experts));
    views.push_back(combine_source);
    views.push_back(combine_target);
    views.push_back(combine_size);
    views.push_back(offsets.narrow(0, off + 4 * g.stride, g.local));
  }
  if (scratch_bytes) views.push_back(scratch);
  return views;
}
std::vector<at::Tensor> MxSharedForwardBuffers(const at::Tensor& like,
    const std::vector<std::vector<int64_t>>& shapes, const std::vector<at::ScalarType>& dtypes) {
  TORCH_CHECK(shapes.size() == dtypes.size(), "shared forward buffers require one dtype per shape");
  const auto options = like.options();
  std::vector<at::Tensor> buffers;
  buffers.reserve(shapes.size());
  for (size_t i = 0; i < shapes.size(); ++i) {
    buffers.push_back(at::empty(shapes[i], options.dtype(dtypes[i])));
  }
  return buffers;
}
std::vector<at::Tensor> Bf16ForwardBuffers(const at::Tensor& like, int64_t rows,
                                         int64_t intermediate, bool include_dispatch) {
  TORCH_CHECK(like.dim() == 2 && rows >= 0 && intermediate > 0 && intermediate <= INT64_MAX / 2,
              "invalid BF16 forward buffer dimensions");
  TORCH_CHECK(like.scalar_type() == at::kBFloat16, "BF16 forward buffers require BF16 input");
  const auto options = like.options();
  std::vector<at::Tensor> result;
  if (include_dispatch) result.push_back(at::empty({rows, like.size(1)}, options));
  result.push_back(at::empty({rows, 2 * intermediate}, options));
  result.push_back(at::empty({rows, intermediate}, options));
  result.push_back(at::empty({rows, like.size(1)}, options));
  return result;
}
std::vector<at::Tensor> Bf16BackwardBuffers(const at::Tensor& like, const at::Tensor& weight1,
    const at::Tensor& weight2, int64_t rows, int64_t intermediate, bool include_dx,
    bool zero_weights, const std::optional<at::ScalarType> weight_grad_dtype) {
  TORCH_CHECK(like.dim() == 2 && rows >= 0 && intermediate > 0 && intermediate <= INT64_MAX / 2,
              "invalid BF16 backward buffer dimensions");
  TORCH_CHECK(like.scalar_type() == at::kBFloat16 && weight1.device() == like.device() &&
              weight2.device() == like.device(), "BF16 backward operands must share a device");
  const auto options = like.options();
  const auto dtype = weight_grad_dtype.value_or(weight1.scalar_type());
  auto first = zero_weights ? at::zeros_like(weight1, weight1.options().dtype(dtype))
                           : at::empty_like(weight1, weight1.options().dtype(dtype), at::MemoryFormat::Contiguous);
  auto second = zero_weights ? at::zeros_like(weight2, weight2.options().dtype(dtype))
                            : at::empty_like(weight2, weight2.options().dtype(dtype), at::MemoryFormat::Contiguous);
  std::vector<at::Tensor> result{first, second, at::empty({rows, intermediate}, options),
                                at::empty({rows, 2 * intermediate}, options)};
  if (include_dx) result.push_back(at::empty({rows, like.size(1)}, options));
  return result;
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("route_offsets(Tensor counts, int rank, int ub, int hidden_size=1) -> (Tensor, Tensor)");
  m.def("prepare_route(Tensor payload, int rank, int ub, int hidden_size) -> (Tensor, Tensor, Tensor)");
  m.def("bounded_route(Tensor payload, int rank, int ub, int hidden_size, "
         "int capacity, int tokens, int topk, int scratch_bytes=0, Tensor? ids=None, Tensor? probabilities=None, "
        "Tensor(a!)? mapping=None, Tensor(b!)? index_scratch=None, int workers=0, bool pull=True, "
    "int wave_compute_rows=0, int source_token_bound=0) -> Tensor[]");
  m.def("mx_shared_forward_buffers(Tensor like, int[][] shapes, ScalarType[] dtypes) -> Tensor[]");
  m.def("bf16_forward_buffers(Tensor like, int rows, int intermediate, bool include_dispatch) -> Tensor[]");
  m.def("bf16_backward_buffers(Tensor like, Tensor weight1, Tensor weight2, int rows, int intermediate, "
        "bool include_dx, bool zero_weights, ScalarType? weight_grad_dtype=None) -> Tensor[]");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("route_offsets", RouteOffsets);
  m.impl("prepare_route", PrepareRoute);
  m.impl("bounded_route", BoundedRoute);
  m.impl("mx_shared_forward_buffers", MxSharedForwardBuffers);
  m.impl("bf16_forward_buffers", Bf16ForwardBuffers);
  m.impl("bf16_backward_buffers", Bf16BackwardBuffers);
}
TORCH_LIBRARY_IMPL(hyper_multicore, CPU, m) {
  m.impl("bf16_forward_buffers", Bf16ForwardBuffers);
  m.impl("bf16_backward_buffers", Bf16BackwardBuffers);
}
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) {
  m.impl("bf16_forward_buffers", Bf16ForwardBuffers);
  m.impl("bf16_backward_buffers", Bf16BackwardBuffers);
}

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
  const int32_t device = tokens.get_device();
  const auto cores = UtilityDeviceAttribute<ACL_DEV_ATTR_VECTOR_CORE_NUM>(device, "vector-core count");
  auto stream = c10_npu::getCurrentNPUStream(device).stream(false);
  auto run = [=]() -> int {
    auto launch = SelectUtility(device, HMC_UTILITY_ARCH22(HmcLaunchPermuteFromMapping),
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

extern "C" void HmcLaunchCapacityReplicaPlan_arch2201(unsigned, void *, uint8_t *, uint8_t *, uint8_t *,
    uint8_t *, uint8_t *, uint8_t *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t);
extern "C" decltype(HmcLaunchCapacityReplicaPlan_arch2201) HmcLaunchCapacityReplicaPlan_arch3510;
extern "C" void HmcLaunchBoundedReplicaPlan_arch2201(unsigned, void *, uint8_t *, uint8_t *, uint8_t *,
    uint8_t *, uint8_t *, uint8_t *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
extern "C" void HmcLaunchBoundedReplicaPlan_arch3510(unsigned, void *, uint8_t *, uint8_t *, uint8_t *,
    uint8_t *, uint8_t *, uint8_t *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t);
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
  TORCH_CHECK(launch && UtilityDeviceAttribute<kNpuArchAttribute>(rows.get_device(), "architecture") == 3510, "Top8 rows require the A5 utility provider");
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

}  // namespace
extern "C" void HmcLaunchReplicaRouteMetadata_arch2201(unsigned blocks, void* stream, uint8_t* counts, uint8_t* offsets,
                                       uint8_t* sizes, uint8_t* summary, int32_t ep, int32_t experts,
                                       int32_t rank, int32_t stride, int32_t group,
                                       int32_t programs, int32_t bytes, int32_t row_stride, int32_t hidden_size,
                                       int32_t max_source_tokens, int32_t max_receive_rows, int32_t top_k,
                                       int32_t receive_percent);
extern "C" void HmcLaunchReplicaRouteMetadata_arch3510(unsigned blocks, void* stream, uint8_t* counts, uint8_t* offsets,
                                       uint8_t* sizes, uint8_t* summary, int32_t ep, int32_t experts,
                                       int32_t rank, int32_t stride, int32_t group,
                                       int32_t programs, int32_t bytes, int32_t row_stride, int32_t hidden_size,
                                       int32_t max_source_tokens, int32_t max_receive_rows, int32_t top_k,
                                       int32_t receive_percent);
extern "C" decltype(HmcLaunchReplicaRouteMetadata_arch2201) HmcLaunchParallelRouteMetadata_arch2201;
extern "C" decltype(HmcLaunchReplicaRouteMetadata_arch3510) HmcLaunchParallelRouteMetadata_arch3510;
extern "C" void HmcLaunchLogicalRouteMetadata_arch2201(
    unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, uint8_t*, int32_t, int32_t);
extern "C" decltype(HmcLaunchLogicalRouteMetadata_arch2201) HmcLaunchLogicalRouteMetadata_arch3510;
namespace {
struct RouteBounds {
  int64_t max_source_tokens = 0;
  int64_t max_receive_rows = 0;
  int64_t top_k = 0;
  int64_t receive_percent = 0;
};

void CheckReceivePercent(int64_t percent, int64_t peers, int64_t source_cap, int64_t top_k) {
  TORCH_CHECK(percent == 0 || (percent >= 100 && percent <= INT32_MAX &&
                               source_cap <= INT32_MAX / top_k / peers),
              "invalid replica receive percentage or group row bound");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> RouteMetadata(const at::Tensor& counts, int64_t rank, int64_t ub,
                                                          int64_t hidden_size, bool include_summary,
                                                          RouteBounds bounds = {}, bool parallel = false,
                                                          const at::Tensor& logical_map = {}, int32_t bands = 0,
                                                          int32_t slots = 0) {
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
    CheckReceivePercent(bounds.receive_percent, p, bounds.max_source_tokens, bounds.top_k);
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
              bounds.max_source_tokens, bounds.max_receive_rows, bounds.top_k, bounds.receive_percent,
              static_cast<uint8_t*>(logical_map.data_ptr()), bands, slots);
      return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    }
    auto launch = parallel ?
        SelectUtility(counts.get_device(), HMC_UTILITY_ARCH22(HmcLaunchParallelRouteMetadata),
                      HMC_UTILITY_ARCH35(HmcLaunchParallelRouteMetadata)) :
        SelectUtility(counts.get_device(), HMC_UTILITY_ARCH22(HmcLaunchReplicaRouteMetadata),
                      HMC_UTILITY_ARCH35(HmcLaunchReplicaRouteMetadata));
    launch(blocks, stream, static_cast<uint8_t*>(counts.data_ptr()), static_cast<uint8_t*>(offsets.data_ptr()),
           static_cast<uint8_t*>(sizes.data_ptr()), aux.defined() ? static_cast<uint8_t*>(aux.data_ptr()) : nullptr,
           p, e, rank, stride, group, programs, bytes, row_stride, hidden_size,
           bounds.max_source_tokens, bounds.max_receive_rows, bounds.top_k, bounds.receive_percent);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  at_npu::native::OpCommand::RunOpApi(parallel ? "HmcParallelRouteOffsets" : "HmcRouteOffsets", run);
  return {offsets, sizes, include_summary ? aux : at::Tensor()};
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
    int64_t max_source_tokens, int64_t max_receive_rows, int64_t top_k, int64_t receive_percent) {
  TORCH_CHECK(max_receive_rows > 0, "bounded route requires a positive receive limit");
  auto [offsets, sizes, unused] = RouteMetadata(payload, rank, ub, hidden_size, false,
                                                {max_source_tokens, max_receive_rows, top_k, receive_percent}, Parallel);
  return {offsets, sizes};
}

template <bool Parallel, bool Split = false, bool Search = false, bool Spread = false>
std::tuple<OptionalTensor, OptionalTensor, OptionalTensor> PlanReplicaRows(
    const at::Tensor& payload, const at::Tensor& nodes, const at::Tensor& edges,
    int64_t rank, int64_t ub, int64_t cap, int64_t source_cap, int64_t top_k, int64_t receive_percent,
    int64_t slots) {
  TORCH_CHECK(payload.dim() == 2 && payload.is_contiguous() && payload.scalar_type() == at::kInt,
              "bounded replica planning needs a contiguous INT32 count wire");
  const auto peers = payload.size(0), experts = payload.size(1) - 3;
  TORCH_CHECK(peers > 1 && experts >= peers && experts % peers == 0 && rank >= 0 && rank < peers &&
                  cap > 0 && cap <= INT32_MAX && source_cap > 0 && source_cap <= INT32_MAX &&
                  top_k > 0 && top_k <= experts,
              "invalid bounded replica topology");
  CheckReceivePercent(receive_percent, peers, source_cap, top_k);
  TORCH_CHECK(nodes.dim() == 1 && nodes.size(0) == peers && edges.dim() == 2 &&
                  edges.size(0) == peers && edges.size(1) == peers &&
                  nodes.is_contiguous() && edges.is_contiguous() &&
                  nodes.scalar_type() == at::kInt && edges.scalar_type() == at::kInt &&
                  nodes.device() == payload.device() && edges.device() == payload.device(),
              "replica node and MTE tables must be contiguous INT32 on the route device");
  const auto aligned = [](int64_t value) { return (value + 7) / 8 * 8; };
  TORCH_CHECK(slots >= 0 && slots <= experts / peers && (!slots || (Split && !Search && receive_percent)),
              "invalid device replica slot budget");
  const auto columns = experts + peers * (slots ? slots : 1);
  TORCH_CHECK(columns <= INT32_MAX / peers - 18, "replica table exceeds INT32");
  const auto width = columns + 3;
  const auto shared = aligned(experts) + aligned(edges.numel()) + 6 * aligned(peers);
  const auto full = shared + aligned(payload.numel()) + aligned(peers * width) + aligned(3 * experts);
  // A compact launch streams one source at a time and returns the retained
  // prefix per guest. The device tensor renderer expands these into the wire.
  const bool compact = !Parallel && full * 4 > ub / 4 * 3;
  const auto decision = shared + aligned(experts + 3) + aligned(3 * peers) + 3 * aligned(peers * slots);
  constexpr int64_t fields = Split ? 5 : 3;
  const auto render = aligned(experts + 3) + aligned(experts) + 2 * aligned(peers) +
                      aligned(width) + aligned(fields * experts) + (Spread || slots ? 8 * peers : 0) +
                      (slots ? aligned(width) + aligned(columns) : 0);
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
  // The two private interval planes are never visible to the runtime.
  auto copies = slots ? at::empty({3 * aligned(peers * slots)}, payload.options())
                            .narrow(0, 0, peers * slots).view({peers, slots}) :
                        at::empty({peers, 1}, payload.options());
  at::Tensor mapping;
  static_assert(!Search || (Parallel && Split));
  static_assert(!Spread || (Parallel && Split && !Search));
  constexpr unsigned trials = Search ? 32 : 0;
  if constexpr (Parallel) {
    // A trial owns its copies, K64 cut points and one score cache line.
    // Keep all scratch outside the logical source map visible to callers.
    const auto stride = (peers + 15) / 16 * 16;
    const auto scratch = slots ? 2 * stride + (Spread ? 8 * peers * peers : 0) :
                         Spread ? stride + 8 * peers * peers :
                         Search ? stride + trials * (2 * stride + 16) : peers;
    // All remote source offsets must see that source's owner/guest orientation.
    const auto map_width = slots ? columns : fields * experts;
    const auto map_words = (Spread || slots ? peers : 1) * ((map_width + 15) / 16 * 16) + scratch;
    wire = wire.narrow(1, 0, width);
    mapping = at::empty({map_words}, payload.options());
    if (!slots) mapping = mapping.narrow(0, 0, fields * experts).view({fields, experts});
  } else {
    mapping = compact ? at::empty({peers}, payload.options()) : at::empty({3, experts}, payload.options());
  }
  const auto stream = c10_npu::getCurrentNPUStream().stream(false);
  auto run = [=]() -> int {
    if (slots) {
      auto elastic = SelectUtility(payload.get_device(), HMC_UTILITY_ARCH22(HmcLaunchCapacityReplicaPlan),
                                   HMC_UTILITY_ARCH35(HmcLaunchCapacityReplicaPlan));
      elastic((experts + 15) / 16, stream, static_cast<uint8_t*>(payload.data_ptr()),
              static_cast<uint8_t*>(nodes.data_ptr()), static_cast<uint8_t*>(edges.data_ptr()),
              static_cast<uint8_t*>(wire.data_ptr()), static_cast<uint8_t*>(copies.data_ptr()),
              static_cast<uint8_t*>(mapping.data_ptr()), peers, experts / peers, rank, cap, source_cap, top_k,
              receive_percent, words * 4, slots, Spread);
      return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
    }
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
           peers, experts / peers, rank, cap, source_cap, top_k, receive_percent, words * 4);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
  };
  const char* name = Search ? "HmcSearchReplicaPlan" :
      (Split ? "HmcSplitReplicaPlan" : (Parallel ? "HmcParallelReplicaPlan" : "HmcBoundedReplicaPlan"));
  at_npu::native::OpCommand::RunOpApi(name, run);
  if (compact) return {std::nullopt, copies, mapping};
  return {wire, copies, mapping};
}

template <bool Parallel, bool Split = false, bool Search = false, bool Spread = false>
std::tuple<OptionalTensor, OptionalTensor, OptionalTensor> BoundedReplicaPlan(
    const at::Tensor& payload, const at::Tensor& nodes, const at::Tensor& edges,
    int64_t rank, int64_t ub, int64_t cap, int64_t source_cap, int64_t top_k, int64_t receive_percent) {
  return PlanReplicaRows<Parallel, Split, Search, Spread>(payload, nodes, edges, rank, ub, cap, source_cap, top_k,
                                                         receive_percent, 0);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> CapacityReplicaRoute(
    const at::Tensor& payload, const at::Tensor& nodes, const at::Tensor& edges,
    int64_t rank, int64_t ub, int64_t cap, int64_t source_cap, int64_t top_k, int64_t hidden_size,
    int64_t receive_percent, int64_t slots, bool prefix) {
  TORCH_CHECK(slots > 0, "capacity repair needs guest slots");
  auto plan = prefix ? PlanReplicaRows<true, true, false, true> : PlanReplicaRows<true, true>;
  auto [wire, copies, map] = plan(payload, nodes, edges, rank, ub, cap, source_cap, top_k, receive_percent, slots);
  auto [offsets, sizes, unused] = RouteMetadata(*wire, rank, ub, hidden_size, false,
                                                {source_cap, cap, top_k, receive_percent}, true, *map,
                                                prefix ? 2 : 0, slots);
  return {*wire, *copies, offsets, sizes};
}

// Keep the source order private to this invocation. The offset kernel can
// only consume the validated plan which generated its own physical wire.
template <bool Search, int32_t Bands = 0, bool Spread = false>
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> LogicalReplicaRoute(
    const at::Tensor& payload, const at::Tensor& nodes, const at::Tensor& edges,
    int64_t rank, int64_t ub, int64_t cap, int64_t source_cap, int64_t top_k, int64_t hidden_size,
    int64_t receive_percent) {
  auto [wire, copies, map] =
      BoundedReplicaPlan<true, true, Search, Spread>(payload, nodes, edges, rank, ub, cap, source_cap, top_k,
                                                    receive_percent);
  auto [offsets, sizes, unused] = RouteMetadata(*wire, rank, ub, hidden_size, false,
                                                {source_cap, cap, top_k, receive_percent}, true, *map, Bands);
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
  m.def("route_offsets_and_summary(Tensor payload, int rank, int ub, int hidden_size) -> "
        "(Tensor?, Tensor?, Tensor?)");
  m.def("bounded_route_offsets(Tensor payload, int rank, int ub, int hidden_size, "
        "int max_source_tokens, int max_receive_rows, int top_k, int receive_percent=0) -> (Tensor, Tensor)");
  m.def("parallel_bounded_route_offsets(Tensor payload, int rank, int ub, int hidden_size, "
        "int max_source_tokens, int max_receive_rows, int top_k, int receive_percent=0) -> (Tensor, Tensor)");
  m.def("bounded_replica_plan_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int receive_percent=0) -> (Tensor?, Tensor?, Tensor?)");
  m.def("parallel_replica_plan_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int receive_percent=0) -> (Tensor?, Tensor?, Tensor?)");
  m.def("split_replica_plan_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int receive_percent=0) -> (Tensor?, Tensor?, Tensor?)");
  m.def("capacity_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent, int slots, bool prefix) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("logical_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent=0) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("searched_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent=0) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("banded_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent=0) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("spread_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent=0) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("spread_banded_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent=0) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
  m.def("prefixed_replica_route_k64(Tensor payload, Tensor nodes, Tensor edges, int rank, int ub, int cap, "
        "int max_source_tokens, int top_k, int hidden_size, int receive_percent=0) "
        "-> (Tensor, Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("route_offsets_and_summary", RouteOffsetsAndSummary);
  m.impl("bounded_route_offsets", BoundedRouteOffsets<false>);
  m.impl("parallel_bounded_route_offsets", BoundedRouteOffsets<true>);
  m.impl("bounded_replica_plan_k64", BoundedReplicaPlan<false>);
  m.impl("parallel_replica_plan_k64", BoundedReplicaPlan<true>);
  m.impl("split_replica_plan_k64", (BoundedReplicaPlan<true, true>));
  m.impl("capacity_replica_route_k64", CapacityReplicaRoute);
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
TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("mx_top8_rows(Tensor rows, Tensor mapping, bool expand) -> Tensor");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) { m.impl("mx_top8_rows", &TopEightNpu); }
TORCH_LIBRARY_IMPL(hyper_multicore, Meta, m) { m.impl("mx_top8_rows", &TopEightMeta); }
