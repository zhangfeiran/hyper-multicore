// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Execute the production RouteOffsets callback with host-only launch failures.
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "ATen/ATen.h"
#include "ATen/core/dispatch/Dispatcher.h"

namespace launch_test {
int injected_status = 0;
int last_status = 0;
int npu_arch = 2201;
int selected_arch = 0;
int callback_status = -1;
int launch_calls = 0;
int status_reads = 0;
int forwarded_compute_rows = 0;
int forwarded_source_token_bound = 0;
}  // namespace launch_test

static void RecordLaunch(int arch) {
  launch_test::selected_arch = arch;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchTopEight_arch3510(unsigned blocks, void*, uint8_t* output, uint8_t* rows,
                                           uint8_t* mapping, uint32_t tokens, uint32_t words, bool expand) {
  if (!output || !rows || !mapping || tokens != (expand ? 41U : 3U) || blocks != (expand ? 40U : 3U) ||
      (expand ? (words != 128 && words != 2640) : words != 64)) {
    throw std::logic_error("unexpected Top8 launch");
  }
  RecordLaunch(3510);
}

extern "C" void HmcLaunchReplicaRouteMetadata_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                       int32_t, int32_t, int32_t,
                                       int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                       int32_t source, int32_t bound, int32_t top_k, int32_t percent) {
  if (source || bound || top_k || percent) throw std::logic_error("unexpected bounds for route_offsets");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchReplicaRouteMetadata_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                       int32_t, int32_t, int32_t,
                                       int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
                                       int32_t source, int32_t bound, int32_t top_k, int32_t percent) {
  if (source || bound || top_k || percent) throw std::logic_error("unexpected bounds for route_offsets");
  RecordLaunch(3510);
}

static void CheckStripes(int arch, uint8_t* rows, int32_t ep, int32_t e, int32_t bytes,
                         int32_t row_stride, int32_t source, int32_t bound, int32_t top_k) {
  // EP64 x 13 needs over 200 KiB if every block loads the entire table.
  if (!rows || ep != 64 || e != 832 || row_stride != 848 || bytes != (1024 + 3 * 832 + 4 * 16) * 4 ||
      source != 4096 || bound != 65536 || top_k != 8) throw std::logic_error("wrong stripe geometry");
  RecordLaunch(arch);
}

extern "C" void HmcLaunchParallelRouteMetadata_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t* rows,
    int32_t ep, int32_t e, int32_t, int32_t, int32_t, int32_t, int32_t bytes, int32_t stride,
    int32_t, int32_t source, int32_t bound, int32_t top_k, int32_t percent) {
  if (percent != 175) throw std::logic_error("wrong stripe receive percentage");
  CheckStripes(2201, rows, ep, e, bytes, stride, source, bound, top_k);
}

extern "C" void HmcLaunchParallelRouteMetadata_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t* rows,
    int32_t ep, int32_t e, int32_t, int32_t, int32_t, int32_t, int32_t bytes, int32_t stride,
    int32_t, int32_t source, int32_t bound, int32_t top_k, int32_t percent) {
  if (percent != 175) throw std::logic_error("wrong stripe receive percentage");
  CheckStripes(3510, rows, ep, e, bytes, stride, source, bound, top_k);
}

static void CheckLogical(int arch, uint8_t* rows, int ep, int e, int bytes, int stride, uint8_t* map, int bands, int slots) {
  if (!map || !rows || ep != 64) throw std::logic_error("missing logical stripes");
  if (slots) {
    if (e != 512 || stride != 528 || slots != 2 || bands != 2 ||
        bytes != (8 + 520 + 2 * 448 + 3 * 576 + 4 * 8) * 4)
      throw std::logic_error("wrong multi-slot stripe geometry");
    RecordLaunch(arch);
    return;
  }
  if (e != 448 || stride != 464 ||
      bytes != (8 + 456 + 2 * 384 + 3 * (bands ? 512 : 448) + 4 * 8) * 4)
    throw std::logic_error("wrong logical stripes");
  RecordLaunch(arch);
}

extern "C" void HmcLaunchLogicalRouteMetadata_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t* rows,
    int32_t ep, int32_t e, int32_t, int32_t, int32_t, int32_t, int32_t bytes, int32_t stride,
    int32_t, int32_t, int32_t, int32_t, int32_t percent, uint8_t* map, int32_t bands, int32_t slots) {
  if (percent != 200) throw std::logic_error("wrong logical receive percentage");
  CheckLogical(2201, rows, ep, e, bytes, stride, map, bands, slots);
}

extern "C" void HmcLaunchLogicalRouteMetadata_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t* rows,
    int32_t ep, int32_t e, int32_t, int32_t, int32_t, int32_t, int32_t bytes, int32_t stride,
    int32_t, int32_t, int32_t, int32_t, int32_t percent, uint8_t* map, int32_t bands, int32_t slots) {
  if (percent != 200) throw std::logic_error("wrong logical receive percentage");
  CheckLogical(3510, rows, ep, e, bytes, stride, map, bands, slots);
}

extern "C" void HmcLaunchMxRouteSummary_arch3510(unsigned, void*, const int32_t*, int64_t*, uint32_t, uint32_t, bool) {
  throw std::logic_error("unexpected standalone summary for route_offsets");
}

extern "C" void HmcLaunchBoundedReplicaPlan_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
                                                  uint8_t*, uint8_t*, uint8_t*,
                                                  int32_t, int32_t home, int32_t, int32_t,
                                                  int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (home != 1) throw std::logic_error("expected one home expert per rank");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchBoundedReplicaPlan_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
                                                  uint8_t*, uint8_t*, uint8_t*,
                                                  int32_t, int32_t home, int32_t, int32_t,
                                                  int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (home != 1) throw std::logic_error("expected one home expert per rank");
  RecordLaunch(3510);
}

extern "C" void HmcLaunchParallelReplicaPlan_arch2201(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (blocks != 24) throw std::logic_error("expected 24 expert stripes");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchParallelReplicaPlan_arch3510(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (blocks != 24) throw std::logic_error("expected 24 expert stripes");
  RecordLaunch(3510);
}

extern "C" void HmcLaunchSplitReplicaPlan_arch2201(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (blocks != 24) throw std::logic_error("expected split expert stripes");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchSplitReplicaPlan_arch3510(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (blocks != 24) throw std::logic_error("expected split expert stripes");
  RecordLaunch(3510);
}

extern "C" void HmcLaunchCapacityReplicaPlan_arch2201(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent,
    int32_t, int32_t slots, int32_t spread) {
  if (blocks != 24 || percent != 200 || slots != 2 || spread != 1)
    throw std::logic_error("wrong capacity plan");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchCapacityReplicaPlan_arch3510(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent,
    int32_t, int32_t slots, int32_t spread) {
  if (blocks != 24 || percent != 200 || slots != 2 || spread != 1)
    throw std::logic_error("wrong capacity plan");
  RecordLaunch(3510);
}

extern "C" void HmcLaunchSpreadReplicaPlan_arch2201(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (blocks != 24) throw std::logic_error("expected spread expert stripes");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchSpreadReplicaPlan_arch3510(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (blocks != 24) throw std::logic_error("expected spread expert stripes");
  RecordLaunch(3510);
}

extern "C" void HmcLaunchSearchReplicaPlan_arch2201(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (blocks != 32) throw std::logic_error("expected 32 independent replica trials");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchSearchReplicaPlan_arch3510(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t percent, int32_t) {
  if (percent != 200) throw std::logic_error("wrong planner receive percentage");
  if (blocks != 32) throw std::logic_error("expected 32 independent replica trials");
  RecordLaunch(3510);
}

extern "C" void HmcLaunchReplicaSlotIds_arch2201(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t experts, int32_t home, int32_t entries, int32_t tile, int32_t fields, bool wide) {
  if (fields != 3) throw std::logic_error("expected one cut");
  if (blocks != 64 || experts != 384 || home != 6 || entries != 32769 || tile != 512 || !wide)
    throw std::logic_error("unexpected replica slot geometry");
  RecordLaunch(2201);
}

extern "C" void HmcLaunchReplicaSlotIds_arch3510(unsigned blocks, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t experts, int32_t home, int32_t entries, int32_t tile, int32_t fields, bool wide) {
  if (fields != 5) throw std::logic_error("expected two cuts");
  if (blocks != 64 || experts != 384 || home != 6 || entries != 32769 || tile != 512 || !wide)
    throw std::logic_error("unexpected replica slot geometry");
  RecordLaunch(3510);
}

extern "C" void HmcLaunchRouteMetadata_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
                                       int32_t, int32_t, int32_t,
                                       int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {
  launch_test::selected_arch = 2201;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchRouteMetadata_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
                                       int32_t, int32_t, int32_t,
                                       int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {
  launch_test::selected_arch = 3510;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchRoutePreparation_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {
  launch_test::selected_arch = 2201;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}
extern "C" void HmcLaunchRoutePreparation_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t) {
  launch_test::selected_arch = 3510;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchBoundedRoute_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, int32_t) {
  launch_test::selected_arch = 2201;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}
extern "C" void HmcLaunchBoundedRoute_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, int32_t) {
  launch_test::selected_arch = 3510;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

extern "C" void HmcLaunchBoundedIndexedRoute_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int64_t, int32_t, int32_t,
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, int32_t, uint8_t*, int32_t,
    int32_t compute_rows, int32_t source_token_bound) {
  launch_test::selected_arch = 3510;
  launch_test::forwarded_compute_rows = compute_rows;
  launch_test::forwarded_source_token_bound = source_token_bound;
  ++launch_test::launch_calls;
  launch_test::last_status = launch_test::injected_status;
}

void CheckForwardAllocations() {
  const auto options = at::TensorOptions().dtype(at::kBFloat16);
  auto like = at::empty({7, 4}, options);
  using Forward = std::vector<at::Tensor>(const at::Tensor&, int64_t, int64_t, bool);
  auto forward = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::bf16_forward_buffers", "")
                     .typed<Forward>();
  for (const int64_t rows : {0, 3, 9}) {
    for (const bool dispatch : {false, true}) {
      const auto values = forward.call(like, rows, 8, dispatch);
      TORCH_CHECK(values.size() == (dispatch ? 4 : 3), "wrong forward allocation count");
      const auto index = dispatch ? 1 : 0;
      TORCH_CHECK(values[index].size(0) == rows && values[index].size(1) == 16 &&
                  values[index + 1].size(0) == rows && values[index + 1].size(1) == 8 &&
                  values[index + 2].size(0) == rows && values[index + 2].size(1) == 4,
                  "forward allocations do not match actual received rows");
      for (const auto& value : values) {
        TORCH_CHECK(value.storage().nbytes() == value.numel() * value.element_size(), "unexpected capacity slack");
      }
    }
  }
  const auto previous = forward.call(like, 3, 8, true);
  previous[0].fill_(2);
  const auto next = forward.call(like, 3, 8, true);
  next[0].fill_(5);
  TORCH_CHECK(previous[0].eq(2).all().item<bool>(), "a later invocation overwrote saved expert input");
}

void CheckBackwardAllocations() {
  const auto options = at::TensorOptions().dtype(at::kBFloat16);
  auto like = at::empty({7, 4}, options);
  auto first = at::empty({2, 16, 4}, options), second = at::empty({2, 4, 8}, options);
  using Backward = std::vector<at::Tensor>(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      int64_t, int64_t, bool, bool, std::optional<at::ScalarType>);
  auto backward = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::bf16_backward_buffers", "")
                      .typed<Backward>();
  const auto gradients = backward.call(like, first, second, 3, 8, true, true, at::kFloat);
  TORCH_CHECK(gradients.size() == 5 && gradients[0].scalar_type() == at::kFloat &&
              gradients[0].eq(0).all().item<bool>() && gradients[1].eq(0).all().item<bool>() &&
              gradients[2].size(0) == 3 && gradients[3].size(0) == 3 && gradients[4].size(0) == 3,
              "backward allocation or zero-initialization mismatch");
}

extern "C" void HmcLaunchZeroCold_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, int64_t, int64_t, int64_t) {
  launch_test::selected_arch = 2201;
  throw std::logic_error("unexpected cold-gradient launch");
}

extern "C" void HmcLaunchZeroCold_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, int64_t, int64_t, int64_t) {
  launch_test::selected_arch = 3510;
  throw std::logic_error("unexpected cold-gradient launch");
}

extern "C" void HmcLaunchPermuteFromMapping_arch2201(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                            int64_t, int64_t, int64_t) {
  launch_test::selected_arch = 2201;
  throw std::logic_error("unexpected permutation launch");
}

extern "C" void HmcLaunchPermuteFromMapping_arch3510(unsigned, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                            int64_t, int64_t, int64_t) {
  launch_test::selected_arch = 3510;
  throw std::logic_error("unexpected permutation launch");
}

void CheckRouteLaunch(const std::string& mode) {
  auto counts = at::zeros({2, 4}, at::TensorOptions().dtype(at::kInt));
  if (mode == "bounded" || mode == "indexed") {
    using Optional = std::optional<at::Tensor>;
    using Route = std::vector<at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t,
                                          int64_t, int64_t, const Optional&, const Optional&, const Optional&,
                                          const Optional&, int64_t, bool, int64_t, int64_t);
    auto route = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::bounded_route", "").typed<Route>();
    auto payload = at::zeros({2, 7}, counts.options());
    const bool indexed = mode == "indexed";
    Optional ids, probabilities, mapping, index;
    if (indexed) {
      ids = at::zeros({256}, counts.options());
      probabilities = at::zeros({256}, counts.options().dtype(at::kFloat));
      mapping = at::zeros({256}, counts.options());
      index = at::zeros({8 * 256 + 2 * 4}, counts.options());
    }
    auto views = route.redispatch(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), payload,
                                  0, 262144, 128, 384, 128, 2, 0,
                                  ids, probabilities, mapping, index, indexed ? 8 : 0, !indexed, indexed ? 256 : 0,
                                  indexed ? 192 : 0);
    TORCH_CHECK(views.size() == 14 && views[6].numel() == 2 && views[13].numel() == 2,
                "bounded route must return row and element views");
    if (indexed) {
      TORCH_CHECK(launch_test::forwarded_compute_rows == 256 && launch_test::forwarded_source_token_bound == 192 &&
                  views[0].data_ptr() != views[4].data_ptr(),
                  "indexed Push must use Dispatch offsets and forward the Wave row split and source bound");
    } else {
      TORCH_CHECK(views[0].data_ptr() == views[4].data_ptr() && views[1].data_ptr() == views[3].data_ptr() &&
                  views[2].data_ptr() == views[5].data_ptr(), "Pull metadata aliases changed");
    }
  } else if (mode == "prepare") {
    using Route = std::tuple<at::Tensor, at::Tensor, at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t);
    auto route = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::prepare_route", "").typed<Route>();
    auto payload = at::zeros({2, 7}, counts.options());
    route.redispatch(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), payload, 0, 262144, 128);
  } else {
    using Route = std::tuple<at::Tensor, at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t);
    auto route = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::route_offsets", "").typed<Route>();
    route.redispatch(c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), counts, 0, 262144, 128);
  }
}

int main(int argc, char** argv) {
  if (argc != 4) {
    return 2;
  }
  launch_test::injected_status = std::stoi(argv[1]);
  launch_test::npu_arch = std::stoi(argv[2]);
  CheckForwardAllocations();
  CheckBackwardAllocations();
  const std::string operation(argv[3]);
  const bool top8 = operation == "reduce" || operation == "expand" || operation == "packet";
  const bool supported = (!top8 && launch_test::npu_arch == 2201) || launch_test::npu_arch == 3510;
  bool raised = false;
  try {
    const auto options = at::TensorOptions().dtype(at::kInt);
    const auto key = c10::DispatchKeySet(c10::DispatchKey::PrivateUse1);
    const bool split = std::string(argv[3]) == "split";
    const bool parallel = std::string(argv[3]) == "parallel" || split;
    const bool search = std::string(argv[3]) == "search";
    const bool spread = std::string(argv[3]) == "spread" || std::string(argv[3]) == "spread_bands";
    const bool bands = std::string(argv[3]) == "bands" || std::string(argv[3]) == "spread_bands";
    if (operation == "route" || operation == "indexed" || operation == "prepare" || operation == "bounded") {
      CheckRouteLaunch(operation);
    } else if (top8) {
      using Transform = at::Tensor(const at::Tensor&, const at::Tensor&, bool);
      auto op = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::mx_top8_rows", "")
                    .typed<Transform>();
      const bool expand = operation != "reduce";
      const bool packet = operation == "packet";
      const int tokens = expand ? 41 : 3;
      const int width = packet ? 5280 : (expand ? 128 : 64);
      auto rows = at::empty({tokens * (expand ? 1 : 8), width}, packet ? at::kChar : at::kBFloat16);
      auto result = op.redispatch(key, rows, at::zeros({tokens * 8}, options), expand);
      if (result.size(0) != tokens * (expand ? 8 : 1) || result.size(1) != width ||
          result.scalar_type() != rows.scalar_type()) return 12;
    } else if (operation == "capacity") {
      using Capacity = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(
          const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t,
          int64_t, int64_t, int64_t, bool);
      auto op = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::capacity_replica_route_k64", "")
                    .typed<Capacity>();
      auto [wire, copies, off, sz] = op.redispatch(key, at::zeros({64, 387}, options), at::zeros({64}, options),
          at::ones({64, 64}, options), 0, 253952, 65536, 4096, 8, 5120, 200, 2, true);
      if (wire.size(1) != 515 || copies.size(0) != 64 || copies.size(1) != 2 ||
          off.numel() != 2 * (4 * 576 + 8) || sz.numel() != 4 * (576 + 64 * 8)) return 13;
    } else if (std::string(argv[3]) == "logical" || search || bands || spread) {
      using Ordered = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(
          const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t,
          int64_t, int64_t);
      auto name = spread && bands ? "hyper_multicore::spread_banded_replica_route_k64" :
                  spread ? "hyper_multicore::spread_replica_route_k64" :
                  bands ? "hyper_multicore::banded_replica_route_k64" :
                  search ? "hyper_multicore::searched_replica_route_k64" : "hyper_multicore::logical_replica_route_k64";
      auto op = c10::Dispatcher::singleton().findSchemaOrThrow(name, "").typed<Ordered>();
      auto [wire, copies, off, sz] = op.redispatch(key, at::zeros({64, 387}, options), at::zeros({64}, options),
          at::ones({64, 64}, options), 0, 253952, 65536, 4096, 8, 5120, 200);
      const int stride = bands ? 512 : 448;
      if (wire.size(1) != 451 || copies.numel() != 64 || off.numel() != 2 * (4 * stride + 7) ||
          sz.numel() != 4 * stride) return 11;
    } else if (std::string(argv[3]) == "ids") {
      using Slots = at::Tensor(const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t);
      auto slots = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::replica_slot_ids", "").typed<Slots>();
      const auto map = at::zeros({launch_test::npu_arch == 3510 ? 5 : 3, 384}, options);
      const auto empty = at::empty({0}, options);
      if (slots.redispatch(key, empty, empty, map, 6, 253952).numel() != 0) return 12;
      const auto input = at::zeros({32769}, options);
      auto out = slots.redispatch(key, input.to(at::kLong), input, map, 6, 253952);
      if (out.numel() != 32769 || out.scalar_type() != at::kInt) return 13;
    } else if (std::string(argv[3]) == "offsets") {
      using Route = std::tuple<at::Tensor, at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t,
                                                       int64_t, int64_t, int64_t, int64_t);
      auto route = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::parallel_bounded_route_offsets", "")
                       .typed<Route>();
      auto wire = at::zeros({64, 848}, options).narrow(1, 0, 835);
      auto [offsets, sizes] = route.redispatch(key, wire, 63, 32768, 5120, 4096, 65536, 8, 175);
      if (offsets.numel() != 2 * (4 * 832 + 13) || sizes.numel() != 4 * 832) return 11;
    } else if (std::string(argv[3]) == "replica" || parallel) {
      using Output = std::tuple<c10::optional<at::Tensor>, c10::optional<at::Tensor>, c10::optional<at::Tensor>>;
      using Plan = Output(const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t,
                          int64_t, int64_t, int64_t, int64_t, int64_t);
      auto name = parallel ? "hyper_multicore::parallel_replica_plan_k64" : "hyper_multicore::bounded_replica_plan_k64";
      if (split) name = "hyper_multicore::split_replica_plan_k64";
      auto plan = c10::Dispatcher::singleton().findSchemaOrThrow(name, "").typed<Plan>();
      const auto peers = parallel ? 64 : 2;
      auto [wire, copies, map] = plan.redispatch(key, at::zeros({peers, parallel ? 387 : 5}, options),
          at::zeros({peers}, options), at::ones({peers, peers}, options), 0, 253952, 32, 16, 1, 200);
      if (parallel && (!wire || wire->size(1) != 451 || wire->stride(0) != 464 ||
                       !copies || copies->numel() != 64 || !map || map->numel() != (split ? 5 : 3) * 384)) return 10;
    } else {
      using Route = std::tuple<at::Tensor, at::Tensor>(const at::Tensor&, int64_t, int64_t, int64_t);
      auto route = c10::Dispatcher::singleton().findSchemaOrThrow("hyper_multicore::route_offsets", "")
                       .typed<Route>();
      route.redispatch(key, at::zeros({2, 4}, options), 0, 262144, 128);
    }
  } catch (const c10::Error& error) {
    const auto message = top8 ? "Top8 rows require the A5 utility provider"
                              : "unsupported NPU architecture for MoE utility";
    if (!supported && std::string(error.what()).find(message) != std::string::npos &&
        launch_test::launch_calls == 0 && launch_test::status_reads == 0) {
      return 0;
    }
    std::cerr << error.what() << '\n';
    return 1;
  } catch (const std::runtime_error& error) {
    raised = true;
    if (std::string(error.what()) != "launch status " + std::to_string(launch_test::injected_status)) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
  const bool ordered = operation == "capacity" || operation == "logical" || std::string(argv[3]) == "search" ||
                       std::string(argv[3]) == "bands" || std::string(argv[3]) == "spread" ||
                       std::string(argv[3]) == "spread_bands";
  const auto expected = ordered && !raised ? 2 : 1;
  if (launch_test::launch_calls != expected || launch_test::status_reads != expected ||
      launch_test::callback_status != launch_test::injected_status || raised != (launch_test::injected_status != 0)) {
    std::cerr << "launch status was not propagated to RunOpApi\n";
    return 1;
  }
  if (!supported || launch_test::selected_arch != launch_test::npu_arch) return 9;
  return 0;
}
