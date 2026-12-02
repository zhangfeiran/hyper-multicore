// Copyright 2026 Huawei Technologies Co., Ltd
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <limits>
#include <map>
#include <string_view>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "params.h"

extern "C" uint32_t HmcLaunchSymmetricGemm_arch2201(uint32_t, void *, void *, void *, void *, SymmetricPlan *);
extern "C" uint32_t HmcLaunchSymmetricGemm_arch3510(uint32_t, void *, void *, void *, void *, SymmetricPlan *);
extern "C" uint32_t HmcLaunchFusedNsStep_arch2201(uint32_t, void *, void *, void *, void *, void *, FusedNsPlan *);
extern "C" uint32_t HmcLaunchFusedNsStep_arch3510(uint32_t, void *, void *, void *, void *, void *, FusedNsPlan *);

using MegaMuonLauncher = uint32_t(uint32_t, void *, void **, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
extern "C" MegaMuonLauncher HmcLaunchMegaMuon_arch2201;
extern "C" MegaMuonLauncher HmcLaunchMegaMuon_arch3510;

namespace {
struct Launchers {
  decltype(&HmcLaunchSymmetricGemm_arch2201) symmetric_gemm;
  decltype(&HmcLaunchFusedNsStep_arch2201) fused_ns_step;
  MegaMuonLauncher *mega_muon;
};

Launchers get_launchers(int device) {
  // Older PTA headers lack the name of the CANN NPU architecture attribute.
  constexpr auto kNpuArchAttribute = static_cast<aclrtDevAttr>(601);
  static thread_local std::map<int, Launchers> cache;
  auto existing = cache.find(device);
  if (existing != cache.end()) return existing->second;
  int64_t arch = 0;
  auto status = aclrtGetDeviceInfo(device, kNpuArchAttribute, &arch);
  TORCH_CHECK(status == ACL_SUCCESS, "cannot query NPU architecture for device ", device, ": ", status);
  switch (arch) {
#if HMC_NPU_ARCH2201
    case 2201:
      return cache.emplace(device, Launchers{HmcLaunchSymmetricGemm_arch2201, HmcLaunchFusedNsStep_arch2201, HmcLaunchMegaMuon_arch2201})
          .first->second;
#endif
#if HMC_NPU_ARCH3510
    case 3510:
      return cache.emplace(device, Launchers{HmcLaunchSymmetricGemm_arch3510, HmcLaunchFusedNsStep_arch3510, HmcLaunchMegaMuon_arch3510})
          .first->second;
#endif
    default:
      TORCH_CHECK(false, "HyperMulticore symmetric matmul was not built for NPU architecture ", arch);
  }
}

bool plain_format(const at::Tensor &x) {
  auto format = at_npu::native::get_npu_format(x);
  return format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW;
}

bool aligned(const at::Tensor &x) {
  return reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0;
}

at::Tensor pack(const at::Tensor &x, int rows, int cols) {
  if (x.size(-2) == rows && x.size(-1) == cols && aligned(x) &&
      (x.is_contiguous() || x.transpose(-2, -1).is_contiguous())) return x;
  auto shape = x.sizes().vec();
  shape[shape.size() - 2] = rows;
  shape.back() = cols;
  auto packed = at::zeros(shape, x.options());
  packed.narrow(-2, 0, x.size(-2)).narrow(-1, 0, x.size(-1)).copy_(x);
  return packed;
}

void check_operands(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out) {
  TORCH_CHECK((a.dim() == 2 || a.dim() == 3) && a.dim() == b.dim() && out.dim() == a.dim(), "expected 2D/3D matrices");
  TORCH_CHECK(a.device() == b.device() && a.device() == out.device(), "mixed devices");
  TORCH_CHECK((a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16) &&
              a.scalar_type() == b.scalar_type() && a.scalar_type() == out.scalar_type(),
              "expected same FP16/BF16 dtype");
  TORCH_CHECK(!at::GradMode::is_enabled() || !(a.requires_grad() || b.requires_grad() || out.requires_grad()),
              "symmetric GEMM is forward-only");
  TORCH_CHECK(!out.is_alias_of(a) && !out.is_alias_of(b), "output must not alias operands");
}

void check_shapes(const at::Tensor &a, const at::Tensor &b, const at::Tensor &out) {
  const auto n = a.size(-2);
  TORCH_CHECK(b.size(-2) == a.size(-1) && b.size(-1) == n && out.size(-2) == n && out.size(-1) == n,
              "invalid matrix dimensions");
  TORCH_CHECK(a.dim() == 2 || (a.size(0) == b.size(0) && a.size(0) == out.size(0)), "invalid batch dimensions");
  TORCH_CHECK(out.is_contiguous(), "expected a contiguous output");
}

at::Tensor symm_out(const at::Tensor &a, const at::Tensor &b, at::Tensor out) {
  check_operands(a, b, out);
  check_shapes(a, b, out);
  c10::DeviceGuard guard(a.device());
  TORCH_CHECK(plain_format(a) && plain_format(b) && plain_format(out), "expected plain NPU storage format");
  if (!out.numel()) return out;
  const int64_t n = a.size(-2), k = a.size(-1), batch = a.dim() == 2 ? 1 : a.size(0);
  if (!k) return out.zero_();
  TORCH_CHECK(n <= 46340 && k <= INT32_MAX - 16 && batch <= INT32_MAX, "unsupported matrix size");
  const int pn = (n + 63) / 64 * 64, pk = (k + 15) / 16 * 16;
  TORCH_CHECK(int64_t(pn) * std::max(pn, pk) <= INT32_MAX && batch * ((pn + 63) / 64) * ((pn + 63) / 64 + 1)
              <= INT32_MAX, "matrix indices exceed int32");
  auto left = pack(a, pn, pk), right = pack(b, pk, pn);
  auto shape = out.sizes().vec();
  shape[shape.size() - 2] = shape.back() = pn;
  auto dst = pn == n && aligned(out) ? out : at::empty(shape, out.options());
  bool ta = !left.is_contiguous(), tb = !right.is_contiguous();
  int dtype = a.scalar_type() == at::kBFloat16;
  const std::array<int, 7> key{a.device().index(), pn, pk, static_cast<int>(batch), dtype, ta, tb};
  // Each submission thread retains its own cache. Queue closures own a copy of their plan.
  static thread_local std::map<std::array<int, 7>, SymmetricPlan> cache;
  auto it = cache.find(key);
  if (it == cache.end()) {
    auto plan = make_plan(pn, pk, batch, dtype, ta, tb);
    TORCH_CHECK(plan.cores > 0, "Ascend C tiling failed");
    if (cache.size() >= 128) cache.clear();
    it = cache.emplace(key, plan).first;
  }
  auto stream = c10_npu::getCurrentNPUStream(a.device().index());
  auto launch = get_launchers(a.get_device()).symmetric_gemm;
  auto raw_stream = stream.stream(false);
  for (const auto &tensor : {left, right, dst}) {
    c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
  }
  auto submit = [launch, plan = it->second, raw_stream, left, right, dst]() mutable -> int {
    return launch(plan.cores, raw_stream, left.data_ptr(), right.data_ptr(),
                                      dst.data_ptr(), &plan);
  };
  at_npu::native::OpCommand::RunOpApiV3("HmcSymmetricGemm", submit, false, &stream);
  if (!dst.is_same(out)) out.copy_(dst.narrow(-2, 0, n).narrow(-1, 0, n));
  return out;
}

void check_ns_buffers(const at::Tensor &x, const at::Tensor &gram, const at::Tensor &poly, const at::Tensor &out) {
  const std::array<const at::Tensor *, 4> tensors{&x, &gram, &poly, &out};
  for (size_t index = 0; index < tensors.size(); ++index) {
    const auto &tensor = *tensors[index];
    TORCH_CHECK(tensor.device() == x.device() && tensor.scalar_type() == at::kBFloat16,
                "fused Newton-Schulz expects all tensors on the same NPU with BF16 dtype");
    TORCH_CHECK(tensor.is_contiguous() && aligned(tensor) && plain_format(tensor),
                "fused Newton-Schulz expects 32-byte-aligned contiguous tensors with plain NPU storage");
    TORCH_CHECK(!at::GradMode::is_enabled() || !tensor.requires_grad(), "fused Newton-Schulz is forward-only");
    for (size_t previous = 0; previous < index; ++previous) {
      TORCH_CHECK(!tensor.is_alias_of(*tensors[previous]), "fused Newton-Schulz buffers must have distinct storage");
    }
  }
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3, "fused Newton-Schulz expects a matrix or a matrix batch");
  auto square_shape = x.sizes().vec();
  square_shape.back() = x.size(-2);
  const c10::IntArrayRef square_sizes(square_shape);
  TORCH_CHECK(gram.sizes() == square_sizes && poly.sizes() == square_sizes && out.sizes() == x.sizes(),
              "fused Newton-Schulz buffer shapes do not match the input");
}

bool can_reuse_queued_workspace() {
  static const bool caching_enabled = [] {
    const char *uncached = std::getenv("PYTORCH_NO_NPU_MEMORY_CACHING");
    return uncached == nullptr || std::string_view(uncached) == "0";
  }();
  return caching_enabled && c10_npu::NPUCachingAllocator::name() == "native";
}

template <bool SameStreamWorkspace>
at::Tensor newton_schulz_step_out(const at::Tensor &x, double a, double b, double c,
                                at::Tensor gram, at::Tensor poly, at::Tensor out) {
  c10::DeviceGuard guard(x.device());
  check_ns_buffers(x, gram, poly, out);
  const int64_t n = x.size(-2), k = x.size(-1);
  constexpr int64_t max_stride = std::numeric_limits<uint16_t>::max() * 16L + kVectorTile;
  TORCH_CHECK(x.numel() > 0 && x.numel() <= std::numeric_limits<int32_t>::max() &&
              n <= k && k <= max_stride && n % kVectorTile == 0 && k % kVectorTile == 0,
              "fused Newton-Schulz requires nonempty matrices with 64-aligned dimensions, n <= k and 32-bit indexing");
  const int batch = x.dim() == 2 ? 1 : static_cast<int>(x.size(0));
  const std::array<int, 4> key{x.device().index(), static_cast<int>(n), static_cast<int>(k), batch};
  static thread_local std::map<std::array<int, 4>, FusedNsPlan> cache;
  auto it = cache.find(key);
  if (it == cache.end()) {
    auto plan = make_fused_ns_plan(n, k, batch);
    TORCH_CHECK(plan.gram.cores > 0, "Ascend C fused Newton-Schulz tiling failed");
    if (cache.size() >= 128) {
      cache.clear();
    }
    it = cache.emplace(key, plan).first;
  }
  auto plan = it->second;
  plan.a = static_cast<float>(a);
  plan.b = static_cast<float>(b);
  plan.c = static_cast<float>(c);
  auto stream = c10_npu::getCurrentNPUStream(x.device().index());
  auto launch = get_launchers(x.get_device()).fused_ns_step;
  auto raw_stream = stream.stream(false);
  if (SameStreamWorkspace && can_reuse_queued_workspace()) {
    // Like ACLNN, snapshot addresses on the caller thread. These allocations and
    // all accesses share this stream. The task queue orders launches and the
    // native allocator orders cache reuse and physical release.
    auto submit = [launch, plan, raw_stream, input = x.data_ptr(), gram_addr = gram.data_ptr(),
                   poly_addr = poly.data_ptr(), output = out.data_ptr()]() mutable -> int {
      return launch(plan.gram.cores, raw_stream, input, gram_addr, poly_addr, output, &plan);
    };
    at_npu::native::OpCommand::RunOpApiV3("HmcFusedNsStep", submit, false, &stream);
    return out;
  }

  // Keep the handles live for externally managed buffers and custom allocators.
  auto submit = [launch, plan, raw_stream, x, gram, poly, out]() mutable -> int {
    return launch(plan.gram.cores, raw_stream, x.data_ptr(), gram.data_ptr(),
                                      poly.data_ptr(), out.data_ptr(), &plan);
  };
  at_npu::native::OpCommand::RunOpApiV3("HmcFusedNsStep", submit, false, &stream);
  return out;
}
at::Tensor mega_muon_metadata(const at::Tensor &anchor, at::IntArrayRef rows, at::IntArrayRef cols,
                              at::ArrayRef<double> coefficients, int64_t runtime_bytes, int64_t event_bytes) {
  c10::DeviceGuard guard(anchor.device());
  TORCH_CHECK(!rows.empty() && rows.size() == cols.size() && rows.size() <= UINT32_MAX &&
              !coefficients.empty() && coefficients.size() % 3 == 0 && coefficients.size() <= UINT32_MAX,
              "invalid MegaMuon plan dimensions");
  const size_t bytes = sizeof(MegaMuonLayout) + rows.size() * sizeof(MegaMuonMatrix) +
                       coefficients.size() * sizeof(float);
  auto cpu = at::empty({static_cast<int64_t>(bytes)}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  auto *layout = reinterpret_cast<MegaMuonLayout *>(cpu.data_ptr());
  *layout = {static_cast<uint64_t>(runtime_bytes), static_cast<uint64_t>(event_bytes), 0, 0,
             static_cast<uint32_t>(rows.size()), static_cast<uint32_t>(coefficients.size() / 3)};
  auto *matrices = reinterpret_cast<MegaMuonMatrix *>(layout + 1);
  std::map<std::pair<int, int>, FusedNsPlan> tilings;
  for (size_t i = 0; i < rows.size(); ++i) {
    int64_t m = rows[i], n = cols[i];
    TORCH_CHECK(m > 0 && m <= n && n <= UINT16_MAX * 16L + kVectorTile &&
                m % kVectorTile == 0 && n % kVectorTile == 0 && m * n <= INT32_MAX, "invalid NS matrix shape");
    auto key = std::make_pair(static_cast<int>(m), static_cast<int>(n));
    auto [it, fresh] = tilings.try_emplace(key);
    if (fresh) it->second = make_fused_ns_plan(key.first, key.second, 1);
    TORCH_CHECK(it->second.gram.cores > 0, "MegaMuon tiling failed for ", m, " x ", n);
    matrices[i] = {layout->rectangle_elements, layout->square_elements, it->second};
    layout->rectangle_elements += m * n;
    layout->square_elements += m * m;
  }
  auto *values = reinterpret_cast<float *>(matrices + rows.size());
  std::copy(coefficients.begin(), coefficients.end(), values);
  return cpu;
}

void mega_muon_run(at::Tensor x, at::Tensor alternate, at::Tensor gram, at::Tensor poly, const at::Tensor &config,
                   const at::Tensor &metadata, at::Tensor counters, int64_t blocks) {
  c10::DeviceGuard guard(x.device());
  std::array<at::Tensor, 7> tensors{x, alternate, gram, poly, config, metadata, counters};
  std::array<void *, 7> addresses;
  auto stream = c10_npu::getCurrentNPUStream(x.device().index());
  for (size_t i = 0; i < tensors.size(); ++i) {
    auto &tensor = tensors[i];
    auto dtype = i < 4 ? at::kBFloat16 : (i == 6 ? at::kInt : at::kByte);
    TORCH_CHECK(tensor.device() == x.device() && tensor.scalar_type() == dtype && tensor.dim() == 1 &&
                tensor.is_contiguous() && plain_format(tensor) && aligned(tensor), "invalid MegaMuon argument ", i);
    for (size_t j = 0; j < i; ++j) TORCH_CHECK(!tensor.is_alias_of(tensors[j]), "aliased MegaMuon buffers");
    c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    addresses[i] = tensor.data_ptr();
  }
  TORCH_CHECK(x.numel() == alternate.numel() && gram.numel() == poly.numel() && blocks > 0 && blocks < 1024 &&
              config.numel() >= 64 && metadata.numel() >= sizeof(MegaMuonLayout) && counters.numel() >= 1024,
              "invalid MegaMuon launch dimensions");
  auto launch = get_launchers(x.get_device()).mega_muon;
  auto submit = [launch, blocks, raw_stream = stream.stream(false), addresses, tensors]() mutable -> int {
    return launch(blocks, raw_stream, addresses.data(), tensors[4].numel(), tensors[5].numel(),
                  tensors[6].nbytes(), tensors[0].numel(), tensors[2].numel());
  };
  at_npu::native::OpCommand::RunOpApiV3("HmcMegaMuon", submit, false, &stream);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(hyper_multicore, m) {
  m.def("_mega_muon_metadata(Tensor anchor, int[] rows, int[] cols, float[] coefficients, "
        "int runtime_bytes, int event_bytes) -> Tensor");
  m.def("_mega_muon_run(Tensor(a!) x, Tensor(b!) alternate, Tensor(c!) gram, Tensor(d!) poly, "
        "Tensor config, Tensor metadata, Tensor(e!) counters, int blocks) -> ()");
  m.def("symmetric_gemm_mirror.out(Tensor a, Tensor b, *, Tensor(a!) out) -> Tensor(a!)");
  m.def("newton_schulz_step_out(Tensor x, float a, float b, float c, *, "
        "Tensor(a!) gram, Tensor(b!) poly, Tensor(c!) out) -> Tensor(c!)");
  m.def("_newton_schulz_step_same_stream_out(Tensor x, float a, float b, float c, *, "
        "Tensor(a!) gram, Tensor(b!) poly, Tensor(c!) out) -> Tensor(c!)");
}
TORCH_LIBRARY_IMPL(hyper_multicore, PrivateUse1, m) {
  m.impl("_mega_muon_metadata", TORCH_FN(mega_muon_metadata));
  m.impl("_mega_muon_run", TORCH_FN(mega_muon_run));
  m.impl("symmetric_gemm_mirror.out", TORCH_FN(symm_out));
  m.impl("newton_schulz_step_out", TORCH_FN(newton_schulz_step_out<false>));
  m.impl("_newton_schulz_step_same_stream_out", TORCH_FN(newton_schulz_step_out<true>));
}
