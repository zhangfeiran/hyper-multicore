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
#include <acl/acl_rt.h>
#include "product.h"
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
#include "mirror.h"
#endif

namespace {
using BFloat = bfloat16_t;
constexpr int kTileElements = kVectorTile * kVectorTile;
constexpr int kPhaseFlag = 10;

__aicore__ inline void finish_cube_phase() {
  // Product drains the local mirror or epilogue before other cores read its output.
  CrossCoreSetFlag<0x0, PIPE_FIX>(kPhaseFlag);
  CrossCoreWaitFlag<0x0>(kPhaseFlag);
}

__aicore__ inline int update_task_count(const FusedNsPlan &plan) {
  const int row_tiles = (plan.gram.n + plan.update_rows - 1) / plan.update_rows;
  const int col_tiles = (plan.gram.k + plan.update_columns - 1) / plan.update_columns;
  return plan.gram.batch * row_tiles * col_tiles;
}

__aicore__ inline TaskRegion update_region(const FusedNsPlan &plan, int task) {
  const int row_tiles = (plan.gram.n + plan.update_rows - 1) / plan.update_rows;
  const int col_tiles = (plan.gram.k + plan.update_columns - 1) / plan.update_columns;
  const int index = task % (row_tiles * col_tiles);
  const int row = (plan.update_column_major ? index % row_tiles : index / col_tiles) * plan.update_rows;
  const int col = (plan.update_column_major ? index / row_tiles : index % col_tiles) * plan.update_columns;
  return {task / (row_tiles * col_tiles), row, col, min(plan.update_rows, plan.gram.n - row),
          min(plan.update_columns, plan.gram.k - col)};
}

template <bool Scheduled = false>
__aicore__ inline void update_product(GM_ADDR x, GM_ADDR poly, GM_ADDR out, const FusedNsPlan &plan,
                                      int first = 0, int end = 0) {
  TPipe pipe;
  using Operand = matmul::MatmulType<TPosition::GM, CubeFormat::ND, BFloat, false>;
  matmul::MatmulImpl<Operand, Operand, Operand, Operand, CFG_MDL> mm;
  TCubeTiling tiling;
  load_cube_tiling(tiling, plan.update_tiling);
  mm.SetSubBlockIdx(0);
  mm.Init(&tiling, &pipe);

  GlobalTensor<BFloat> input, coefficients, output;
  input.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(x));
  coefficients.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(poly));
  output.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(out));
  const auto &gram = plan.gram;
  const int task_count = update_task_count(plan);
  int iteration = 0;
  for (int task = Scheduled ? first : GetBlockIdx(); task < (Scheduled ? end : task_count);
       task += Scheduled ? 1 : gram.cores, ++iteration) {
    const int slot = iteration % 2;
    if (!Scheduled && iteration >= 2) {
      wait_tile_consumed(slot);
    }
    const auto region = update_region(plan, task);
    const int matrix_base = region.batch * gram.n * gram.k;
    const int square_base = region.batch * gram.n * gram.n;
    mm.SetSingleShape(region.rows, region.columns, gram.n);
    mm.SetTensorA(coefficients[square_base + region.row * gram.n], false);
    mm.SetTensorB(input[matrix_base + region.col], false);
    mm.IterateAll(output[matrix_base + region.row * gram.k + region.col]);
    mm.End();
    if constexpr (!Scheduled) signal_tile_ready(slot);
  }
  for (int slot = 0; !Scheduled && slot < 2 && slot < iteration; ++slot) {
    wait_tile_consumed(slot);
  }
  pipe.Destroy();
}

class VectorEpilogue {
 public:
  __aicore__ inline explicit VectorEpilogue(TPipe &pipe) {
    pipe.InitBuffer(first_, kTileElements * sizeof(BFloat));
    pipe.InitBuffer(second_, kTileElements * sizeof(BFloat));
    pipe.InitBuffer(first_float_, kTileElements * sizeof(float));
    pipe.InitBuffer(second_float_, kTileElements * sizeof(float));
  }

  template <bool Polynomial, bool Scheduled = false>
  __aicore__ inline void run(GM_ADDR src, GM_ADDR dst, const FusedNsPlan &plan, int first = 0, int end = 0) {
    GlobalTensor<BFloat> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ BFloat *>(dst));
    const auto &gram = plan.gram;
    const int stride = Polynomial ? gram.n : gram.k;
    const int count = Polynomial ? task_count(plan.square) : update_task_count(plan);
    const auto gap = static_cast<uint16_t>((stride - kVectorTile) * sizeof(BFloat) / 32);
    int iteration = 0;
    for (int task = Scheduled ? first : GetBlockIdx() / 2; task < (Scheduled ? end : count);
         task += Scheduled ? 1 : gram.cores, ++iteration) {
      auto region = Polynomial ? task_region(plan.square, task) : update_region(plan, task);
      const int slot = iteration % 2;
      if constexpr (!Scheduled) wait_tile_ready(slot);
      int first_row = Scheduled ? 0 : GetSubBlockIdx() * kVectorTile;
      int row_step = Scheduled ? kVectorTile : 2 * kVectorTile;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
      if (Polynomial && is_off_diagonal(region)) {
        // Fixpipe has published both halves, so each AIV owns one whole tile.
        if (!Scheduled && GetSubBlockIdx() != 0) {
          region = {region.batch, region.col, region.row, region.columns, region.rows};
        }
        first_row = 0;
        row_step = kVectorTile;
      }
#endif
      constexpr int stripe = 256;
      if (!Polynomial && !Scheduled && plan.update_columns > kCubeTile && region.columns % stripe == 0) {
        constexpr int height = kTileElements / stripe;
        auto stripe_gap = static_cast<uint16_t>((stride - stripe) * sizeof(BFloat) / 32);
        write_region<false, stripe>(input, output, plan, region, GetSubBlockIdx() * height, 2 * height,
                                    stride, stripe_gap);
      } else {
        write_region<Polynomial>(input, output, plan, region, first_row, row_step, stride, gap);
      }
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
      if (Scheduled && Polynomial && is_off_diagonal(region)) {
        TaskRegion upper{region.batch, region.col, region.row, region.columns, region.rows};
        write_region<Polynomial>(input, output, plan, upper, 0, kVectorTile, stride, gap);
      }
#endif
      if constexpr (!Scheduled) signal_tile_consumed(slot);
    }
  }

 private:
  template <bool Polynomial, int Width = kVectorTile>
  __aicore__ inline void write_region(GlobalTensor<BFloat> &input, GlobalTensor<BFloat> &output,
                                      const FusedNsPlan &plan, const TaskRegion &region, int first_row,
                                      int row_step, int stride, uint16_t gap) {
    constexpr uint16_t rows = kTileElements / Width;
    constexpr uint16_t blocks = Width * sizeof(BFloat) / 32;
    const int base = region.batch * plan.gram.n * stride;
    for (int i = first_row; i < region.rows; i += row_step) {
      const int row = region.row + i;
      for (int j = 0; j < region.columns; j += Width) {
        const int col = region.col + j;
        const int offset = base + row * stride + col;
        auto first = first_.Get<BFloat>();
        auto second = second_.Get<BFloat>();
        DataCopy(first, input[offset], {rows, blocks, gap, 0});
        DataCopy(second, output[offset], {rows, blocks, gap, 0});
        PipeBarrier<PIPE_ALL>();
        combine<Polynomial>(first, second, plan);
        // Each tile is consumed once and can be replaced in the Cube output buffer.
        DataCopy(output[offset], first, {rows, blocks, 0, gap});
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
        if (Polynomial && is_off_diagonal(region)) {
          transpose_tile(first, second);
          DataCopy(output[base + col * stride + row], second, {rows, blocks, 0, gap});
        }
#endif
        PipeBarrier<PIPE_ALL>();
      }
    }
  }

  template <bool Polynomial>
  __aicore__ inline void combine(LocalTensor<BFloat> &first, LocalTensor<BFloat> &second, const FusedNsPlan &plan) {
    auto lhs = first_float_.Get<float>();
    auto rhs = second_float_.Get<float>();
    Cast(lhs, first, RoundMode::CAST_NONE, kTileElements);
    Cast(rhs, second, RoundMode::CAST_NONE, kTileElements);
    PipeBarrier<PIPE_V>();
    Muls(lhs, lhs, Polynomial ? plan.b : plan.a, kTileElements);
    if (Polynomial) {
      Muls(rhs, rhs, plan.c, kTileElements);
    }
    PipeBarrier<PIPE_V>();
    // The Torch path rounds each scaled operand before the addition.
    Cast(first, lhs, RoundMode::CAST_RINT, kTileElements);
    if (Polynomial) {
      Cast(second, rhs, RoundMode::CAST_RINT, kTileElements);
    }
    PipeBarrier<PIPE_V>();
    Cast(lhs, first, RoundMode::CAST_NONE, kTileElements);
    if (Polynomial) {
      Cast(rhs, second, RoundMode::CAST_NONE, kTileElements);
    }
    PipeBarrier<PIPE_V>();
    Add(lhs, lhs, rhs, kTileElements);
    PipeBarrier<PIPE_V>();
    Cast(first, lhs, RoundMode::CAST_RINT, kTileElements);
    PipeBarrier<PIPE_ALL>();
  }

  TBuf<TPosition::VECCALC> first_, second_, first_float_, second_float_;
};
}  // namespace

extern "C"
#ifdef HMC_ASCEND_950
// The global phase barriers require all Cube blocks to be scheduled together.
__schedmode__(1) __global__ __mix__(1, 2) void HMC_NS_SYMBOL(HmcFusedNsStep, HMC_NS_SUFFIX)(
#else
__global__ __aicore__ void HMC_NS_SYMBOL(HmcFusedNsStep, HMC_NS_SUFFIX)(
#endif
    GM_ADDR x, GM_ADDR gram, GM_ADDR poly, GM_ADDR out, FusedNsPlan plan) {
#ifndef HMC_ASCEND_950
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
  if ASCEND_IS_AIC {
    product<BFloat, false, true>(x, x, gram, plan.gram);
    finish_cube_phase();
    product<BFloat, false, false, true>(gram, gram, poly, plan.square);
    finish_cube_phase();
    update_product(x, poly, out, plan);
  } else {
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
    mirror<BFloat>(gram, plan.gram);
#endif
    TPipe pipe;
    VectorEpilogue epilogue(pipe);
    epilogue.run<true>(gram, poly, plan);
    epilogue.run<false>(x, out, plan);
    pipe.Destroy();
  }
}

extern "C" uint32_t HMC_NS_SYMBOL(HmcLaunchFusedNsStep, HMC_NS_SUFFIX)(
    uint32_t blocks, void *stream, void *x, void *gram, void *poly, void *out, FusedNsPlan *plan) {
  HMC_NS_SYMBOL(HmcFusedNsStep, HMC_NS_SUFFIX)<<<blocks, nullptr, stream>>>(static_cast<uint8_t *>(x), static_cast<uint8_t *>(gram),
                                              static_cast<uint8_t *>(poly), static_cast<uint8_t *>(out), *plan);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

#include "../../runtime/worker_kernel.h"

namespace {
using namespace MulticoreRuntime;  // Device runtime task and event ABI.
class MegaMuonWorker : public KernelWorkerBase<MegaMuonWorker, VectorWorkerPolicy::ALL,
                                               RuntimeStorageBoundsPolicy::GRAPH_OWNED> {
 public:
  static constexpr uint32_t TILING_IDX = 0, EVENT_IDX = 1, DIAGNOSTIC_IDX = 6, RUNTIME_BOUNDS_OFFSET = 0;

  __aicore__ inline void ExecuteComputeKernel(const TaskDesc &task) {
    auto layout = reinterpret_cast<__gm__ MegaMuonLayout *>(input_list[TILING_IDX]);
    auto matrices = reinterpret_cast<__gm__ MegaMuonMatrix *>(layout + 1);
    const uint32_t matrix_id = task.extra_value_0, round = task.extra_value_1;
    if (matrix_id >= layout->matrices || round >= layout->rounds) AscendC::Trap();
    auto matrix = matrices + matrix_id;
    FusedNsPlan plan;
    auto words = reinterpret_cast<__gm__ uint32_t *>(&matrix->tiling);
    for (int j = 0; j < sizeof(plan) / sizeof(uint32_t); ++j) reinterpret_cast<uint32_t *>(&plan)[j] = words[j];
    auto coefficients = reinterpret_cast<__gm__ float *>(matrices + layout->matrices) + 3UL * round;
    plan.a = coefficients[0];
    plan.b = coefficients[1];
    plan.c = coefficients[2];

    const uint64_t rect = matrix->rectangle_offset, sq = matrix->square_offset;
    if (rect > layout->rectangle_elements || sq > layout->square_elements ||
        uint64_t(plan.gram.n) * plan.gram.k > layout->rectangle_elements - rect ||
        uint64_t(plan.gram.n) * plan.gram.n > layout->square_elements - sq) AscendC::Trap();
    GM_ADDR x = input_list[2 + (round & 1)] + rect * sizeof(BFloat);
    GM_ADDR out = input_list[3 - (round & 1)] + rect * sizeof(BFloat);
    GM_ADDR gram = input_list[4] + sq * sizeof(BFloat);
    GM_ADDR poly = input_list[5] + sq * sizeof(BFloat);
    const bool rectangular = task.task_type == TaskType::TASK_NS_UPDATE || task.task_type == TaskType::TASK_NS_ADD;
    const uint32_t limit = rectangular ? update_task_count(plan) : task_count(plan.gram);
    const uint32_t first = task.task_index, count = task.task_split_value;
    if (!count || first >= limit || count > limit - first) AscendC::Trap();
    const int end = first + count;
    if ASCEND_IS_AIC {
      switch (task.task_type) {
        case TaskType::TASK_NS_GRAM: product<BFloat, false, true, false, true>(x, x, gram, plan.gram, first, end); break;
        case TaskType::TASK_NS_SQUARE: product<BFloat, false, false, false, true>(gram, gram, poly, plan.square, first, end); break;
        case TaskType::TASK_NS_UPDATE: update_product<true>(x, poly, out, plan, first, end); break;
        default: AscendC::Trap();
      }
    } else {
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ != 3510
      if (task.task_type == TaskType::TASK_NS_MIRROR) {
        mirror<BFloat, true>(gram, plan.gram, first, end);
        PipeBarrier<PIPE_ALL>();
        return;
      }
#endif
      TPipe pipe;
      VectorEpilogue epilogue(pipe);
      if (task.task_type == TaskType::TASK_NS_POLY) {
        epilogue.run<true, true>(gram, poly, plan, first, end);
      } else if (task.task_type == TaskType::TASK_NS_ADD) {
        epilogue.run<false, true>(x, out, plan, first, end);
      } else {
        AscendC::Trap();
      }
      pipe.Destroy();
    }
    PipeBarrier<PIPE_ALL>();
  }
};
}  // namespace

extern "C"
#ifdef HMC_ASCEND_950
__schedmode__(1) __global__ __mix__(1, 2)
#else
__global__ __aicore__
#endif
void HMC_NS_SYMBOL(HmcMegaMuon, HMC_NS_SUFFIX)(GM_ADDR x, GM_ADDR out, GM_ADDR gram, GM_ADDR poly,
    GM_ADDR runtime, GM_ADDR meta, GM_ADDR events, uint64_t runtime_bytes, uint64_t meta_bytes,
    uint64_t event_bytes, uint64_t rectangles, uint64_t squares, uint32_t blocks) {
#ifndef HMC_ASCEND_950
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#endif
  auto layout = reinterpret_cast<__gm__ MegaMuonLayout *>(meta);
  if (layout->runtime_bytes != runtime_bytes || layout->event_bytes != event_bytes ||
      layout->rectangle_elements != rectangles || layout->square_elements != squares ||
      sizeof(MegaMuonLayout) + uint64_t(layout->matrices) * sizeof(MegaMuonMatrix) +
          uint64_t(layout->rounds) * 3 * sizeof(float) != meta_bytes ||
      MulticoreRuntime::getNumWorkers(runtime) != blocks * 2 ||
      MulticoreRuntime::getDiagnosticMode(runtime) != MulticoreRuntime::DiagnosticMode::NORMAL ||
      reinterpret_cast<__gm__ MulticoreRuntime::RuntimeHeader *>(runtime)->ready_event ||
      reinterpret_cast<__gm__ MulticoreRuntime::RuntimeHeader *>(runtime)->completion_event) AscendC::Trap();
  GM_ADDR args[] = {meta, events, x, out, gram, poly, nullptr};
  MegaMuonWorker worker;
  worker.Init(GetBlockIdx(), runtime, args);
  worker.Process();
}

extern "C" uint32_t HMC_NS_SYMBOL(HmcLaunchMegaMuon, HMC_NS_SUFFIX)(uint32_t blocks, void *stream,
    void **addresses, uint64_t rt, uint64_t metadata, uint64_t counters, uint64_t rectangles, uint64_t squares) {
  HMC_NS_SYMBOL(HmcMegaMuon, HMC_NS_SUFFIX)<<<blocks, nullptr, stream>>>(
      (GM_ADDR)addresses[0], (GM_ADDR)addresses[1], (GM_ADDR)addresses[2], (GM_ADDR)addresses[3],
      (GM_ADDR)addresses[4], (GM_ADDR)addresses[5], (GM_ADDR)addresses[6], rt, metadata,
      counters, rectangles, squares, blocks);
  return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
