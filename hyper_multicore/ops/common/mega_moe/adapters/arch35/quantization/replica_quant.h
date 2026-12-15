// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_REPLICA_QUANT_WORKER_H_
#define HYPER_MULTICORE_MX_REPLICA_QUANT_WORKER_H_
// Shared packed-axis binding for grouped quant, SwiGLU+quant and gradient+quant.

#include "kernel_operator.h"
#include "runtime/runtime_config.hpp"
#include "common/mega_moe/contracts/mx_replica_quant_descriptor.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/probability_workspace.h"
#define HYPER_MULTICORE_MX_LOGICAL_VECTOR
#ifndef TPL_SCALE_ALG_0
#define TPL_SCALE_ALG_0 0
#endif
#include "dynamic_mx_quant_with_dual_axis/arch35/dynamic_mx_quant_with_dual_axis_base.h"
#include "swiglu_group_quant_with_dual_axis/arch35/swiglu_group_quant_mx_kernel.h"
#include "swiglu_backward_group_quant_with_dual_axis/arch35/swiglu_backward_group_quant_with_dual_axis_regbase.h"
#include "replica_quant_row.h"


namespace MulticoreMx::replica {
struct MxProbabilityRows {
  GM_ADDR weights;
  GM_ADDR origin;
  GM_ADDR gradient;
};

__aicore__ inline MxProbabilityRows ProbabilityRows(
    const MxQuantDescriptor& r, GM_ADDR* inputs, const __gm__ MxLaunchDescriptor* launch,
    int64_t start, int64_t count) {
  if (!r.probability_port) return {nullptr, nullptr, nullptr};
  const bool backward = r.task_type == MX_SWIGLU_GRAD_TASK;
  const uint32_t port = r.probability_port;
  const uint64_t stride = r.probability_stride;
  const uint64_t end = static_cast<uint64_t>(start) + count;
  const uint64_t width = backward ? r.columns / 2 : r.columns;
  if (start < 0 || count < 0 || end > UINT32_MAX ||
      port + 2 + (backward && !stride) != launch->buffer_count ||
      (stride && end > stride) ||
      launch->buffer_bytes[port] < (stride ? 4 * stride : end) * sizeof(float) ||
      (backward && !stride && launch->buffer_bytes[port + 2] < end * sizeof(float))) {
    AscendC::Trap();
    return {nullptr, nullptr, nullptr};
  }
  GM_ADDR origin = nullptr;
  if (backward || launch->buffer_bytes[port + 1]) {
    if (end > launch->buffer_bytes[port + 1] / sizeof(bfloat16_t) / width) {
      AscendC::Trap();
      return {nullptr, nullptr, nullptr};
    }
    origin = inputs[port + 1] + start * width * sizeof(bfloat16_t);
  }
  using MulticoreRuntime::ProbabilityLayout;
  using MulticoreRuntime::ProbabilityPlane;
  auto weights = ProbabilityPlane(inputs[port], stride, ProbabilityLayout::RECEIVED);
  GM_ADDR dp = nullptr;
  if (backward) {
    dp = stride ? ProbabilityPlane(inputs[port], stride, ProbabilityLayout::RECEIVED_GRADIENT)
                : inputs[port + 2];
    dp += start * sizeof(float);
  }
  return {weights + start * sizeof(float), origin, dp};
}

__aicore__ inline int64_t MxQuantCeil(int64_t value, int64_t block) {
  return (value + block - 1) / block;
}

template <bool Clamp>
__aicore__ inline void ExecuteMxSwiGLU(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                      GM_ADDR source, GM_ADDR row, GM_ADDR row_scale,
                                      GM_ADDR column, GM_ADDR column_scale, MxProbabilityRows probs) {
  const int64_t width = r.columns;
  SwigluGroupQuantMxTilingData tiling{};
  tiling.usedCoreNum = r.worker_count;
  tiling.activateLeft = 1;
  tiling.dimM = count;
  tiling.dimN = width;
  tiling.numGroups = 1;
  tiling.dimNBlockNum = MxQuantCeil(width, SwigluGroupQuantMx::ONCE_ROW_LEN);
  tiling.dimNTail = (width - 1) % SwigluGroupQuantMx::ONCE_ROW_LEN + 1;
  const uint32_t flags = (Clamp ? MX_HAS_CLAMP : 0U) | (probs.weights ? MX_HAS_WEIGHT : 0U)
                       | (probs.origin ? MX_OUTPUT_ORIGIN : 0U);
  SwigluGroupQuantMx::SwigluGroupQuantMxKernel<
    bfloat16_t, fp8_e4m3fn_t, TPL_MODE_ROTATE, AscendC::RoundMode::CAST_RINT, 1,
    TPL_NO_GROUP_INDEX, Clamp, Clamp>
    op(&tiling, &pipe, r.clamp_limit, 1.0f, 0.0f, flags, 2U, r.worker_index);
  op.Init(source, probs.weights, nullptr, row, row_scale, column, column_scale, probs.origin);
  // The full dual-axis replica uses the original queue handoffs, without indexed replay.
  op.template Process<false>();
}

template <bool Clamp, bool Weighted>
__aicore__ inline void ExecuteMxSwiGLUGrad(const MxQuantDescriptor& r, AscendC::TPipe& pipe, int64_t count,
                                          GM_ADDR source, GM_ADDR gradient, GM_ADDR row, GM_ADDR row_scale,
                                          GM_ADDR column, GM_ADDR column_scale, MxProbabilityRows probs) {
  SwigluBackwardGroupQuantWithDualAxisMxTilingData tiling{};
  tiling.usedCoreNum = r.worker_count;
  tiling.totalRows = count;
  tiling.dimBatch = 1;
  tiling.dimM = count;
  tiling.dimN = r.columns / 2;
  tiling.numGroups = 1;
  tiling.quantMode = 1;
  tiling.tileM = r.block_rows;
  tiling.tileN = r.block_columns;
  tiling.nTiles = MxQuantCeil(tiling.dimN, tiling.tileN);
  tiling.alpha = 1.0f;
  tiling.clampLimit = r.clamp_limit;
  if constexpr (Weighted) {
    const int64_t half_tile = r.block_rows * r.block_columns;
    const int64_t tile = tiling.dimN < half_tile ? tiling.dimN : half_tile;
    tiling.gradWeightTileH = tile;
    tiling.gradWeightTileTokens = half_tile / tile < r.block_rows ? half_tile / tile : r.block_rows;
  }
  SwigluBackwardGroupQuantWithDualAxisMx::SwigluBackwardGroupQuantWithDualAxisMxBase<
    bfloat16_t, fp8_e4m3fn_t, float, TPL_MODE_ROTATE, false, Weighted, Clamp>
    op(&tiling, &pipe, r.worker_index);
  op.Init(source, gradient, probs.weights, probs.origin, nullptr, nullptr, probs.gradient,
          row, row_scale, column, column_scale);
  op.template Process<false>();
}

__aicore__ inline void ExecuteMxQuantRange(const MxQuantDescriptor& r, GM_ADDR source, GM_ADDR gradient,
                                         GM_ADDR row, GM_ADDR row_scale, GM_ADDR column, GM_ADDR column_scale,
                                         int64_t expert_start, int64_t row_begin, int64_t count,
                                         MxProbabilityRows probs) {
  if (count == 0) return;
  const int64_t start = expert_start + row_begin;
  const int64_t width = r.columns;
  const int64_t source_width = r.task_type == MX_SWIGLU_TASK ? 2 * width : width;
  source += start * source_width * sizeof(bfloat16_t);
  row += start * width;
  column += start * width;
  row_scale += start * (width / 32);
  column_scale += (expert_start / 64 + r.expert_index + row_begin / 64) * width * 2;
#if (__NPU_ARCH__ == 3510)
  const int64_t overflow_mode = AscendC::GetCtrlSpr<60, 60>();
#endif
  AscendC::TPipe pipe;
  if (r.task_type == MX_QUANT_TASK) {
    DynamicMxQuantWithDualAxisTilingData tiling{};
    tiling.totalCoreNum = tiling.usedCoreNum = r.worker_count;
    tiling.roundMode = 4;
    tiling.dstType = MX_FP8_E4M3FN_GE_TYPE;
    tiling.scaleAlg = 1;
    tiling.blockSize = 32;
    tiling.dim0 = 1;
    tiling.dimNeg2 = count;
    tiling.dimNeg1 = width;
    tiling.blockW = r.block_columns;
    tiling.splitBlockH = r.block_rows;
    tiling.dimNeg2Tail = (count - 1) % r.block_rows + 1;
    tiling.dimNeg1Tail = (width - 1) % r.block_columns + 1;
    tiling.dimNeg2SplitBlockNum = MxQuantCeil(count, r.block_rows);
    tiling.dimNeg1BlockNum = MxQuantCeil(width, r.block_columns);
    tiling.blockCountPerBatch = tiling.dimNeg2SplitBlockNum * tiling.dimNeg1BlockNum;
    tiling.headCoreNum = tiling.blockCountPerBatch % r.worker_count;
    tiling.blockPerHeadCore = MxQuantCeil(tiling.blockCountPerBatch, r.worker_count);
    tiling.blockPerTailCore = tiling.blockCountPerBatch / r.worker_count;
    tiling.dimNeg2IsOdd = MxQuantCeil(count, 32) % 2;
    tiling.scale1ColCountPerBatch = width / 32;
    tiling.scale2RowCountPerBatch = MxQuantCeil(count, 64) * 2;
    DynamicMxQuantWithDualAxis::DynamicMxQuantWithDualAxisBase<
      bfloat16_t, fp8_e4m3fn_t, fp8_e4m3fn_t, AscendC::RoundMode::CAST_RINT, 1>
      op(&tiling, &pipe, r.worker_index);
    op.Init(source, row, row_scale, column, column_scale);
    op.Process();
  } else if (r.task_type == MX_SWIGLU_TASK) {
    if (r.clamp_limit > 0.0f) {
      ExecuteMxSwiGLU<true>(r, pipe, count, source, row, row_scale, column, column_scale, probs);
    } else {
      ExecuteMxSwiGLU<false>(r, pipe, count, source, row, row_scale, column, column_scale, probs);
    }
  } else {
    gradient += start * (width / 2) * sizeof(bfloat16_t);
    if (probs.weights && r.clamp_limit > 0.0f) {
      ExecuteMxSwiGLUGrad<true, true>(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
    } else if (probs.weights) {
      ExecuteMxSwiGLUGrad<false, true>(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
    } else if (r.clamp_limit > 0.0f) {
      ExecuteMxSwiGLUGrad<true, false>(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
    } else {
      ExecuteMxSwiGLUGrad<false, false>(r, pipe, count, source, gradient, row, row_scale, column, column_scale, probs);
    }
  }
#if (__NPU_ARCH__ == 3510)
  AscendC::SetCtrlSpr<60, 60>(overflow_mode);
#endif
}

__aicore__ inline void ExecuteMxQuant(const MxQuantDescriptor& r, GM_ADDR source, GM_ADDR gradient,
                                     GM_ADDR group_list, GM_ADDR row, GM_ADDR row_scale,
                                     GM_ADDR column, GM_ADDR column_scale, bool packed_input,
                                     GM_ADDR* inputs, const __gm__ MxLaunchDescriptor* launch) {
  AscendC::GlobalTensor<int64_t> groups;
  groups.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(group_list));
  groups.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  const int64_t base = r.expert_index == 0 ? 0 : groups.GetValue(r.expert_index - 1);
  const int64_t rows = groups.GetValue(r.expert_index) - base;
  if (base < 0 || rows < 0) {
    AscendC::Trap();
    return;
  }
  const int64_t cut = r.reserved ? MxRowWaveCut(rows) : rows;
  const int64_t begin = r.reserved == 2 ? cut : 0;
  const int64_t count = r.reserved == 2 ? rows - cut : cut;
  const int64_t start = base + begin;
  if (packed_input) {
    if (column != nullptr || column_scale != nullptr || r.task_type != MX_QUANT_TASK || count < 0 || start < 0) {
      AscendC::Trap();
      return;
    }
    if (count > 0) {
      UnpackMxInputRows(source + start * MxSourcePacketWidth(r.columns), row + start * r.columns,
                        row_scale + start * (r.columns / 32), count, r.columns, r.worker_index, r.worker_count);
    }
    return;
  }
  if (column == nullptr) {
    if (column_scale != nullptr || r.task_type != MX_QUANT_TASK || count < 0 || start < 0) AscendC::Trap();
    if (count > 0) {
      QuantizeMxInputRows(source + start * r.columns * sizeof(bfloat16_t), row + start * r.columns,
                          row_scale + start * (r.columns / 32), count, r.columns, r.worker_index, r.worker_count);
    }
    return;
  }
  auto probs = ProbabilityRows(r, inputs, launch, start, count);
  ExecuteMxQuantRange(r, source, gradient, row, row_scale, column, column_scale, base, begin, count, probs);
}

__aicore__ inline void ExecuteMxQuantTask(const MulticoreRuntime::TaskDesc& task, GM_ADDR* input_list,
                                         const __gm__ MxLaunchDescriptor* launch) {
  const bool backward = static_cast<uint32_t>(task.task_type) == MX_SWIGLU_GRAD_TASK;
  const uint32_t group_slot = backward ? 2 : 1;
  AscendC::GlobalTensor<uint64_t> records;
  records.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(
    input_list[task.inputs[group_slot + 1].input_position]));
  MxQuantDescriptor record;
  auto values = reinterpret_cast<uint64_t*>(&record);
  for (uint32_t index = 0; index < sizeof(record) / sizeof(uint64_t); ++index)
    values[index] = records.GetValue(task.extra_value_0 * (sizeof(record) / sizeof(uint64_t)) + index);
  if (!IsMxQuantDescriptorValid(record) || record.task_type != static_cast<uint32_t>(task.task_type)) {
    AscendC::Trap();
    return;
  }
  const bool row_only = task.num_outputs == 2 && record.task_type == MX_QUANT_TASK;
  if (!row_only && task.num_outputs != 4) {
    AscendC::Trap();
    return;
  }
  ExecuteMxQuant(record, input_list[task.inputs[0].input_position],
    backward ? input_list[task.inputs[1].input_position] : nullptr,
    input_list[task.inputs[group_slot].input_position], input_list[task.outputs[0].input_position],
    input_list[task.outputs[1].input_position], row_only ? nullptr : input_list[task.outputs[2].input_position],
    row_only ? nullptr : input_list[task.outputs[3].input_position], task.inputs[0].data_type == 1, input_list, launch);
}
}  // namespace MulticoreMx::replica
#endif
