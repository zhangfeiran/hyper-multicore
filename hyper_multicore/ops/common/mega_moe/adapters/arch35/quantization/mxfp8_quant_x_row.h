// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "dynamic_mx_quant/inc/kernel_utils.h"
#include "dynamic_mx_quant/arch35/dynamic_mx_quant_tail_axis_fp8.h"

namespace MulticoreMx {
__aicore__ inline void QuantizeMxInputRows(GM_ADDR source, GM_ADDR output, GM_ADDR scale, int64_t rows,
                                           uint32_t width, uint32_t lane, uint32_t workers) {
  using namespace AscendC;
  const int64_t rows_per_worker = (rows + workers - 1) / workers;
  const int64_t row_start = lane * rows_per_worker;
  if (row_start >= rows) return;
  const uint32_t active = (rows + rows_per_worker - 1) / rows_per_worker;
  DynamicMxQuantTailAxisTilingData tiling{};
  tiling.roundMode = 4;
  tiling.blockSize = 32;
  tiling.totalCoreNum = workers;
  tiling.usedCoreNum = active;
  tiling.rowTileNum = active;
  tiling.colTileNum = 1;
  tiling.rowNum = rows;
  tiling.colNum = width;
  tiling.colTailLen = width;
  tiling.rowNormalBlockNum = rows_per_worker;
  tiling.rowTailLen = rows - (active - 1) * rows_per_worker;
  // Budget 192 KiB of Ascend950's 248 KiB UB for the provider's double buffers.
  constexpr uint32_t kUbBytes = 192 * 1024;
  constexpr uint32_t kUbReserve = 2048;
  constexpr uint32_t kGroupsPerTile = 8;
  constexpr uint32_t kBytesPerTile = 256 * (2 * sizeof(bfloat16_t) + 2) +
                                     kGroupsPerTile * 2 * (sizeof(bfloat16_t) + 1 + sizeof(uint16_t));
  tiling.maxUbBlockNum = (kUbBytes - kUbReserve) / kBytesPerTile * kGroupsPerTile;
  const int64_t overflow_mode = GetCtrlSpr<60, 60>();
  {
    DynamicMxQuant::DynamicMxQuantTailAxisFP8<bfloat16_t, fp8_e4m3fn_t, 1> quant;
    quant.Init(source, output, scale, &tiling, lane);
    quant.Process();
    PipeBarrier<PIPE_ALL>();
  }
  SetCtrlSpr<60, 60>(overflow_mode);
}
}  // namespace MulticoreMx
