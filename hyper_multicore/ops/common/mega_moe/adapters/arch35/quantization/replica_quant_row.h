// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "dynamic_mx_quant/inc/kernel_utils.h"
#include "dynamic_mx_quant/arch35/dynamic_mx_quant_tail_axis_fp8.h"

namespace MulticoreMx::replica {
__aicore__ inline int64_t MxSourcePacketWidth(int64_t hidden) {
  return (hidden + hidden / 32 + 31) / 32 * 32;
}

__aicore__ inline void UnpackMxInputRows(GM_ADDR source, GM_ADDR output, GM_ADDR scale, int64_t rows,
                                         uint32_t width, uint32_t lane, uint32_t workers) {
  using namespace AscendC;
  const int64_t rows_per_worker = (rows + workers - 1) / workers;
  const int64_t first = lane * rows_per_worker;
  if (first >= rows) return;
  const int64_t end = first + rows_per_worker < rows ? first + rows_per_worker : rows;
  const uint32_t scale_width = width / 32;
  const uint32_t packet_width = MxSourcePacketWidth(width);
  constexpr uint32_t kUbBytes = 128 * 1024;
  if (packet_width > kUbBytes) {
    Trap();
    return;
  }
  const uint32_t rows_in_ub = kUbBytes / packet_width;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, rows_in_ub * packet_width);
  const auto data_tile = buffer.Get<uint8_t>();
  const auto scale_tile = data_tile[rows_in_ub * width];
  GlobalTensor<uint8_t> packets, data_output, scale_output;
  packets.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source));
  data_output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(output));
  scale_output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(scale));
  const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
  for (int64_t row = first; row < end; row += rows_in_ub) {
    const uint16_t block_rows = end - row < rows_in_ub ? end - row : rows_in_ub;
    DataCopyPad(data_tile, packets[row * packet_width],
                DataCopyExtParams{block_rows, width, packet_width - width, 0, 0}, pad);
    DataCopyPad(scale_tile, packets[row * packet_width + width],
                DataCopyExtParams{block_rows, scale_width, packet_width - scale_width, 0, 0}, pad);
    SetFlag<HardEvent::MTE2_MTE3>(0);
    WaitFlag<HardEvent::MTE2_MTE3>(0);
    DataCopyPad(data_output[row * width], data_tile, DataCopyExtParams{block_rows, width, 0, 0, 0});
    DataCopyPad(scale_output[row * scale_width], scale_tile, DataCopyExtParams{block_rows, scale_width, 0, 0, 0});
    SetFlag<HardEvent::MTE3_MTE2>(0);
    WaitFlag<HardEvent::MTE3_MTE2>(0);
  }
  SetFlag<HardEvent::MTE3_S>(0);
  WaitFlag<HardEvent::MTE3_S>(0);
}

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
}  // namespace MulticoreMx::replica
