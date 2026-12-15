// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#ifndef HYPER_MULTICORE_MX_REPLICA_QUANT_DESCRIPTOR_H_
#define HYPER_MULTICORE_MX_REPLICA_QUANT_DESCRIPTOR_H_
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include "mx_row_wave.h"

namespace MulticoreMx::replica {
constexpr uint32_t MX_FP8_E4M3FN_GE_TYPE = 36;
constexpr uint32_t MX_QUANT_MAGIC = 0x4D585154;
constexpr uint32_t MX_QUANT_TASK = 143;
constexpr uint32_t MX_SWIGLU_TASK = 145;
constexpr uint32_t MX_SWIGLU_GRAD_TASK = 146;

struct MxQuantDescriptor {
  uint32_t magic;
  uint16_t version, input_bytes;
  uint32_t columns, expert_index, worker_index, worker_count;
  uint32_t block_rows, block_columns, task_type, size;
  float clamp_limit;
  // V3 binds a probability buffer and a BF16 origin after the normal graph
  // ports. A zero stride denotes local rows with a separate dP output port.
  uint32_t probability_port;
  uint64_t probability_stride, reserved;
};
static_assert(sizeof(MxQuantDescriptor) == 64, "MX quant descriptor size mismatch");
static_assert(offsetof(MxQuantDescriptor, columns) == 8, "MX quant column offset mismatch");
static_assert(offsetof(MxQuantDescriptor, clamp_limit) == 40, "MX quant clamp offset mismatch");

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxQuantTaskShapeValid(const MxQuantDescriptor& r) {
  switch (r.task_type) {
    case MX_QUANT_TASK:
      return r.columns % 64 == 0 && r.block_columns == 256 && r.clamp_limit == 0.0f;
    case MX_SWIGLU_TASK:
      return r.columns % 64 == 0 && r.block_columns == 256;
    case MX_SWIGLU_GRAD_TASK:
      return r.columns % 128 == 0 && r.block_columns == 128;
    default:
      return false;
  }
}

#ifdef __NPU_ARCH__
__aicore__
#endif
inline bool IsMxQuantDescriptorValid(const MxQuantDescriptor& r) {
  const bool wave = r.reserved == 1 || r.reserved == 2;
  const bool plain = r.version == (wave ? 4 : 2) && r.probability_port == 0 && r.probability_stride == 0;
  const bool weighted = r.version == (wave ? 5 : 3) && r.probability_port > 0 && r.probability_port < 63 &&
                        r.probability_stride <= UINT32_MAX && r.task_type != MX_QUANT_TASK;
  return r.magic == MX_QUANT_MAGIC && (plain || weighted) && (wave || r.reserved == 0)
    && r.size == sizeof(r) && r.input_bytes == 2
    && r.columns > 0 && r.worker_index < r.worker_count && r.block_rows == 64
    && r.clamp_limit >= 0.0f && r.clamp_limit <= FLT_MAX && IsMxQuantTaskShapeValid(r);
}
}  // namespace MulticoreMx::replica
#endif
