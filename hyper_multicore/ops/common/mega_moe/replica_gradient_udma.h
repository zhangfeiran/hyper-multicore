/**
 * Copyright 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef HYPER_MULTICORE_REPLICA_GRADIENT_UDMA_H
#define HYPER_MULTICORE_REPLICA_GRADIENT_UDMA_H

#include "runtime/runtime_config.hpp"
#include "common/mega_moe/replica_gradient_bands.h"
#include "shmem.h"

namespace MulticoreRuntime {

__aicore__ inline uint32_t ReplicaGradientChunkSize(int64_t elements, int64_t offset, uint32_t chunk_elements) {
  return static_cast<uint32_t>(elements - offset < chunk_elements ? elements - offset : chunk_elements);
}

__aicore__ inline void ValidateReplicaGradientUdmaLayout(GM_ADDR scratch, uint64_t chunk_elements, uint64_t workers) {
  if (scratch == nullptr || reinterpret_cast<uint64_t>(scratch) % kReplicaFlagLineBytes != 0 ||
      chunk_elements == 0 || chunk_elements % 8 != 0 || chunk_elements > (1U << 19) ||
      workers != 4) {
    AscendC::Trap();
  }
}

#if !defined(__DAV_CUBE__) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
// Load a second independent tile before waiting on the first. Four 32 KiB
// ranges occupy the same 128 KiB UB allocation as two serial 64 KiB ranges.
__aicore__ inline void AddStagedReplicaTiles(AscendC::GlobalTensor<float> &home,
                                            AscendC::GlobalTensor<float> &guest,
                                            AscendC::LocalTensor<float> storage, uint32_t count) {
  constexpr uint32_t width = 8192;
  for (uint32_t slot = 0; slot < 2 && slot * width < count; ++slot) {
    const uint32_t start = slot * width;
    const uint32_t size = count - start < width ? count - start : width;
    LoadReplicaGradientBlock<false>(storage[2 * start], storage[2 * start + width],
                                    home, guest, start, size, slot);
  }
  for (uint32_t offset = 0; offset < count; offset += width) {
    const uint32_t slot = (offset / width) % 2;
    const uint32_t size = count - offset < width ? count - offset : width;
    auto local = storage[2 * slot * width];
    auto fetched = storage[(2 * slot + 1) * width];
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(slot);
    AscendC::Add(local, local, fetched, size);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(slot);
    AscendC::SetAtomicNone();
    AscendC::DataCopyExtParams params{1, size * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPad(home[offset], local, params);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(slot);
    const uint32_t next = offset + 2 * width;
    if (next < count) {
      const uint32_t length = count - next < width ? count - next : width;
      LoadReplicaGradientBlock<false>(local, fetched, home, guest, next, length, slot);
    }
  }
  // Both arithmetic slots must drain before reusing the network bank or publishing ACK.
  AscendC::PipeBarrier<PIPE_ALL>();
}

// Two independent peers already assigned to a single team. They share the
// same symmetric guest address and QP number, never a (peer, QP) queue.
// Keep one bank per peer and reuse it only after the previous add drained.
// Even when the destinations alias, each lane still owns precisely the same
// indices in both passes and commits the smaller peer first.
__aicore__ inline void AddTwoReplicaGradientsUdma(
    GM_ADDR first, GM_ADDR second, GM_ADDR source, int64_t elements, uint32_t peer, uint32_t other,
    uint32_t worker, uint32_t workers, GM_ADDR scratch, uint32_t chunk, uint32_t qp) {
  ValidateReplicaGradientUdmaLayout(scratch, chunk, workers);
  if (peer >= other || other >= aclshmem_n_pes() || peer == aclshmem_my_pe() || other == aclshmem_my_pe() ||
      worker >= workers || qp != worker + 1 || qp >= aclshmemi_udma_qp_info_fetch()->qp_num ||
      !(aclshmemi_get_state()->topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA) ||
      !(aclshmemi_get_state()->topo_list[other] & ACLSHMEM_TRANSPORT_UDMA)) {
    AscendC::Trap();
  }
  const int64_t begin = static_cast<int64_t>(worker) * chunk;
  if (begin >= elements) return;
  const int64_t stride = static_cast<int64_t>(workers) * chunk;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> arithmetic;
  AscendC::TBuf<AscendC::TPosition::VECOUT> wqe;
  constexpr uint32_t wqe_bytes = ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE;
  pipe.InitBuffer(arithmetic, 4 * 8192 * sizeof(float));
  pipe.InitBuffer(wqe, 2 * wqe_bytes);
  auto local = arithmetic.Get<float>();
  auto *commands = reinterpret_cast<__ubuf__ uint8_t *>(wqe.Get<uint8_t>().GetPhyAddr());
  auto *remote = reinterpret_cast<__gm__ uint8_t *>(source);
  auto *staging = reinterpret_cast<__gm__ float *>(scratch) + worker * 2 * chunk;
  const uint32_t initial = ReplicaGradientChunkSize(elements, begin, chunk);
  for (uint32_t j = 0; j < 2; ++j) {
    aclshmemx_udma_qp_get_nbi<uint8_t>(reinterpret_cast<__gm__ uint8_t *>(staging + j * chunk),
        remote + begin * sizeof(float), commands + j * wqe_bytes, initial * sizeof(float),
        j == 0 ? peer : other, qp, EVENT_ID0);
  }
  for (int64_t offset = begin; offset < elements; offset += stride) {
    const uint32_t size = ReplicaGradientChunkSize(elements, offset, chunk);
    const int64_t next = offset + stride;
    for (uint32_t j = 0; j < 2; ++j) {
      const uint32_t src = j == 0 ? peer : other;
      aclshmemx_udma_qp_quiet(src, qp);
      AscendC::GlobalTensor<float> home, guest;
      home.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(j == 0 ? first : second) + offset, size);
      guest.SetGlobalBuffer(staging + j * chunk, size);
      AddStagedReplicaTiles(home, guest, local, size);
      if (next < elements) {
        const uint32_t n = ReplicaGradientChunkSize(elements, next, chunk);
        aclshmemx_udma_qp_get_nbi<uint8_t>(reinterpret_cast<__gm__ uint8_t *>(staging + j * chunk),
            remote + next * sizeof(float), commands + j * wqe_bytes, n * sizeof(float), src, qp, EVENT_ID0);
      }
    }
  }
  pipe.Destroy();
}
#endif

// A caller must reserve every (peer, qp) for this helper alone.
// Source/slot iteration remains in the caller's existing deterministic order.
template <bool Pipeline = false>
__aicore__ inline void AddReplicaGradientUdma(GM_ADDR output, GM_ADDR source, int64_t elements,
                                             int32_t peer, int32_t worker, int32_t workers,
                                             GM_ADDR scratch, uint32_t chunk_elements, uint32_t qp) {
#if !defined(__DAV_CUBE__) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
  ValidateReplicaGradientUdmaLayout(scratch, chunk_elements, workers);
  if (peer < 0 || peer >= aclshmem_n_pes() || elements <= 0 || worker < 0 || worker >= workers) {
    AscendC::Trap();
  }
  const int64_t stride = static_cast<int64_t>(workers) * chunk_elements;
  int64_t offset = static_cast<int64_t>(worker) * chunk_elements;
  if (peer == aclshmem_my_pe() ||
      (aclshmemi_get_state()->topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA) == 0) {
    // Two guests of one expert may have different transports. Use the
    // same owner for each FP32 element across peers: the mapped reader's
    // internal 4K tiles must not redistribute the UDMA chunks among lanes.
    for (; offset < elements; offset += stride) {
      const auto bytes = offset * sizeof(float);
      const auto count = ReplicaGradientChunkSize(elements, offset, chunk_elements);
      AddReplicaGradient(output + bytes, source + bytes, count, peer, 0, 1);
    }
    return;
  }
  if (qp >= aclshmemi_udma_qp_info_fetch()->qp_num) {
    AscendC::Trap();
  }
  if (offset >= elements) {
    return;
  }
  // Keep network banks unchanged while amortizing arithmetic fences over 64 KiB tiles.
  constexpr uint32_t tile_elements = 16384;
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> arithmetic;
  AscendC::TBuf<AscendC::TPosition::VECOUT> wqe;
  pipe.InitBuffer(arithmetic, 2 * tile_elements * sizeof(float));
  pipe.InitBuffer(wqe, ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE);
  auto local = arithmetic.Get<float>();
  auto fetched = local[tile_elements];
  auto *wqe_bytes = reinterpret_cast<__ubuf__ uint8_t *>(wqe.Get<uint8_t>().GetPhyAddr());
  auto *remote = reinterpret_cast<__gm__ uint8_t *>(source);
  auto *staging = reinterpret_cast<__gm__ float *>(scratch) +
                  static_cast<int64_t>(worker) * 2 * chunk_elements;
  const uint32_t initial = ReplicaGradientChunkSize(elements, offset, chunk_elements);
  aclshmemx_udma_qp_get_nbi<uint8_t>(reinterpret_cast<__gm__ uint8_t *>(staging),
      remote + offset * sizeof(float), wqe_bytes, initial * sizeof(float), peer, qp, EVENT_ID0);
  uint32_t bank = 0;
  while (offset < elements) {
    aclshmemx_udma_qp_quiet(peer, qp);
    const int64_t next = offset + stride;
    const uint32_t count = ReplicaGradientChunkSize(elements, offset, chunk_elements);
    if (next < elements) {
      const uint32_t next_count = ReplicaGradientChunkSize(elements, next, chunk_elements);
      aclshmemx_udma_qp_get_nbi<uint8_t>(
          reinterpret_cast<__gm__ uint8_t *>(staging + (1 - bank) * chunk_elements),
          remote + next * sizeof(float), wqe_bytes, next_count * sizeof(float), peer, qp, EVENT_ID0);
    }
    AscendC::GlobalTensor<float> home, guest;
    home.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output) + offset, count);
    guest.SetGlobalBuffer(staging + bank * chunk_elements, count);
    if constexpr (Pipeline) {
      AddStagedReplicaTiles(home, guest, local, count);
    } else {
      for (uint32_t tile = 0; tile < count; tile += tile_elements) {
        const uint32_t size = count - tile < tile_elements ? count - tile : tile_elements;
        AscendC::DataCopyExtParams params{1, size * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> padding{false, 0, 0, 0};
        AscendC::DataCopyPad(local, home[tile], params, padding);
        AscendC::DataCopyPad(fetched, guest[tile], params, padding);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Add(local, local, fetched, size);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::SetAtomicNone();
        AscendC::DataCopyPad(home[tile], local, params);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
      }
    }
    bank = 1 - bank;
    offset = next;
  }
  pipe.Destroy();
#else
  AddReplicaGradient(output, source, elements, peer, worker, workers);
#endif
}

}  // namespace MulticoreRuntime
#endif  // HYPER_MULTICORE_REPLICA_GRADIENT_UDMA_H
