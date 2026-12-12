// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once
// MXFP8 task dispatch shared by forward and backward native entries.
#include "kernel_operator.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_byte_tensor_list.h"
#include "common/mega_moe/contracts/mx_replica_edges.h"
#include "runtime/worker_kernel.h"
#include "common/mega_moe/invocation_protocol.h"
#include "common/mega_moe/transport_task.h"
#ifdef __DAV_CUBE__
#include "common/mega_moe/adapters/arch35/gmm/mxfp8_worker.h"
#else
#include "common/mega_moe/adapters/arch35/quantization/dual_axis_mxfp8_worker.h"
#include "common/mega_moe/adapters/arch35/mx_replica_prefetch.h"
#include "common/mega_moe/gradient_band_producer.h"
#include "common/mega_moe/replica_gradient_udma.h"
#endif

namespace MulticoreRuntime {
class MxTaskWorker : public KernelWorkerBase<MxTaskWorker, VectorWorkerPolicy::ALL,
                                           RuntimeStorageBoundsPolicy::NATIVE_TILING,
                                           MulticoreMoE::InvocationProtocol> {
 public:
  static constexpr uint32_t EVENT_IDX = 65;
  static constexpr uint32_t DIAGNOSTIC_IDX = 66;
  static constexpr uint32_t TILING_IDX = 67;

  __aicore__ inline void PrefetchMxWeights() {
#if !defined(__DAV_CUBE__)
    const auto launch = reinterpret_cast<const __gm__ MulticoreMx::MxLaunchDescriptor *>(input_list[TILING_IDX]);
    MulticoreMx::PrefetchMxReplicaWeights(input_list, launch, worker_id_);
#endif
  }

  __aicore__ inline void ReturnMxGradients() {
#if !defined(__DAV_CUBE__)
    constexpr uint32_t return_position = MulticoreMx::kMxBackwardReturnPort;
    auto launch = reinterpret_cast<__gm__ MulticoreMx::MxLaunchDescriptor *>(input_list[TILING_IDX]);
    if (!MulticoreMx::HasMxReplicaTail(launch->buffer_count, return_position) ||
        worker_id_ % 2 != 0 || worker_id_ >= 8) return;
    const uint64_t words = launch->buffer_bytes[return_position] / sizeof(uint64_t);
    const auto table = reinterpret_cast<__gm__ const uint64_t *>(input_list[return_position]);
    if (words < 35 || (table[0] != 2 && table[0] != 3) ||
        table[1] != 3 || table[2] < 19 || table[2] > words - 16) {
      AscendC::Trap();
    }
    // Both projections use the same edges. Each helper finishes its W2 reads
    // before W13; W13's final ACK therefore releases both guest banks.
    ReturnMxProjection(table + table[1], table[2] - table[1], launch->ep,
                       launch->experts / launch->ep, table[0] == 2);
    ReturnMxProjection(table + table[2], words - table[2], launch->ep,
                       launch->experts / launch->ep, true);
#endif
  }

  __aicore__ inline void ExecuteComputeKernel(TaskDesc task) {
    auto launch = reinterpret_cast<__gm__ MulticoreMx::MxLaunchDescriptor*>(input_list[TILING_IDX]);
    if (task.num_inputs > 4 || task.num_outputs > 4) AscendC::Trap();
    for (uint32_t i = 0; i < task.num_inputs; ++i)
      if (task.inputs[i].input_position >= launch->buffer_count) AscendC::Trap();
    for (uint32_t i = 0; i < task.num_outputs; ++i)
      if (task.outputs[i].input_position >= launch->buffer_count) AscendC::Trap();
    switch (static_cast<uint32_t>(task.task_type)) {
      case 0:
      case 10: break;
#ifdef __DAV_CUBE__
      case 142: MulticoreMx::ExecuteMxGmmTask(task, input_list, launch); break;
#else
      case 143:
      case 145:
      case 146:
        MulticoreMx::ExecuteMxQuantTask(task, input_list, launch); break;
      case 105:
      case 141:
        if (task.inputs[1].data_type == 1) {
          if (task.task_type != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL) AscendC::Trap();
          const int64_t packet_width = MulticoreMx::MxSourcePacketWidth(launch->hidden);
          // Mirrors the packed Dispatch flags in the MX Python graph.
          constexpr uint32_t kPacketRowOffsets = 1U << 5;
          constexpr uint32_t kPacketEmptyCredits = 1U << 6;
          const bool fold_empty = task.extra_value_1 & kPacketEmptyCredits;
          if (task.extra_value_1 & kPacketRowOffsets) {
            MulticoreMoE::ExecuteTransfer<uint8_t, true>(
                task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], packet_width, fold_empty);
          } else {
            MulticoreMoE::ExecuteTransfer<uint8_t>(
                task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], packet_width, fold_empty);
          }
        } else {
          MulticoreMoE::ExecuteTransfer<bfloat16_t>(task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX]);
        }
        break;
#endif
      default: AscendC::Trap();
    }
  }

 private:
#if !defined(__DAV_CUBE__)
  struct GradientEdge {
    uint32_t peer, slot, home_expert, event;
  };

  __aicore__ inline GradientEdge ReadGradientEdge(const __gm__ uint64_t *record, uint32_t index,
                                                  uint32_t ep, uint32_t home, bool incoming) {
    const uint32_t rank = record[1], slots = record[2];
    if (record[0] == MulticoreMx::kMxDeviceGradientRecord) {
      const uint32_t target = incoming ? rank : index / slots;
      const uint32_t slot = incoming ? index : index % slots;
      const auto copies = reinterpret_cast<const __gm__ int32_t *>(record[10]);
      const int32_t expert = copies[target * slots + slot];
      if (expert == -1) return {ep, 0, 0, 0};
      if (expert < 0 || expert >= home * ep || expert / home == target) AscendC::Trap();
      const uint32_t owner = expert / home, home_expert = expert % home;
      if (incoming) {
        return {owner, slot, home_expert, static_cast<uint32_t>(record[16 + home + slot])};
      }
      if (owner != rank) return {ep, 0, 0, 0};
      return {target, slot, home_expert, static_cast<uint32_t>(record[16 + home_expert])};
    }
    const auto row = incoming ? record + 16 + 3 * index : record + 16 + 3 * record[10] + 4 * index;
    if (row[0] >= ep || row[1] >= slots || (!incoming && row[2] >= home)) AscendC::Trap();
    return {static_cast<uint32_t>(row[0]), static_cast<uint32_t>(row[1]),
            incoming ? 0 : static_cast<uint32_t>(row[2]), static_cast<uint32_t>(row[incoming ? 2 : 3])};
  }

  __aicore__ inline void ReturnMxProjection(__gm__ const uint64_t *record, uint64_t words, uint32_t ep,
                                           uint32_t local_experts, bool acknowledge) {
    constexpr uint32_t helpers = MulticoreMx::kMxReplicaHelpers;
    const uint32_t rank = record[1], slots = record[2], epoch = record[3], worker = worker_id_ / 2;
    const bool device_edges = record[0] == MulticoreMx::kMxDeviceGradientRecord;
    const uint64_t elements = record[4];
    const uint64_t incoming_count = device_edges ? slots : record[10];
    const uint64_t owned_count = device_edges ? ep * slots : record[11];
    const uint64_t qp_offset = device_edges ? 16 + local_experts : 16 + 3 * incoming_count + 4 * owned_count;
    if ((!device_edges && record[0] != 9) || (device_edges && (!record[10] || record[11] != 0)) ||
        rank >= ep || slots == 0 || slots >= local_experts || epoch == 0 || elements == 0 ||
        incoming_count > slots || owned_count > ep * slots || record[14] != helpers ||
        record[15] != qp_offset || words != qp_offset + ep * helpers) {
      AscendC::Trap();
    }
    const auto output = reinterpret_cast<GM_ADDR>(record[5]);
    const auto guest = reinterpret_cast<GM_ADDR>(record[6]);
    const auto ready = reinterpret_cast<GM_ADDR>(record[7]);
    const auto ack = reinterpret_cast<GM_ADDR>(record[8]);
    const auto done = reinterpret_cast<GM_ADDR>(record[9]);
    const auto scratch = reinterpret_cast<GM_ADDR>(record[12]);
    const uint32_t home = local_experts - slots;
    // Publish all local producers before waiting for any remote producer or ACK.
    if (worker == 0) {
      for (uint32_t i = 0; i < incoming_count; ++i) {
        const auto edge = ReadGradientEdge(record, i, ep, home, true);
        if (edge.peer == ep) continue;
        WaitForDependency(edge.event, 5);
        aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(ready +
            (rank * slots + edge.slot) * kReplicaFlagLineBytes), epoch, ACLSHMEM_SIGNAL_SET, edge.peer);
      }
    }
    for (uint32_t i = 0; i < owned_count; ++i) {
      const auto edge = ReadGradientEdge(record, i, ep, home, false);
      if (edge.peer == ep) continue;
      WaitForDependency(edge.event, 5);
      WaitReplicaEpoch(reinterpret_cast<uint64_t>(ready) + (edge.peer * slots + edge.slot) * kReplicaFlagLineBytes, epoch);
      const uint32_t qp = record[qp_offset + edge.peer * helpers + worker];
      AddReplicaGradientUdma(output + edge.home_expert * elements * sizeof(float),
                            guest + edge.slot * elements * sizeof(float), elements,
                            edge.peer, worker, helpers, scratch, record[13], qp);
    }
    if (!acknowledge) return;
    PublishReplicaEpoch(done + worker * kReplicaFlagLineBytes, epoch);
    if (worker == 0) {
      for (uint32_t i = 0; i < helpers; ++i) {
        WaitReplicaEpoch(reinterpret_cast<uint64_t>(done) + i * kReplicaFlagLineBytes, epoch);
      }
      for (uint32_t i = 0; i < owned_count; ++i) {
        const auto edge = ReadGradientEdge(record, i, ep, home, false);
        if (edge.peer == ep) continue;
        aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(ack +
            (rank * slots + edge.slot) * kReplicaFlagLineBytes), epoch, ACLSHMEM_SIGNAL_SET, edge.peer);
      }
      for (uint32_t i = 0; i < incoming_count; ++i) {
        const auto edge = ReadGradientEdge(record, i, ep, home, true);
        if (edge.peer == ep) continue;
        WaitReplicaEpoch(reinterpret_cast<uint64_t>(ack) + (edge.peer * slots + edge.slot) * kReplicaFlagLineBytes,
                         epoch);
      }
    }
  }
#endif
};
}  // namespace MulticoreRuntime

__aicore__ inline void RunMegaMoeMxfp8(GM_ADDR buffers, GM_ADDR runtime, GM_ADDR events,
                                     GM_ADDR diagnostic, GM_ADDR launch_metadata) {
  auto launch = reinterpret_cast<__gm__ MulticoreMx::MxLaunchDescriptor*>(launch_metadata);
  if (launch->magic != MulticoreMx::MX_LAUNCH_MAGIC || launch->version != 1 || launch->reserved != 0 ||
      launch->buffer_count == 0 || launch->buffer_count > 64 ||
      !MulticoreMx::IsMxLaunchTopologyValid(launch->ep, launch->experts) ||
      !MulticoreRuntime::usesExplicitWorkerQueues(runtime)) AscendC::Trap();
  auto words = reinterpret_cast<__gm__ uint64_t*>(buffers);
  const uint64_t offset = words[0];
  if (!MulticoreMx::IsMxByteListHeaderValid(offset, launch->buffer_count)) AscendC::Trap();
  auto pointers = words + offset / sizeof(uint64_t);
  GM_ADDR inputs[68] = {};
  for (uint32_t i = 0; i < launch->buffer_count; ++i) {
    if (!MulticoreMx::IsMxByteVectorShapeValid(words[1 + 2 * i], words[2 + 2 * i], launch->buffer_bytes[i]))
      AscendC::Trap();
    inputs[i] = reinterpret_cast<GM_ADDR>(pointers[i]);
  }
  inputs[64] = runtime;
  inputs[65] = events;
  inputs[66] = diagnostic;
  inputs[67] = launch_metadata;
  MulticoreRuntime::MxTaskWorker worker;
  worker.Init(AscendC::GetBlockIdx(), runtime, inputs);
  worker.PrefetchMxWeights();
  worker.Process();
  worker.ReturnMxGradients();
}
