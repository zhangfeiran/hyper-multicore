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
#include "common/mega_moe/home_prefix.h"
#include "common/mega_moe/contracts/mx_row_wave.h"
#endif

namespace MulticoreRuntime {
class MxTaskWorker : public KernelWorkerBase<MxTaskWorker, VectorWorkerPolicy::ALL,
                                           RuntimeStorageBoundsPolicy::NATIVE_TILING,
                                           MulticoreMoE::InvocationProtocol, true> {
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
    if (!MulticoreMx::HasMxReplicaTail(launch->buffer_count, return_position)) return;
    auto team = MulticoreMx::MxGradientWorker(worker_id_);
    if (team.id >= MulticoreMx::kMxMaxGradientTeams || team.lane >= MulticoreMx::kMxReplicaHelpers) return;
    const uint64_t words = launch->buffer_bytes[return_position] / sizeof(uint64_t);
    const auto table = reinterpret_cast<__gm__ const uint64_t *>(input_list[return_position]);
    if (words < 35 || (table[0] != 2 && table[0] != 3) ||
        table[1] != 3 || table[2] < 19 || table[2] > words - 16) {
      AscendC::Trap();
    }
    const auto down = table + table[1], up = table + table[2];
    if (UsesGradientTeams(down[0]) || UsesGradientTeams(up[0])) {
      if (table[0] != 3 || down[0] != up[0] || down[1] != up[1] || down[2] != 1 || up[2] != 1 ||
          !down[10] || down[10] != up[10] || down[11] != up[11] || (down[11] != 2 && down[11] != 4) ||
          (down[0] != MulticoreMx::kMxTeamGradientRecord && down[11] != 4) ||
          launch->ep == 0 || launch->experts / launch->ep < 2) AscendC::Trap();
      AssignGradientTeams(down, launch->ep, launch->experts / launch->ep - 1, team);
    }
    if (team.id >= team.count) return;
    const bool handoff = team.count > 1 &&
        launch->buffer_bytes[MulticoreMx::kMxBackwardWeightPort] == sizeof(MulticoreMx::MxUdmaWeightReady);
    if (handoff) {
      // Prefetch and return use QP lane+1 on every peer. Team zero has
      // already drained both weight projections in PrefetchMxWeights().
      // Its W2 completion slots are otherwise unused with the joint ACK.
      // The later W13 done value is also a valid witness for a late reader.
      if (down[9] == 0 || down[9] % kReplicaFlagLineBytes || down[9] != up[9] ||
          !down[3] || down[3] >= INT32_MAX || up[3] != down[3] + 1) AscendC::Trap();
      const uint64_t fence = down[9] + team.lane * kReplicaFlagLineBytes;
      if (team.id == 0) {
        PublishReplicaEpoch(reinterpret_cast<GM_ADDR>(fence), down[3]);
      } else {
        WaitReplicaEpoch(fence, down[3]);
      }
    }
    // Both projections use the same edges. Each helper finishes its W2 reads
    // before W13; W13's final ACK therefore releases both guest banks.
    ReturnMxProjection(table + table[1], table[2] - table[1], launch->ep,
                       launch->experts / launch->ep, table[0] == 2, team, handoff);
    ReturnMxProjection(table + table[2], words - table[2], launch->ep,
                       launch->experts / launch->ep, true, team, handoff);
#endif
  }

#ifndef __DAV_CUBE__
  static constexpr uint32_t kHomeOutput = 1U << 29;
  static constexpr uint32_t kPeerDrain = 1U << 26;

  // Scalar and unstriped writes use QP0. The scratch is consumed when the WQE is posted.
  // GM sources are private to this call and live through the final quiet.
  struct CombinePost {
    static constexpr bool kDeferred = true;
    template <typename T>
    __aicore__ static inline void Issue(GM_ADDR dst, GM_ADDR src, int64_t count, int32_t peer,
                                       MulticoreMoE::plane::TransferEngine engine) {
      namespace device = hyper_multicore::shmem::cann::device;
      uint64_t addr, size;
      device::query_mte_resources(peer, addr, size);
      if (engine != MulticoreMoE::plane::TransferEngine::Udma || size < ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE ||
          count <= 0 || count > (1U << 28) / sizeof(T)) {
        AscendC::Trap();
        return;
      }
      auto scratch = reinterpret_cast<__ubuf__ uint8_t *>(addr);
      aclshmemx_udma_qp_put_nbi<uint8_t>(dst, src, scratch, static_cast<uint32_t>(count * sizeof(T)), peer, 0, 0);
    }
  };

  // Forward Combine only. The worker has already acquired the first Down
  // fence. A remote may own zero rows, one contiguous half or a crossing
  // span. Retain one sender and publish exactly one credit after both puts.
  template <class Put = MulticoreMoE::CompletePut>
  __aicore__ inline void CombineHomeRows(const TaskDesc &task, __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    namespace plane = hyper_multicore::shmem::data_plane;
    const int64_t experts = launch->experts, local = experts / launch->ep, width = launch->hidden;
    const uint64_t index = task.inputs[3].base_ptr_offset;
    const uint32_t tail = task.extra_value_0 ^ kHomeOutput;
    const int64_t peer = task.task_index / local, slot = task.task_index % local;
    const auto engine = static_cast<plane::TransferEngine>(static_cast<uint32_t>(GetShmemTransferEngine(task)) >> 4);
    if (task.task_type != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL || engine != plane::TransferEngine::Udma ||
        GetMegaMoeTransportPayload(task) != MegaMoeTransportPayload::TOKENS ||
        task.num_inputs != 4 || task.num_outputs != 1 || task.task_split_num != experts || width <= 0 ||
        index >= static_cast<uint64_t>(experts) || index != task.task_index || peer == launch->rank ||
        slot == local - 1 || task.inputs[1].data_type != 2 || task.inputs[1].input_position != 11 ||
        task.outputs[0].input_position != 12 || task.inputs[0].input_position != 13 ||
        task.inputs[2].input_position != 14 || task.inputs[3].input_position != 15 ||
        task.inputs[0].base_ptr_offset != index || task.inputs[2].base_ptr_offset != index ||
        launch->buffer_bytes[6] < local * sizeof(int64_t) || launch->buffer_bytes[13] < experts * sizeof(int64_t) ||
        launch->buffer_bytes[14] < experts * sizeof(int64_t) || launch->buffer_bytes[15] < experts * sizeof(int32_t) ||
        task.trigger_event >= runtime_event_capacity || tail >= runtime_event_capacity || tail == task.dependent_event) {
      AscendC::Trap();
      return;
    }
    const int64_t count = reinterpret_cast<__gm__ int32_t *>(input_list[15])[index];
    if (count < 0 || count % width || count / width > task.task_split_value) {
      AscendC::Trap();
      return;
    }
    if (count > 0) {
      const int64_t src = reinterpret_cast<__gm__ int64_t *>(input_list[14])[index];
      const int64_t dst = reinterpret_cast<__gm__ int64_t *>(input_list[13])[index];
      const auto ends = reinterpret_cast<const __gm__ int64_t *>(input_list[6]);
      const int64_t begin = slot == 0 ? 0 : ends[slot - 1], end = ends[slot];
      const int64_t limit = INT64_MAX / sizeof(bfloat16_t) - count;
      if (src < 0 || dst < 0 || src > limit || dst > limit || src % width || dst % width ||
          begin < 0 || end < begin || src / width < begin || (src + count) / width > end ||
          end > static_cast<int64_t>(launch->buffer_bytes[11] / sizeof(bfloat16_t)) / width ||
          dst + count > static_cast<int64_t>(launch->buffer_bytes[12] / sizeof(bfloat16_t))) {
        AscendC::Trap();
        return;
      }
      const int64_t cut = (begin + MulticoreMx::MxRowWaveCut(end - begin)) * width;
      const int64_t head = cut <= src ? 0 : (cut - src < count ? cut - src : count);
      auto target = input_list[12] + dst * sizeof(bfloat16_t);
      auto source = input_list[11] + src * sizeof(bfloat16_t);
      if (head) MulticoreMoE::TransferPayload<bfloat16_t, Put>(task, input_list, target, source, 0, head,
                                                        src, dst, width, peer, engine);
      if (head < count) {
        WaitForDependency(tail, 5);
        const int64_t bytes = head * sizeof(bfloat16_t);
        MulticoreMoE::TransferPayload<bfloat16_t, Put>(task, input_list, target + bytes, source + bytes, head,
                                                  count - head, src, dst, width, peer, engine);
      }
    }
    if constexpr (!Put::kDeferred) {
      plane::signal(reinterpret_cast<__gm__ int32_t *>(input_list[EVENT_IDX]) + task.trigger_event,
                    1, plane::SignalOp::Add, peer);
    }
  }

  __aicore__ inline void IssueCombine(TaskDesc &task, __gm__ MulticoreMx::MxLaunchDescriptor *launch) {
    namespace plane = hyper_multicore::shmem::data_plane;
    constexpr uint32_t slots = 7;
    const uint32_t peer = task.task_index / slots;
    const uint32_t experts = launch->experts;
    const uint32_t size_port = task.inputs[3].input_position;
    const uint64_t offset = task.inputs[3].base_ptr_offset;
    const bool final = offset >= experts;
    const bool home = !final && task.task_index % slots != slots - 1;
    task.extra_value_0 ^= kPeerDrain;
    if (launch->ep <= 0 || experts != slots * launch->ep || peer >= launch->ep || peer == launch->rank ||
        !MulticoreMx::MxUdmaPeer(peer) || task.task_type != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL ||
        task.num_inputs != 4 || task.num_outputs < 1 || task.task_split_num != experts ||
        task.inputs[1].data_type != 2 || (size_port != 15 && size_port != 16) ||
        task.inputs[0].input_position != size_port - 2 || task.inputs[2].input_position != size_port - 1 ||
        task.inputs[1].input_position != size_port - 4 || task.outputs[0].input_position != size_port - 3 ||
        task.inputs[0].base_ptr_offset != offset || task.inputs[2].base_ptr_offset != offset ||
        (final ? (offset != experts + peer || task.task_index % slots != slots - 1) : offset != task.task_index) ||
        task.trigger_event >= runtime_event_capacity) {
      AscendC::Trap();
      return;
    }
    const bool striped = (task.extra_value_1 & (1U << 7)) != 0;
    if (striped && (!(task.extra_value_1 & (1U << 9)) || plane::udma_qp_count() <= 5)) AscendC::Trap();
    if (size_port == 15 && home) {
      if (!(task.extra_value_0 & kHomeOutput)) AscendC::Trap();
      CombineHomeRows<CombinePost>(task, launch);
      return;
    }
    if (task.extra_value_0 != 0) AscendC::Trap();
    MulticoreMoE::ExecuteTransfer<bfloat16_t, false, CombinePost>(
        task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX]);
    // The last guest record owes all eight credits even if its own range is
    // empty. The receiver does not consume any part before termination.
    if (final) {
      aclshmemx_udma_qp_quiet(peer, 0);
      if (striped) aclshmemx_udma_qp_quiet(peer, 5);
      plane::signal(reinterpret_cast<__gm__ int32_t *>(input_list[EVENT_IDX]) + task.trigger_event,
                    slots + 1, plane::SignalOp::Add, peer);
    }
  }
#endif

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
      case 141: {
        GM_ADDR incoming = nullptr;
        const uint64_t offset = task.inputs[3].base_ptr_offset;
        const uint64_t entries = launch->experts + (offset >= launch->experts ? launch->ep : 0);
        if (offset >= launch->experts &&
            (task.num_inputs != 4 || offset >= entries ||
             task.inputs[0].base_ptr_offset != offset || task.inputs[2].base_ptr_offset != offset ||
             launch->buffer_bytes[task.inputs[0].input_position] < entries * sizeof(int64_t) ||
             launch->buffer_bytes[task.inputs[2].input_position] < entries * sizeof(int64_t) ||
             launch->buffer_bytes[task.inputs[3].input_position] < entries * sizeof(int32_t))) {
          AscendC::Trap();
          return;
        }
        const uint32_t port = task.extra_value_0;
        constexpr uint32_t kPacketRowOffsets = 1U << 5;
        if (port & kPeerDrain) {
          IssueCombine(task, launch);
          break;
        }
        if (port & kHomeOutput) {
          CombineHomeRows(task, launch);
          break;
        }
        if (port & MulticoreMoE::kHomePrefix) {
          if (task.inputs[1].data_type == 1) {
            const int64_t width = MulticoreMx::MxSourcePacketWidth(launch->hidden);
            MulticoreMoE::DispatchHomePrefix<uint8_t>(task, input_list, input_list[EVENT_IDX], launch, width,
                                                     (task.extra_value_1 & kPacketRowOffsets) ? width : 1);
          } else {
            MulticoreMoE::DispatchHomePrefix<bfloat16_t>(task, input_list, input_list[EVENT_IDX], launch,
                                                        launch->hidden, 1);
          }
          break;
        }
        if (port != 0) {
          const bool forward = MulticoreMx::HasMxReplicaTail(launch->buffer_count, MulticoreMx::kMxForwardWeightPort);
          if ((!forward && !MulticoreMx::HasMxReplicaTail(launch->buffer_count, MulticoreMx::kMxBackwardReturnPort)) ||
              port != (forward ? 15U : 16U) || port >= launch->buffer_count ||
              task.inputs[3].input_position != 4 || launch->buffer_bytes[port] < entries * sizeof(int32_t)) {
            AscendC::Trap();
            return;
          }
          incoming = input_list[port];
        }
        if (task.inputs[1].data_type == 1) {
          if (task.task_type != TaskType::TASK_SHMEM_PUT_MEM_SIGNAL) AscendC::Trap();
          const int64_t packet_width = MulticoreMx::MxSourcePacketWidth(launch->hidden);
          // Mirrors the packed Dispatch flags in the MX Python graph.
          constexpr uint32_t kPacketEmptyCredits = 1U << 6;
          const bool fold_empty = task.extra_value_1 & kPacketEmptyCredits;
          if (task.extra_value_1 & kPacketRowOffsets) {
            MulticoreMoE::ExecuteTransfer<uint8_t, true>(
                task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], packet_width, fold_empty, incoming);
          } else {
            MulticoreMoE::ExecuteTransfer<uint8_t>(
                task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], packet_width, fold_empty, incoming);
          }
        } else {
          MulticoreMoE::ExecuteTransfer<bfloat16_t>(
              task, input_list, input_list[TILING_IDX], input_list[EVENT_IDX], 0, false, incoming);
        }
        break;
      }
#endif
      default: AscendC::Trap();
    }
  }

 private:
#if !defined(__DAV_CUBE__)
  struct GradientEdge {
    uint32_t peer, slot, home_expert, event;
  };

  __aicore__ inline bool UsesGradientTeams(uint64_t version) {
    return version == MulticoreMx::kMxTeamGradientRecord || version == MulticoreMx::kMxAdaptiveGradientRecord ||
           MulticoreMx::MxGroupedReturn(version);
  }

  __aicore__ inline bool IsDeviceGradientRecord(uint64_t version) {
    return version == MulticoreMx::kMxDeviceGradientRecord ||
           version == MulticoreMx::kMxPipelinedGradientRecord ||
           version == MulticoreMx::kMxMappedGradientRecord ||
           UsesGradientTeams(version);
  }

  __aicore__ inline GradientEdge ReadGradientEdge(const __gm__ uint64_t *record, uint32_t index,
                                                  uint32_t ep, uint32_t home, bool incoming) {
    const uint32_t rank = record[1], slots = record[2];
    if (IsDeviceGradientRecord(record[0])) {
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

  __aicore__ inline void AssignGradientTeams(const __gm__ uint64_t *record, uint32_t ep, uint32_t home,
                                             MulticoreMx::MxGradientTeam &team) {
    // No host readback. Large expert sets keep the ordered single-team path.
    if (home > 64) return;
    const bool grouped = MulticoreMx::MxGroupedReturn(record[0]);
    if (!grouped && vector_num < 2 + (record[11] - 1) * 2 * MulticoreMx::kMxReplicaHelpers) return;
    const auto copies = reinterpret_cast<const __gm__ int32_t *>(record[10]);
    MulticoreMx::MxGradientTargets targets;
    for (uint32_t peer = 0; peer < ep; ++peer) {
      const int32_t expert = copies[peer];
      if (expert < 0 || expert / home != record[1]) continue;
      targets.Add(expert % home);
      if (!grouped && targets.repeated) return;
    }
    if (grouped) {
      targets.Assign(team, vector_num);
      return;
    }
    if (targets.edges < 2 || (record[0] == MulticoreMx::kMxAdaptiveGradientRecord && targets.edges < record[11])) {
      return;
    }
    team.count = targets.edges < record[11] ? targets.edges : record[11];
  }

  __aicore__ inline bool EmptyHomeExpert(uint32_t expert) {
    const auto ends = reinterpret_cast<const __gm__ int64_t *>(input_list[MulticoreMx::kMxBackwardGroupsPort]);
    return ends[expert] == (expert == 0 ? 0 : ends[expert - 1]);
  }

  __aicore__ inline void ReturnMxProjection(__gm__ const uint64_t *record, uint64_t words, uint32_t ep,
                                           uint32_t local_experts, bool acknowledge,
                                           MulticoreMx::MxGradientTeam team, bool handoff) {
    constexpr uint32_t helpers = MulticoreMx::kMxReplicaHelpers;
    const uint32_t rank = record[1], slots = record[2], epoch = record[3], worker = team.lane;
    const bool device_edges = IsDeviceGradientRecord(record[0]);
    const uint64_t elements = record[4];
    const uint64_t incoming_count = device_edges ? slots : record[10];
    const uint64_t owned_count = device_edges ? ep * slots : record[11];
    const uint64_t qp_offset = device_edges ? 16 + local_experts : 16 + 3 * incoming_count + 4 * owned_count;
    const bool parallel = UsesGradientTeams(record[0]);
    const bool skip_empty = parallel || (device_edges && record[11] == 1);
    if ((!device_edges && record[0] != 9) || (device_edges && (!record[10] || (!parallel && record[11] > 1))) ||
        (skip_empty && slots != 1) ||
        rank >= ep || slots == 0 || slots >= local_experts || epoch == 0 || elements == 0 ||
        incoming_count > slots || owned_count > ep * slots || record[14] != helpers ||
        record[15] != qp_offset || words != qp_offset + ep * helpers) {
      AscendC::Trap();
    }
    const auto output = reinterpret_cast<GM_ADDR>(record[5]);
    const auto guest = reinterpret_cast<GM_ADDR>(record[6]);
    const auto ready = reinterpret_cast<GM_ADDR>(record[7]);
    const auto ack = reinterpret_cast<GM_ADDR>(record[8]);
    // Partition the existing two-bank staging area. Never borrow token QP0.
    const uint32_t banks = team.count == 3 ? 4 : team.count;
    if (parallel && (record[13] == 0 || record[13] > (1U << 19) || record[13] % (8 * banks))) AscendC::Trap();
    const uint32_t chunk = record[13] / banks;
    const auto done = reinterpret_cast<GM_ADDR>(record[9]) + team.id * helpers * kReplicaFlagLineBytes;
    const auto scratch = reinterpret_cast<GM_ADDR>(record[12]) + team.id * helpers * 2 * chunk * sizeof(float);
    const uint32_t home = local_experts - slots;
    // Publish all local producers before waiting for any remote producer or ACK.
    if (team.id == 0 && worker == 0) {
      for (uint32_t i = 0; i < incoming_count; ++i) {
        const auto edge = ReadGradientEdge(record, i, ep, home, true);
        if (edge.peer == ep) continue;
        WaitForDependency(edge.event, 5);
        aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(ready +
            (rank * slots + edge.slot) * kReplicaFlagLineBytes), epoch, ACLSHMEM_SIGNAL_SET, edge.peer);
      }
    }
    uint32_t ordinal = 0;
    uint32_t begin = 0;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
    // Team records require the joint ACK, so only W13 has acknowledge set.
    if (MulticoreMx::MxGradientPair::Enabled(record[0], team.count, acknowledge)) {
      MulticoreMx::MxGradientPair pair;
      for (uint32_t i = 0; i < owned_count; ++i) {
        const auto edge = ReadGradientEdge(record, i, ep, home, false);
        if (edge.peer != ep && MulticoreMx::MxGradientAssigned(team, edge.home_expert, ordinal++)) {
          pair.Add(i);
        }
      }
      ordinal = 0;
      if (pair.count == 2) {
        // Bounded device tables have one guest slot per peer. The two
        // entries reference the same remote slot on distinct devices.
        const auto a = ReadGradientEdge(record, pair.first, ep, home, false);
        const auto b = ReadGradientEdge(record, pair.second, ep, home, false);
        const uint32_t qp = record[qp_offset + a.peer * helpers + worker];
        if (qp != worker + 1 || qp != record[qp_offset + b.peer * helpers + worker]) AscendC::Trap();
        if (!EmptyHomeExpert(a.home_expert)) WaitForDependency(a.event, 5);
        if (a.home_expert != b.home_expert && !EmptyHomeExpert(b.home_expert)) WaitForDependency(b.event, 5);
        WaitReplicaEpoch(reinterpret_cast<uint64_t>(ready) + a.peer * kReplicaFlagLineBytes, epoch);
        WaitReplicaEpoch(reinterpret_cast<uint64_t>(ready) + b.peer * kReplicaFlagLineBytes, epoch);
        AddTwoReplicaGradientsUdma(output + a.home_expert * elements * sizeof(float),
                                  output + b.home_expert * elements * sizeof(float), guest, elements,
                                  a.peer, b.peer, worker, helpers, scratch, chunk, qp);
        begin = owned_count;
      }
    }
#endif
    for (uint32_t i = begin; i < owned_count; ++i) {
      const auto edge = ReadGradientEdge(record, i, ep, home, false);
      if (edge.peer == ep || !MulticoreMx::MxGradientAssigned(team, edge.home_expert, ordinal++)) continue;
      // Only bounded TN has already zeroed the empty home outputs on this stream.
      // Its prezeroed K=0 task never touches the output, even when still queued.
      if (!skip_empty || !EmptyHomeExpert(edge.home_expert)) WaitForDependency(edge.event, 5);
      WaitReplicaEpoch(reinterpret_cast<uint64_t>(ready) + (edge.peer * slots + edge.slot) * kReplicaFlagLineBytes, epoch);
      const uint32_t qp = record[qp_offset + edge.peer * helpers + worker];
      if (handoff && qp != worker + 1) AscendC::Trap();
      auto dst = output + edge.home_expert * elements * sizeof(float);
      auto src = guest + edge.slot * elements * sizeof(float);
      if (record[0] == MulticoreMx::kMxMappedGradientRecord) {
        if (!(aclshmemi_get_state()->topo_list[edge.peer] & ACLSHMEM_TRANSPORT_MTE)) AscendC::Trap();
        AddReplicaGradient(dst, src, elements, edge.peer, worker, helpers);
      } else if (parallel || record[0] == MulticoreMx::kMxPipelinedGradientRecord) {
        // The planner needs a mapped peer for prefetch. An adaptive return
        // can use that mapping if the same peer lacks a UDMA endpoint.
        // Forced UDMA experiments must still reject an unavailable path.
        const auto transports = aclshmemi_get_state()->topo_list[edge.peer];
        if (!(transports & ACLSHMEM_TRANSPORT_UDMA) &&
            (record[0] != MulticoreMx::kMxAdaptiveGradientRecord || !(transports & ACLSHMEM_TRANSPORT_MTE))) {
          AscendC::Trap();
        }
        AddReplicaGradientUdma<true>(dst, src, elements, edge.peer, worker, helpers, scratch, chunk, qp);
      } else {
        AddReplicaGradientUdma(dst, src, elements, edge.peer, worker, helpers, scratch, chunk, qp);
      }
    }
    if (!acknowledge) return;
    PublishReplicaEpoch(done + worker * kReplicaFlagLineBytes, epoch);
    if (worker == 0) {
      for (uint32_t i = 0; i < helpers; ++i) {
        WaitReplicaEpoch(reinterpret_cast<uint64_t>(done) + i * kReplicaFlagLineBytes, epoch);
      }
      // Readers of different guests do not wait for each other to release the banks.
      ordinal = 0;
      for (uint32_t i = 0; i < owned_count; ++i) {
        const auto edge = ReadGradientEdge(record, i, ep, home, false);
        if (edge.peer == ep || !MulticoreMx::MxGradientAssigned(team, edge.home_expert, ordinal++)) continue;
        aclshmemx_signal_op(reinterpret_cast<__gm__ int32_t *>(ack +
            (rank * slots + edge.slot) * kReplicaFlagLineBytes), epoch, ACLSHMEM_SIGNAL_SET, edge.peer);
      }
      if (team.id != 0) return;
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
