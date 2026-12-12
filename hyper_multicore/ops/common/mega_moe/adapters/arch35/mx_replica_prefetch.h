// Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
// Licensed under the Apache License, Version 2.0.
#pragma once

#include "common/mega_moe/adapters/arch35/bf16_replica_prefetch.h"
#include "common/mega_moe/contracts/mx_launch_descriptor.h"
#include "common/mega_moe/contracts/mx_replica_edges.h"

namespace MulticoreMx {

__aicore__ inline void PrefetchMxReplicaWeights(GM_ADDR *inputs, const __gm__ MxLaunchDescriptor *launch,
                                               uint32_t worker) {
  if (worker % 2 != 0 || worker / 2 >= kMxReplicaHelpers) return;
  const bool backward = HasMxReplicaTail(launch->buffer_count, kMxBackwardReturnPort);
  if (!backward && !HasMxReplicaTail(launch->buffer_count, kMxForwardWeightPort)) return;
  const uint32_t port = backward ? kMxBackwardWeightPort : kMxForwardWeightPort;
  if (launch->buffer_bytes[port] != sizeof(MxDeviceWeightReady)) return;
  auto launch_weights = reinterpret_cast<const __gm__ MxDeviceWeightReady *>(inputs[port]);
  const uint64_t home = launch_weights->base.home, slots = launch_weights->base.slots;
  const uint64_t epoch = launch_weights->base.epoch;
  const uint32_t rank = launch->rank, ep = launch->ep;
  if (rank >= ep || home == 0 || slots == 0 || home + slots != launch->experts / ep ||
      epoch == 0 || epoch > INT32_MAX || launch_weights->copies == 0 ||
      launch_weights->credit == 0 || launch_weights->credit % 64 != 0) AscendC::Trap();
  const auto copies = reinterpret_cast<const __gm__ int32_t *>(launch_weights->copies);
  const uint32_t part = worker / 2;
  constexpr uint64_t line = MulticoreRuntime::kReplicaFlagLineBytes;
  if (part == 0) {
    // A receiver grants credit from its own invocation after the previous readers finish.
    for (uint32_t slot = 0; slot < slots; ++slot) {
      const int32_t logical = copies[rank * slots + slot];
      if (logical == -1) continue;
      if (logical < 0 || logical >= ep * home || logical / home == rank) AscendC::Trap();
      auto credit = reinterpret_cast<__gm__ int32_t *>(launch_weights->credit + (rank * slots + slot) * line);
      aclshmemx_signal_op(credit, epoch, ACLSHMEM_SIGNAL_SET, logical / home);
    }
  }
  // These ports are the phase-current weights and scales appended by the MX launcher.
  const uint32_t sources[4] = {backward ? 11U : 5U, backward ? 29U : 23U,
                               backward ? 7U : 9U, backward ? 25U : 24U};
  for (uint32_t index = 0; index < 2; ++index) {
    const uint32_t projection = backward ? 1 - index : index;
    for (uint32_t peer = 0; peer < ep; ++peer) {
      for (uint32_t slot = 0; slot < slots; ++slot) {
        const int32_t logical = copies[peer * slots + slot];
        if (logical < 0 || logical / home != rank) continue;
        if (peer == rank) AscendC::Trap();
        MulticoreRuntime::WaitReplicaEpoch(launch_weights->credit + (peer * slots + slot) * line, epoch);
        for (uint32_t field = 2 * projection; field < 2 * projection + 2; ++field) {
          const uint32_t source = sources[field], guest = port - 4 + field;
          const uint64_t bytes = launch->buffer_bytes[source] / home;
          if (!bytes || bytes % 32 != 0 || bytes * home != launch->buffer_bytes[source] ||
              bytes * slots != launch->buffer_bytes[guest]) AscendC::Trap();
          const uint64_t start = (bytes / 32 * part / kMxReplicaHelpers) * 32;
          const uint64_t end = (bytes / 32 * (part + 1) / kMxReplicaHelpers) * 32;
          if (start == end) continue;
          MulticoreMoE::PutA5ReplicaWeightMte(inputs[guest] + slot * bytes + start,
              inputs[source] + (logical % home) * bytes + start, end - start, peer);
        }
        auto ready = reinterpret_cast<__gm__ int32_t *>(launch_weights->base.ready[projection] +
            (slot * kMxReplicaHelpers + part) * line);
        aclshmemx_signal_op(ready, epoch, ACLSHMEM_SIGNAL_SET, peer);
      }
    }
  }
}

}  // namespace MulticoreMx
