# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan MXFP8 source suffixes without splitting a 64-row reduction group."""


import torch

from hyper_multicore._device import device_ub_bytes
from hyper_multicore.torch import ops as multicore_ops
from ..route import _upload_route_tensor

# The count header carries only the physical layout choice. All ranks run
# the same K64 planner, including the capacity repair pass.
HOME_PREFIX = 1 << 12


def use_home_prefix(spec):
    """Source-local exchange requires full Dispatch messages and a paired FIFO."""
    return (spec.transport_engine == "udma" and spec.dispatch_split >= spec.local_num_tokens
            and not spec.ready_depth and spec.local_experts > 1
            and spec.schedule_policy in ("auto", "two_expert_pipeline"))


class MXDeviceReplicaRoute:
    """Try ordinary single-guest placement before planning K64 capacity repair."""

    def __init__(self, spec, rank_nodes, device, *, mte_edges=(), receive_percent=0, slots=1):
        self.home = spec.local_experts
        self.slots = slots
        self.width = self.home + slots
        self.peers = spec.ep_size
        self.num_experts = spec.num_experts
        self.cap = spec.max_receive_rows
        self.receive_percent = receive_percent
        ub = device_ub_bytes(torch.device(device).index)
        if ub is None:
            raise RuntimeError("Bounded replica planning requires the NPU UB size")
        nodes = _upload_route_tensor(torch.tensor(rank_nodes, dtype=torch.int32), device)
        allowed = mte_edges or ((1,) * spec.ep_size,) * spec.ep_size
        edges = _upload_route_tensor(torch.tensor(allowed, dtype=torch.int32), device)
        self.native_inputs = nodes, edges, ub, spec.max_local_num_tokens, spec.top_k

    def prepare(self, gathered, rank, hidden_size, prefix):
        """Preserve logical source order through both phases of the exchange."""
        nodes, edges, ub, source_cap, top_k = self.native_inputs
        return multicore_ops.capacity_replica_route(
            gathered, nodes, edges, rank, ub, self.cap, source_cap, top_k, hidden_size,
            self.receive_percent, self.slots, prefix,
        )
