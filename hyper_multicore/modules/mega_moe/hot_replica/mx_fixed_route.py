# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan token quotas on the device over fixed MXFP8 weight and gradient edges."""

import torch

from hyper_multicore._device import device_ub_bytes
from hyper_multicore.torch import ops as multicore_ops
from ..route import _upload_route_tensor


class MXFixedReplicaRoute:
    """Use one fixed guest slot per rank and spill only the rows above the cap."""

    def __init__(self, copies, spec, device):
        self.copies_by_rank = tuple((expert,) for expert in copies)
        self.copies = _upload_route_tensor(torch.tensor(self.copies_by_rank, dtype=torch.int32), device)
        self.home = spec.local_experts
        self.width = self.home + 1
        self.peers = spec.ep_size
        self.cap = spec.max_receive_rows
        edges = [(guest, expert) for guest, expert in enumerate(copies) if expert >= 0]
        home_slots = [expert // self.home * self.width + expert % self.home for expert in range(spec.num_experts)]
        guest_slots = home_slots.copy()
        donor_experts, donor_ranks, target_slots = [], [], []
        for guest, expert in edges:
            guest_slot = guest * self.width + self.home
            donor_experts.append(expert)
            donor_ranks.append(expert // self.home)
            target_slots.append(guest_slot)
            guest_slots[expert] = guest_slot
        size = len(edges)
        packed = _upload_route_tensor(torch.tensor(
            donor_experts + donor_ranks + target_slots + home_slots + guest_slots, dtype=torch.int64,
        ), device)
        (self.donor_experts, self.donor_ranks, self.target_slots, self.home_slots, self.guest_slots) = (
            packed.split((size, size, size, spec.num_experts, spec.num_experts))
        )

    def prepare(self, gathered, flat_ids, inverse, rank):
        """Return a complete virtual count wire and the current token assignment."""
        counts = gathered[:, 3:]
        totals = counts.sum(dim=0, dtype=torch.int32)
        loads = totals.view(self.peers, self.home).sum(dim=1, dtype=torch.int32)
        edge_counts = counts.index_select(1, self.donor_experts)
        keep = (totals.index_select(0, self.donor_experts)
                - (loads.index_select(0, self.donor_ranks) - self.cap).clamp_min(0)).clamp_min(0)
        # Spill suffixes in source-rank order. When the edge cannot absorb a
        # donor's demand, the bounded metadata validator rejects the actual loads.
        move = torch.minimum((edge_counts.cumsum(dim=0, dtype=torch.int32) - keep).clamp_min(0), edge_counts)
        retained = counts.clone(memory_format=torch.contiguous_format)
        retained.index_copy_(1, self.donor_experts, edge_counts - move)
        layout = counts.new_zeros((self.peers, self.peers, self.width))
        layout[:, :, :self.home].copy_(retained.view(self.peers, self.peers, self.home))
        virtual_counts = layout.view(self.peers, -1)
        virtual_counts.index_copy_(1, self.target_slots, move)

        local_counts = counts[rank]
        begins = local_counts.cumsum(dim=0, dtype=torch.int32) - local_counts
        logical = flat_ids.to(torch.int64)
        occurrence = inverse - begins.index_select(0, logical)
        keep_local = retained[rank].index_select(0, logical)
        home = self.home_slots.index_select(0, logical)
        guest = self.guest_slots.index_select(0, logical)
        virtual_ids = torch.where(occurrence < keep_local, home, guest).to(torch.int32)
        return torch.cat((gathered[:, :3], virtual_counts), dim=1), virtual_ids


class MXDeviceReplicaRoute:
    """Choose and render lossless, one-slot capacity relief within each MTE node."""

    def __init__(self, spec, rank_nodes, device, *, mte_edges=()):
        self.home = spec.local_experts
        self.width = self.home + 1
        self.peers = spec.ep_size
        self.num_experts = spec.num_experts
        self.cap = spec.max_receive_rows
        self.native_inputs = None
        if torch.device(device).type == "npu" and hasattr(torch.ops.hyper_multicore, "bounded_replica_plan"):
            ub = device_ub_bytes(torch.device(device).index)
            if ub is not None:
                nodes = _upload_route_tensor(torch.tensor(rank_nodes, dtype=torch.int32), device)
                allowed = mte_edges or ((1,) * spec.ep_size,) * spec.ep_size
                edges = _upload_route_tensor(torch.tensor(allowed, dtype=torch.int32), device)
                self.native_inputs = nodes, edges, ub, spec.max_local_num_tokens, spec.top_k
        self.mte_edges = _upload_route_tensor(torch.tensor(mte_edges, dtype=torch.bool), device) if mte_edges else None
        nodes = dict.fromkeys(rank_nodes)
        self.node_ranks = tuple(
            _upload_route_tensor(torch.tensor([rank for rank, label in enumerate(rank_nodes) if label == node],
                                              dtype=torch.int64), device)
            for node in nodes
        )
        home_slots = [expert // self.home * self.width + expert % self.home for expert in range(spec.num_experts)]
        guest_slots = [rank * self.width + self.home for rank in range(self.peers)]
        unused = list(range(spec.num_experts, spec.num_experts + self.peers))
        packed = _upload_route_tensor(torch.tensor(home_slots + guest_slots + unused, dtype=torch.int64), device)
        self.home_slots, self.guest_slots, self.unused = packed.split((spec.num_experts, self.peers, self.peers))

    def prepare(self, gathered, flat_ids, inverse, rank):
        """Pair overflows with spare capacity and render exact source-rank suffixes."""
        if self.native_inputs is not None and gathered.is_contiguous():
            nodes, edges, ub, source_cap, top_k = self.native_inputs
            wire, copies, mapping = multicore_ops.bounded_replica_plan(
                gathered, nodes, edges, rank, ub, self.cap, source_cap, top_k,
            )
            if wire is not None:
                starts, retained, targets = mapping.unbind()
                logical = flat_ids.to(torch.int64)
                occurrence = inverse - starts.index_select(0, logical)
                virtual = torch.where(occurrence < retained.index_select(0, logical),
                                      self.home_slots.index_select(0, logical),
                                      targets.index_select(0, logical)).to(torch.int32)
                return wire, virtual, copies
        counts = gathered[:, 3:]
        experts = counts.sum(dim=0, dtype=torch.int32).view(self.peers, self.home)
        loads = experts.sum(dim=1, dtype=torch.int32)
        hottest_rows, hottest_slots = experts.max(dim=1)
        copies = counts.new_full((self.peers,), -1)
        budgets = counts.new_zeros(self.peers)
        for group in self.node_ranks:
            node_loads = loads.index_select(0, group)
            # The rank order breaks ties identically on every participant.
            donors = group.index_select(0, node_loads.argsort(descending=True, stable=True))
            guests = group.index_select(0, node_loads.argsort(stable=True))
            overflow = (loads.index_select(0, donors) - self.cap).clamp_min(0)
            spare = (self.cap - loads.index_select(0, guests)).clamp_min(0)
            quota = torch.minimum(torch.minimum(overflow, spare), hottest_rows.index_select(0, donors))
            if self.mte_edges is not None:
                quota = quota.masked_fill(~self.mte_edges[donors, guests], 0)
            selected = (donors * self.home + hottest_slots.index_select(0, donors)).to(torch.int32)
            copies.index_copy_(0, guests, torch.where(quota > 0, selected, -1))
            budgets.index_copy_(0, guests, quota)

        logical_copies = copies.clamp_min(0).to(torch.int64)
        source = counts.index_select(1, logical_copies)
        keep = experts.flatten().index_select(0, logical_copies) - budgets
        move = torch.minimum((source.cumsum(dim=0, dtype=torch.int32) - keep).clamp_min(0), source)
        retained = counts.scatter_add(1, logical_copies.expand(self.peers, -1), -move)
        layout = counts.new_empty((self.peers, self.peers, self.width))
        layout[:, :, :self.home].copy_(retained.view(self.peers, self.peers, self.home))
        layout[:, :, self.home].copy_(move)

        departures = torch.where(copies >= 0, logical_copies, self.unused)
        targets = torch.cat((self.home_slots, self.guest_slots))
        targets.index_copy_(0, departures, self.guest_slots)
        local_counts = counts[rank]
        logical = flat_ids.to(torch.int64)
        begins = local_counts.cumsum(dim=0, dtype=torch.int32) - local_counts
        occurrence = inverse - begins.index_select(0, logical)
        keep_local = retained[rank].index_select(0, logical)
        virtual_ids = torch.where(occurrence < keep_local, self.home_slots.index_select(0, logical),
                                  targets.index_select(0, logical)).to(torch.int32)
        virtual_wire = torch.cat((gathered[:, :3], layout.view(self.peers, -1)), dim=1)
        return virtual_wire, virtual_ids, copies.view(self.peers, 1)
