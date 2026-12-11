# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan token quotas on the device over fixed MXFP8 weight and gradient edges."""

import torch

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
