# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Coalesce the next dispatch and the previous return for each remote rank."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from .distributed import MuonShardPlan


@dataclass
class _Ready:
    plan: MuonShardPlan
    inputs: list[torch.Tensor]
    compute: Callable
    apply: Callable


@dataclass
class _Computed:
    plan: MuonShardPlan
    updates: list[torch.Tensor]
    apply: Callable


class _PairedOwnerExchange:
    """Keep the last computed batch until the next dispatch can carry its return."""

    def __init__(self, group, buffer):
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self._peers = tuple(rank for rank in range(self.size) if rank != self.rank)
        self._buffer = buffer
        self._ready = None
        self._computed = None
        self._work = None

    def submit(self, plan, shards, compute, apply, during_first_gather):
        self._advance(plan, shards, compute, apply, during_first_gather)

    def submit_prepacked(self, plan, prepare, compute, apply, during_first_gather):
        self._advance(plan, None, compute, apply, during_first_gather, prepare=prepare)

    def finish(self):
        if self._ready is not None or self._computed is not None:
            self._advance()
        if self._computed is not None:
            self._advance()

    def join(self):
        if self._work is not None:
            self._work.wait()
            self._work = None

    def _advance(self, plan=None, shards=None, compute=None, apply=None, during_first_gather=None, *, prepare=None):
        previous = self._computed
        inputs, returned, shards = self._exchange(plan, shards, previous, prepare)
        active = self._ready
        if active is not None:
            updates = active.compute(active.inputs) if active.plan.owned else []
            self._computed = _Computed(active.plan, updates, active.apply)
        else:
            self._computed = None
            if plan is not None and during_first_gather is not None:
                during_first_gather()
        self.join()
        if previous is not None:
            previous.apply(self._local_updates(previous, returned))
        self._ready = None if plan is None else _Ready(plan, self._owner_inputs(plan, shards, inputs), compute, apply)

    def _exchange(self, plan, shards, previous, prepare):
        if plan is None and previous is None:
            return None, None, shards
        return_plan = previous.plan if previous is not None else None
        empty_sizes = (0,) * self.size
        dispatch_send = plan.widths if plan is not None else empty_sizes
        dispatch_recv = plan.owner_width if plan is not None else 0
        return_send = return_plan.owner_width if return_plan is not None else 0
        return_recv = return_plan.widths if return_plan is not None else empty_sizes

        # HCCL participates with a BF16 placeholder for the rank-local record.
        send_splits = [count + return_send for count in dispatch_send]
        recv_splits = [dispatch_recv + count for count in return_recv]
        send_splits[self.rank] = recv_splits[self.rank] = 256
        send = self._buffer("pair_send", sum(send_splits))
        recv = self._buffer("pair_recv", sum(recv_splits))
        send_parts = send.split(send_splits)
        send_parts[self.rank].zero_()
        if plan is not None:
            dispatch = [part[:count] for part, count in zip(send_parts, dispatch_send, strict=True)]
            if prepare is None:
                self._pack_dispatch(plan, shards, dispatch)
            else:
                shards = self._dispatch_views(plan, dispatch)
                prepare(shards)
        if previous is not None:
            self._pack_return(previous, send_parts, dispatch_send)
        self._work = dist.all_to_all_single(recv, send, recv_splits, send_splits, group=self.group, async_op=True)
        from_peers = recv.split(recv_splits)
        return ([part[:dispatch_recv] for part in from_peers],
                [part[dispatch_recv:] for part in from_peers], shards)

    def _dispatch_views(self, plan, send):
        shards = [None] * len(plan.shapes)
        for owner, (indices, record) in enumerate(zip(plan.by_owner, send, strict=True)):
            if not indices:
                if owner != self.rank:
                    record.zero_()
                continue
            storage = record if owner != self.rank else record.new_empty((plan.owner_width,))
            base = plan.offsets[indices[0]]
            for i in indices:
                shards[i] = storage.narrow(0, plan.offsets[i] - base, plan.lengths[i]).view(plan.local_shapes[i])
        return shards

    def _pack_dispatch(self, plan, shards, send):
        if len(shards) != len(plan.shapes):
            raise ValueError("Pass one local shard per matrix")
        for i, shard in enumerate(shards):
            plan._check_shard(i, shard, send[self.rank])
        for peer in self._peers:
            record = send[peer]
            pieces = [shards[i].reshape(-1) for i in plan.by_owner[peer]]
            if len(pieces) > 1:
                torch.cat(pieces, out=record)
            elif pieces:
                record.copy_(pieces[0])
            else:
                record.zero_()

    def _pack_return(self, previous, send, dispatch_sizes):
        plan = previous.plan
        if len(previous.updates) != len(plan.owned):
            raise ValueError("Owner compute must return one update per owned matrix")
        if not plan.owned:
            for peer in self._peers:
                send[peer][dispatch_sizes[peer]:].zero_()
            return
        offset = 0
        for i, update in zip(plan.owned, previous.updates):
            plan._check_update(i, update, send[self.rank])
            shape = plan.local_shapes[i]
            dim = plan.dims[i]
            n = plan.lengths[i]
            for peer in self._peers:
                source = update.narrow(dim, peer * shape[dim], shape[dim])
                send[peer].narrow(0, dispatch_sizes[peer] + offset, n).view(shape).copy_(source)
            offset += n

    def _owner_inputs(self, plan, shards, received):
        matrices = []
        offset = 0
        for i in plan.owned:
            n = plan.lengths[i]
            parts = [shards[i] if source == self.rank else record.narrow(0, offset, n).view(plan.local_shapes[i])
                     for source, record in enumerate(received)]
            matrices.append(torch.cat(parts, dim=plan.dims[i]))
            offset += n
        return matrices

    def _local_updates(self, previous, received):
        plan = previous.plan
        updates = [None] * len(plan.shapes)
        for i, update in zip(plan.owned, previous.updates):
            dim = plan.dims[i]
            length = plan.local_shapes[i][dim]
            updates[i] = update.narrow(dim, self.rank * length, length).to(torch.bfloat16)
        for peer in self._peers:
            offset = 0
            for i in plan.by_owner[peer]:
                n = plan.lengths[i]
                updates[i] = received[peer].narrow(0, offset, n).view(plan.local_shapes[i])
                offset += n
        return updates
