# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Native grouped experts with EP collective transport for expert copies."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from math import prod
from typing import Literal

import torch
import torch.distributed as dist

from hyper_multicore._core_spec import get_device_core_spec

from ..base_planner import PlacementRequest
from .planner import HotReplicaPlanner, replica_slot_budget, validate_quotas


_CHECKPOINT_GUEST_WEIGHTS: ContextVar[bool | None] = ContextVar("native_hot_replica_checkpoint_guest_weights", default=None)


def _exchange(src, send, receive, group):
    shape = (sum(receive), *src.shape[1:])
    width = prod(src.shape[1:])
    send_elements = [count * width for count in send]
    receive_elements = [count * width for count in receive]
    wire = src.reshape(-1).contiguous()
    wire_send, wire_receive = send_elements, receive_elements
    if src.device.type == "npu":
        # CANN 9.1's AICPU AllToAllV can reject zero peer counts. A 32-byte
        # placeholder keeps empty peers cheap even when a row is an expert weight.
        padding = 32 // src.element_size()
        if 0 in send_elements:
            dummy = src.new_zeros(padding)
            wire = torch.cat([chunk if size else dummy for chunk, size in
                              zip(wire.split(send_elements), send_elements)])
            wire_send = [size or padding for size in send_elements]
        if 0 in receive_elements:
            wire_receive = [size or padding for size in receive_elements]
    output = src.new_empty(sum(wire_receive))
    dist.all_to_all_single(output, wire, wire_receive, wire_send, group)
    if wire_receive is not receive_elements:
        output = torch.cat([chunk[:size] for chunk, size in zip(output.split(wire_receive), receive_elements)])
    return output.view(shape)


class _TokenExchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, send, receive, group):
        ctx.send, ctx.receive, ctx.group = send, receive, group
        return _exchange(rows, send, receive, group)

    @staticmethod
    def backward(ctx, grad):
        return _exchange(grad, ctx.receive, ctx.send, ctx.group), None, None, None


@dataclass(frozen=True)
class _WeightExchange:
    group: object
    owners: tuple[int, ...]
    send: tuple[int, ...]
    receive: tuple[int, ...]

    @classmethod
    def from_plan(cls, plan, rank, group):
        home = plan.config.home_experts
        copies = [tuple(expert for expert in row[home:] if expert >= 0) for row in plan.slot_to_logical]
        send_experts = [tuple(expert % home for expert in peers if expert // home == rank) for peers in copies]
        local_slots = tuple(sorted(
            (slot for slot, expert in enumerate(plan.slot_to_logical[rank]) if slot >= home and expert >= 0),
            key=lambda slot: plan.slot_to_logical[rank][slot] // home,
        ))
        receive = tuple(sum(expert // home == peer for expert in copies[rank]) for peer in range(plan.config.ep_size))
        return cls(group, tuple(expert for peers in send_experts for expert in peers),
                   tuple(map(len, send_experts)), receive), local_slots

    def prefetch(self, weight):
        ids = torch.tensor(self.owners, dtype=torch.int64, device=weight.device)
        return _exchange(weight.index_select(0, ids), self.send, self.receive, self.group)

    def return_grad(self, home_grad, guest_grad):
        remote = _exchange(guest_grad, self.receive, self.send, self.group)
        # A home expert may have several guests. Merge FP32 contributions in EP peer order.
        for owner, partial in zip(self.owners, remote.unbind(0)):
            home_grad[owner].add_(partial)
        return home_grad


def _grouped_matmul(inputs, weights, groups):
    import torch_npu

    return torch_npu.npu_grouped_matmul(
        [inputs], [weights], bias=None, group_list=groups, split_item=2, group_type=0, group_list_type=1,
    )[0]


def _grouped(inputs, home, guest, counts, home_rows, *, transpose=False):
    n_home = home.size(0)
    parts = []
    for rows, weight, groups in (
        (inputs[:home_rows], home, counts[:n_home]),
        (inputs[home_rows:], guest, counts[n_home:]),
    ):
        if rows.size(0):
            parts.append(_grouped_matmul(rows, weight.transpose(1, 2) if transpose else weight, groups))
    return torch.cat(parts) if len(parts) == 2 else parts[0]


def _weight_partials(rows, dy, boundaries, weight):
    # Keep the BF16 operands and accumulate every expert's partial directly in FP32.
    partials = torch.zeros((boundaries.numel(), *weight.shape[1:]), dtype=torch.float32, device=rows.device)
    if dy is not None and rows.numel():
        import torch_npu

        torch_npu.npu_grouped_matmul_add_(
            partials, rows.contiguous(), dy.contiguous(), boundaries, transpose_x=True, group_type=2,
        )
    return partials


def _weight_grad(rows, dy, counts, weight, exchange):
    boundaries = torch.tensor(counts, dtype=torch.int64, device=rows.device).cumsum(0)
    partials = _weight_partials(rows, dy, boundaries, weight)
    home, guest = partials.split((weight.size(0), sum(exchange.receive)))
    return exchange.return_grad(home, guest).to(weight.dtype)


class _NativeExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, w13, w2, counts, exchange):
        import torch_npu

        guest13 = exchange.prefetch(w13)
        guest2 = exchange.prefetch(w2)
        groups = torch.tensor(counts, dtype=torch.int64, device=rows.device)
        home_rows = sum(counts[:w13.size(0)])
        if rows.size(0):
            up = _grouped(rows, w13, guest13, groups, home_rows)
            act = torch_npu.npu_swiglu(up, dim=-1)
            output = _grouped(act, w2, guest2, groups, home_rows)
        else:
            up = rows.new_empty((0, w13.size(-1)))
            act = rows.new_empty((0, w2.size(1)))
            output = rows.clone()
        # Non-reentrant checkpoint hooks discard the original forward's saved
        # operands and supply the replay's guest weights to this exact call.
        guests = (guest13, guest2) if _CHECKPOINT_GUEST_WEIGHTS.get() is not None else ()
        ctx.save_for_backward(rows, w13, w2, groups, up, act, *guests)
        ctx.counts, ctx.home_rows, ctx.exchange = counts, home_rows, exchange
        return output

    @staticmethod
    def backward(ctx, dy):
        import torch_npu

        rows, w13, w2, groups, up, act, *guests = ctx.saved_tensors
        counts, home_rows, exchange = ctx.counts, ctx.home_rows, ctx.exchange
        need_dx, need_dw13, need_dw2 = ctx.needs_input_grad[:3]
        dy = dy.contiguous()
        dx = dw13 = dw2 = None
        if need_dx or need_dw13:
            guest2 = guests[1] if guests else exchange.prefetch(w2)
            if rows.size(0):
                dact = _grouped(dy, w2, guest2, groups, home_rows, transpose=True)
                dup = torch_npu.npu_swiglu_backward(dact, up, dim=-1)
            else:
                dup = up.clone()
            if need_dx:
                guest13 = guests[0] if guests else exchange.prefetch(w13)
                dx = _grouped(dup, w13, guest13, groups, home_rows, transpose=True) if rows.size(0) else dy.clone()
            if need_dw13:
                dw13 = _weight_grad(rows, dup, counts, w13, exchange)
        if need_dw2:
            dw2 = _weight_grad(act, dy, counts, w2, exchange)
        return dx, dw13, dw2, None, None


def _token_order(plan, rank, slot_order, device):
    ranks, width = plan.config.ep_size, plan.config.slots_per_rank
    send = tuple(sum(plan.dispatch_counts[rank][start:start + width]) for start in range(0, ranks * width, width))
    incoming = tuple(row[rank * width:(rank + 1) * width] for row in plan.dispatch_counts)
    receive = tuple(map(sum, incoming))
    # HCCL receives peer-major. Native GMM consumes expert-major rows, with
    # owner slots first and guest slots in weight exchange order.
    offsets = []
    start = 0
    for row in incoming:
        peer = []
        for count in row:
            peer.append(start)
            start += count
        offsets.append(peer)
    ranges = [(offsets[peer][slot], incoming[peer][slot])
              for slot in slot_order for peer in range(ranks) if incoming[peer][slot]]
    lengths = tuple(length for _, length in ranges)
    starts = tuple(start for start, _ in ranges)
    if ranges:
        counts = torch.tensor(lengths, dtype=torch.long, device=device)
        base = torch.tensor(starts, dtype=torch.long, device=device) - (counts.cumsum(0) - counts)
        order = base.repeat_interleave(counts, output_size=sum(receive)) + torch.arange(sum(receive), device=device)
    else:
        order = torch.empty(0, dtype=torch.long, device=device)
    return send, receive, order


class NativeHotReplica:
    """Apply native BF16 expert replicas in an explicit EP process group.

    Pass the globally exchanged logical counts used by the existing native EP
    dispatcher. A result of None means all ranks should take their standard
    native route. Only original owner weights are inputs to autograd.
    """

    def __init__(self, ep_group, *, planner: HotReplicaPlanner | None = None,
                 weight_transport: Literal["hccl", "shmem"] = "hccl"):
        if weight_transport not in ("hccl", "shmem"):
            raise ValueError("weight_transport must be 'hccl' or 'shmem'")
        if ep_group is None or not dist.is_initialized():
            raise ValueError("NativeHotReplica requires an initialized EP process group")
        self.group = ep_group
        self.rank = dist.get_rank(ep_group)
        self.size = dist.get_world_size(ep_group)
        if self.size <= 1:
            raise ValueError("NativeHotReplica requires at least two EP ranks")
        self.planner = planner if planner is not None else HotReplicaPlanner()
        self._bank = None
        if weight_transport == "shmem":
            from .native_bank import NativeExpertBank

            self._bank = NativeExpertBank(ep_group)

    @contextmanager
    def checkpoint_scope(self, *, replay: bool = True):
        """Save guest weights in both non-reentrant checkpoint contexts.

        Use replay=False only in the original checkpoint forward, where
        PyTorch saves metadata instead of retaining the temporary SHMEM views.
        """
        token = _CHECKPOINT_GUEST_WEIGHTS.set(replay)
        try:
            yield
        finally:
            _CHECKPOINT_GUEST_WEIGHTS.reset(token)

    def close(self):
        """Release a lazily allocated SHMEM bank before destroying the EP group."""
        if self._bank is not None:
            self._bank.close()

    def plan(self, hidden, counts_by_source, *, local_experts, intermediate_size):
        """Select a placement from the count exchange already performed by native EP."""
        if hidden.device.type != "npu" or hidden.dtype != torch.bfloat16:
            raise ValueError("NativeHotReplica requires BF16 NPU activations")
        if len(counts_by_source) != self.size or any(len(row) != self.size * local_experts for row in counts_by_source):
            raise ValueError("NativeHotReplica counts must describe the fixed expert partition")
        index = hidden.device.index if hidden.device.index is not None else torch.npu.current_device()
        cores = get_device_core_spec(index).num_cube_cores
        request = PlacementRequest(
            counts_by_source=counts_by_source, maximum_received=max(
                sum(sum(row[start:start + local_experts]) for row in counts_by_source)
                for start in range(0, self.size * local_experts, local_experts)
            ),
            total_rows=sum(map(sum, counts_by_source)), rank=self.rank, hidden_size=hidden.size(-1),
            intermediate_size=intermediate_size, cube_cores=cores, training=torch.is_grad_enabled(),
            apply_probs_before_fc2=False, transport_engine="collective",
        )
        placement = self.planner.plan(request)
        if placement is None:
            return None
        slots = replica_slot_budget(local_experts, self.planner.replica_slots_per_rank)
        return validate_quotas(placement, request, slots=slots)

    def forward(self, hidden, ids, probs, gate_up, down, plan):
        """Run a selected placement for packed [E, 2I, H] and [E, H, I] owner weights."""
        import torch_npu

        if gate_up.dtype != hidden.dtype or down.dtype != hidden.dtype:
            raise ValueError("NativeHotReplica requires BF16 materialized expert weights")
        if self._bank is None:
            exchange, guest_slots = _WeightExchange.from_plan(plan, self.rank, self.group)
            execute = _NativeExperts.apply
        else:
            exchange, guest_slots = self._bank.bind(hidden, down.size(-1), plan)
            execute = self._bank.execute
        slots = (*range(plan.config.home_experts), *guest_slots)
        send, receive, order = _token_order(plan, self.rank, slots, hidden.device)
        runs = sorted((expert, slot, count) for slot, (expert, count) in enumerate(
            zip(plan.physical_to_logical, plan.dispatch_counts[self.rank])) if count)
        targets = torch.tensor([slot for _, slot, _ in runs], dtype=torch.int32, device=ids.device)
        repeats = torch.tensor([count for _, _, count in runs], dtype=torch.long, device=ids.device)
        inverse = None
        packed = hidden
        if ids.numel():
            logical_order = ids.flatten().float().argsort(stable=True)
            physical = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)
            physical.scatter_(0, logical_order, targets.repeat_interleave(repeats, output_size=ids.numel()))
            packed, inverse = torch_npu.npu_moe_token_permute(hidden, physical.view_as(ids))
        incoming = _TokenExchange.apply(packed, send, receive, self.group)
        rows = incoming.index_select(0, order)
        counts = tuple(plan.destination_counts[self.rank][slot] for slot in slots)
        result = execute(rows, gate_up.transpose(1, 2), down.transpose(1, 2), counts, exchange)
        rank_major = torch.empty_like(result).index_copy_(0, order, result)
        combined = _TokenExchange.apply(rank_major, receive, send, self.group)
        if inverse is None:
            return combined + probs.sum().to(combined.dtype) * 0
        return torch_npu.npu_moe_token_unpermute(combined, inverse.contiguous(), probs=probs.contiguous())
