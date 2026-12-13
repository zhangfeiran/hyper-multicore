# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lease phase-current MX guest weight buffers during projection prefetch."""
from contextlib import contextmanager
import os
import struct
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
from hyper_multicore import _collective, shmem
from hyper_multicore.modules.mega_moe.route import _upload_route_tensor
from hyper_multicore.torch.ops import _load_native

from .planner.plan import _replica_transfers


_PREWARMED_WEIGHT_DEVICES = WeakKeyDictionary()
MX_WEIGHT_HELPERS = 4


def _device_weight_descriptor(epoch, ready, projection_bytes, home, slots, copies, *, backward):
    policy = os.environ.get("HYPER_MULTICORE_A5_MX_WEIGHT_PREFETCH", "mte")
    modes = {"mte": 0, "udma": 1, "batch": 2, "batch_both": 3 if backward else 2}
    if policy not in modes:
        raise ValueError("MX weight prefetch must be mte, udma, batch or batch_both")
    record = struct.pack("<7Q", epoch, ready, ready + projection_bytes,
                         home, slots, copies, ready + 2 * projection_bytes)
    if (backward and policy != "batch_both") or policy == "mte":
        return record
    if slots != 1:
        raise ValueError("MX UDMA prefetch requires one guest slot per peer")
    return record + struct.pack("<Q", modes[policy])


class MXWeightPrefetch:
    """Keep only guest storage and order its reuse after the fused consumers."""

    def __init__(self, group, device, home_experts, guest_slots):
        self.group = group
        self.rank = dist.get_rank(group)
        self.members = dist.get_process_group_ranks(group)
        self.home_experts = home_experts
        self.guest_slots = guest_slots
        self.stream = torch.npu.Stream(device=device)
        self.done = torch.npu.Event()
        self.consumed = torch.npu.Event()
        self.banks = {}
        with torch.inference_mode(False):
            self.ready = torch.zeros((2, guest_slots, 16), dtype=torch.int32, device=device)
        self.epoch = 0
        self.used = False
        self.leased = False

    def prewarm_channels(self):
        """Open both weight directions once per EP group/device under the heap lock."""
        device = self.ready.device
        if device in _PREWARMED_WEIGHT_DEVICES.get(self.group, ()):
            return
        peers = [(index, peer) for index, peer in enumerate(self.members) if index != self.rank]
        requests = []

        def prepare_requests():
            self.stream.wait_stream(torch.npu.current_stream(device))
            with torch.npu.stream(self.stream):
                send = torch.zeros(32, dtype=torch.uint8, device=device)
                receives = torch.empty((len(peers), 32), dtype=torch.uint8, device=device)
                for index, (group_rank, peer) in enumerate(peers):
                    tx = dist.P2POp(dist.isend, send, peer, self.group)
                    rx = dist.P2POp(dist.irecv, receives[index], peer, self.group)
                    requests.extend((tx, rx) if self.rank < group_rank else (rx, tx))

        def exchange():
            with torch.npu.stream(self.stream):
                for work in dist.batch_isend_irecv(requests):
                    work.wait()
                self.stream.synchronize()

        _collective.collective_call(prepare_requests, stage="MXFP8 HotReplica prewarm buffers", group=self.group)
        _collective.collective_call(exchange, stage="MXFP8 HotReplica channel prewarm", group=self.group)
        _PREWARMED_WEIGHT_DEVICES.setdefault(self.group, set()).add(device)

    def wait_for_release(self):
        """Drain the last transfers and guest readers before closing the bank."""
        if self.leased:
            raise RuntimeError("Cannot close MX guest buffers during a weight lease")
        if self.used:
            self.consumed.synchronize()

    def _guest_banks(self, tensors, backward):
        """Reuse data/scale storage within each physical axis."""
        shape = tuple((tensor.dtype, tensor.shape[1:]) for tensor in tensors)
        if backward not in self.banks:
            with torch.inference_mode(False):
                self.banks[backward] = shape, tuple(
                    torch.empty((self.guest_slots, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
                    for tensor in tensors
                )
        expected, banks = self.banks[backward]
        if shape != expected:
            raise ValueError("MX guest buffers disagree with the bound expert weight axes")
        return banks

    def _projection(self, originals, banks, transfers, projection, pending):
        """Submit current weight bytes and scales in a deterministic peer order."""
        requests = []
        for edge in transfers:
            for index in (2 * projection, 2 * projection + 1):
                if edge.owner_rank == self.rank:
                    value = originals[index][edge.owner_slot].view(torch.uint8)
                    requests.append(dist.P2POp(dist.isend, value, self.members[edge.target_rank], self.group))
                elif edge.target_rank == self.rank:
                    value = banks[index][edge.guest_slot(self.home_experts)].view(torch.uint8)
                    requests.append(dist.P2POp(dist.irecv, value, self.members[edge.owner_rank], self.group))
        if requests:
            submitted = dist.batch_isend_irecv(requests)
            pending.extend(submitted)
            for work in submitted:
                work.wait()

    @contextmanager
    def lease(self, weights, placement, *, backward):
        """Publish one projection at a time and keep its weight bytes alive until use."""
        if self.leased:
            raise RuntimeError("MX guest buffers already have an active lease")
        fields = ("row_data", "row_scale") if backward else ("col_data", "col_scale")
        originals = tuple(getattr(weight, field) for weight in weights for field in fields)
        if any(tensor is None or not tensor.is_contiguous() or tensor.shape[0] != self.home_experts
               for tensor in originals):
            raise ValueError("MX guest transfer requires every current contiguous data/scale axis")
        slots = placement.borrowed_capacity
        if not 0 < slots <= self.guest_slots:
            raise ValueError("MX guest placement exceeds the bound buffer extent")
        if self.epoch == (1 << 31) - 1:
            raise RuntimeError("MX projection readiness exhausted its epoch range")
        _load_native()
        publish_ready = torch.ops.hyper_multicore.hot_replica_publish_mx_projection_ready_
        banks = tuple(buffer[:slots] for buffer in self._guest_banks(originals, backward))
        transfers = _replica_transfers(placement.copies_by_rank, self.home_experts)
        active = tuple(edge.guest_slot(self.home_experts) for edge in transfers if edge.target_rank == self.rank)
        caller = torch.npu.current_stream(originals[0].device)
        self.epoch += 1
        ready = struct.pack("<5Q", self.epoch, self.ready[0].data_ptr(), self.ready[1].data_ptr(),
                            self.home_experts, slots)
        metadata = _upload_route_tensor(torch.frombuffer(bytearray(ready), dtype=torch.uint8), originals[0].device)
        # The published int32 epoch is the low word of the same launch descriptor.
        stamp = metadata[:4].view(torch.int32)
        self.leased = True
        pending = []
        try:
            if self.used:
                self.stream.wait_event(self.consumed)
            self.stream.wait_stream(caller)
            with torch.npu.stream(self.stream):
                for tensor in (*originals, *banks, stamp):
                    tensor.record_stream(self.stream)
                for projection in ((1, 0) if backward else (0, 1)):
                    self._projection(originals, banks, transfers, projection, pending)
                    for slot in active:
                        publish_ready(self.ready[projection, slot, :1], stamp)
            yield banks, metadata
        except BaseException:
            # Preserve the lifetime of any HCCL work submitted before a failure.
            for work in pending:
                try:
                    work.wait()
                except RuntimeError:
                    continue
            raise
        finally:
            self.done.record(self.stream)
            caller.wait_event(self.done)
            self.consumed.record(caller)
            self.used, self.leased = True, False


class MXDeviceWeightPrefetch:
    """Describe phase-current weights for the fused MTE helpers."""

    def __init__(self, pool):
        self.pool = pool
        self.epoch = 0
        self.generation = -1
        self.consumed = torch.npu.Event()
        self.used = False
        self.leased = False

    @property
    def flags_bytes(self):
        pool = self.pool
        return (2 * MX_WEIGHT_HELPERS + pool.ranks) * pool.guest_slots * 64

    def wait_for_release(self):
        """Drain the last readers before freeing or replacing the symmetric bank."""
        if self.leased:
            raise RuntimeError("Cannot close MX device guest buffers during a weight lease")
        if self.used:
            self.consumed.synchronize()

    @contextmanager
    def lease(self, weights, placement, *, backward):
        pool = self.pool
        if self.leased:
            raise RuntimeError("MX device guest buffers already have an active lease")
        fields = ("row_data", "row_scale") if backward else ("col_data", "col_scale")
        originals = tuple(getattr(weight, field) for weight in weights for field in fields)
        if any(tensor is None or not tensor.is_contiguous() or tensor.shape[0] != pool.local_experts
               for tensor in originals):
            raise ValueError("MX device prefetch requires current contiguous weight axes")
        slots = placement.borrowed_capacity
        copies = placement.copies
        if (not 0 < slots <= pool.guest_slots or copies.shape != (pool.ranks, slots)
                or copies.dtype != torch.int32 or not copies.is_contiguous()):
            raise ValueError("MX device prefetch requires a dense INT32 copy table within the guest extent")
        if self.epoch == (1 << 31) - 1:
            raise RuntimeError("MX device projection readiness exhausted its epoch range")
        stream = torch.npu.current_stream(pool.device)
        if self.used:
            stream.wait_event(self.consumed)
        storage = pool.weights[-1].view(torch.uint8)
        if self.generation != pool.generation:
            storage[:self.flags_bytes].zero_()
            shmem.host_barrier()
            self.generation = pool.generation

        guests = []
        offset = self.flags_bytes
        for original in originals:
            size = original.numel() * original.element_size() // pool.local_experts * slots
            view = storage.narrow(0, offset, size).view(original.dtype)
            guests.append(view.view(slots, *original.shape[1:]))
            offset += (size + 63) // 64 * 64
        self.epoch += 1
        ready = storage.data_ptr()
        projection_bytes = pool.guest_slots * MX_WEIGHT_HELPERS * 64
        descriptor = _device_weight_descriptor(self.epoch, ready, projection_bytes, pool.local_experts,
                                               slots, copies.data_ptr(), backward=backward)
        metadata = _upload_route_tensor(torch.frombuffer(bytearray(descriptor), dtype=torch.uint8), pool.device)
        copies.record_stream(stream)
        self.leased = True
        try:
            yield guests, metadata
        finally:
            self.consumed.record(stream)
            self.used, self.leased = True, False
