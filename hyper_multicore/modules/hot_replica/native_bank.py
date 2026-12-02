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
"""SHMEM expert weights and gradients for Native EP."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock

import torch

from hyper_multicore import shmem
from hyper_multicore._core_spec import get_device_core_spec

from .native_ep import _CHECKPOINT_GUEST_WEIGHTS, _grouped, _weight_partials
from .shmem_transfer import SharedExpertPool


@dataclass(frozen=True)
class _BankCall:
    pool: SharedExpertPool
    copies: torch.Tensor
    width: int

    @contextmanager
    def lease(self):
        self.pool.claim("EIO")
        try:
            yield
        finally:
            self.pool.release()

    def prefetch(self, w13, w2):
        banks = self.pool.prefetch((w13, w2), self.copies, self.width)
        return tuple(weight[self.pool.local_experts:] for weight in banks)

    def return_gradients(self, partials, dtypes):
        return self.pool.return_generated_gradients(
            partials, self.copies, output_dtypes=dtypes, published_slots=self.width,
        )


class _BankExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, w13, w2, counts, bank):
        import torch_npu

        groups = torch.tensor(counts, dtype=torch.int64, device=rows.device)
        home_rows = sum(counts[:w13.size(0)])
        with bank.lease():
            guest13, guest2 = bank.prefetch(w13, w2)
            if rows.size(0):
                up = _grouped(rows, w13, guest13, groups, home_rows)
                act = torch_npu.npu_swiglu(up, dim=-1)
                output = _grouped(act, w2, guest2, groups, home_rows)
            else:
                up = rows.new_empty((0, w13.size(-1)))
                act = rows.new_empty((0, w2.size(1)))
                output = rows.clone()
            replay = _CHECKPOINT_GUEST_WEIGHTS.get()
            guests = ()
            if replay is not None:
                # Original checkpoint F saves metadata only. R needs owned
                # storage because other calls can reuse the shared bank.
                guests = (guest13.clone(), guest2.clone()) if replay else (guest13, guest2)
            ctx.save_for_backward(rows, w13, w2, groups, up, act, *guests)
            ctx.bank, ctx.home_rows = bank, home_rows
            bank.pool.track_graph(ctx)
        return output

    @staticmethod
    def backward(ctx, dy):
        import torch_npu

        rows, w13, w2, groups, up, act, *guests = ctx.saved_tensors
        bank, home_rows = ctx.bank, ctx.home_rows
        need_dx, need_dw13, need_dw2 = ctx.needs_input_grad[:3]
        dy = dy.contiguous()
        dx = dw13 = dw2 = dup = None
        with bank.lease():
            if need_dx or need_dw13:
                guest13, guest2 = guests if guests else bank.prefetch(w13, w2)
                if rows.size(0):
                    dact = _grouped(dy, w2, guest2, groups, home_rows, transpose=True)
                    dup = torch_npu.npu_swiglu_backward(dact, up, dim=-1)
                else:
                    dup = up.clone()
                if need_dx:
                    dx = _grouped(dup, w13, guest13, groups, home_rows, transpose=True) if rows.size(0) else dy.clone()
            if need_dw13 or need_dw2:
                boundaries = groups.cumsum(0)
                partials = (_weight_partials(rows, dup if need_dw13 else None, boundaries, w13),
                            _weight_partials(act, dy if need_dw2 else None, boundaries, w2))
                owner13, owner2 = bank.return_gradients(partials, (w13.dtype, w2.dtype))
                dw13 = owner13 if need_dw13 else None
                dw2 = owner2 if need_dw2 else None
            bank.pool.release_graph(ctx)
        return dx, dw13, dw2, None, None


class NativeExpertBank:
    """Own a shared bank for serial calls of one Native EP geometry."""

    def __init__(self, group):
        self.group = group
        self._lock = RLock()
        self._pool = None
        self._closed = False

    def bind(self, hidden, intermediate, plan):
        home = plan.config.home_experts
        width = plan.config.replica_slots_per_rank
        with self._lock:
            if self._closed:
                raise RuntimeError("Native HotReplica SHMEM bank is closed")
            if self._pool is None:
                device = hidden.device.index if hidden.device.index is not None else torch.npu.current_device()
                blocks = get_device_core_spec(device).num_cube_cores
                pool = SharedExpertPool(
                    hidden, self.group, home, intermediate, blocks, "EIO", root=self, access=lambda: self._lock,
                )
                shmem.acquire(self.group)
                try:
                    pool.allocate()
                except BaseException:
                    pool.close()
                    shmem.release()
                    raise
                self._pool = pool
            pool = self._pool
            if (pool.local_experts, pool.hidden, pool.intermediate, pool.device, pool.dtype) != (
                home, hidden.size(-1), intermediate, hidden.device, hidden.dtype,
            ):
                raise ValueError("A Native HotReplica SHMEM bank uses one device and expert geometry")
        copies = torch.tensor([row[home:] for row in plan.slot_to_logical], dtype=torch.int32, device=hidden.device)
        return _BankCall(pool, copies, width), tuple(range(home, home + width))

    def execute(self, rows, w13, w2, counts, bank):
        """Run Native experts with the bank bound to this invocation's placement."""
        return _BankExperts.apply(rows, w13, w2, counts, bank)

    def close(self):
        """Drain the bank and release its SHMEM runtime reference."""
        with self._lock:
            if self._closed:
                return
            if self._pool is not None:
                self._pool.close()
                shmem.release()
            self._closed = True
