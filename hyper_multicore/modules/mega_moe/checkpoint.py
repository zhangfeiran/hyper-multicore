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
"""Optional non-reentrant PyTorch checkpoint boundary for whole MegaMoE invocations."""
from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, Literal
from dataclasses import dataclass

import torch

from .activation_policy import load_activation, store_activation


@dataclass
class _Pass:
    scope: object
    replay: bool
    cursor: int = 0
    token: object = None


_ACTIVE = ContextVar("hmc_megamoe_checkpoint_pass", default=None)


class _Scope:
    """One context_fn pair. PyTorch may enter its replay context more than once."""

    def __init__(self, records: list, output: str, replay: bool) -> None:
        """Share this checkpoint invocation's tape with its paired scope."""
        self.records = records
        self.output = output
        self.replay = replay

    def __enter__(self) -> _Scope:
        """Start each replay at the first original invocation."""
        if not self.replay:
            self.records.clear()
        current = _Pass(self, self.replay)
        current.token = _ACTIVE.set(current)
        return self

    def __exit__(self, *exc: Any) -> None:
        """Restore the containing scope, including PyTorch early-stop exits."""
        _ACTIVE.reset(_ACTIVE.get().token)


def mega_moe_checkpoint_contexts(*, output: Literal["keep", "offload"] = "keep") -> tuple[_Scope, _Scope]:
    """Use as context_fn of checkpoint(..., use_reentrant=False).

    Each original MegaMoE invocation owns its backward state according to its
    activation policy. Re-execution of the surrounding block reads a private
    snapshot of the token-major output. As with ordinary PyTorch checkpointing,
    inputs, logical parameters and control flow must describe the same computation.
    """
    if output not in ("keep", "offload"):
        raise ValueError("checkpoint output must be keep or offload")
    records = []
    return _Scope(records, output, False), _Scope(records, output, True)


def _pack(tensor):
    # Installing an inner pair of hooks makes the opaque call own its saved
    # tensors. Preserve mutation checks that a user-installed hook must supply.
    return tensor.detach(), tensor._version  # pylint: disable=protected-access


def _unpack(value):
    tensor, version = value
    if tensor._version != version:  # pylint: disable=protected-access
        raise RuntimeError("A tensor saved for MegaMoE backward was modified in-place")
    return tensor


def checkpoint_invocation(owner: Any, forward: Callable, hidden: torch.Tensor, ids: torch.Tensor,
                          probs: torch.Tensor, weights: tuple[torch.Tensor, ...],
                          counts: torch.Tensor | None, **forward_options) -> torch.Tensor:
    """Keep the original gradient edges and replay only downstream block operations."""
    current = _ACTIVE.get()
    if current is None:
        return forward(hidden, ids, probs, weights, counts, **forward_options)
    if owner._planner is not None:  # pylint: disable=protected-access
        raise ValueError("MegaMoE checkpoint contexts require ordinary expert placement")
    scope = current.scope
    signature = tuple((v.shape, v.dtype, v.device, v.requires_grad) if v is not None else None
                      for v in (hidden, ids, probs, *weights, counts))
    index = current.cursor
    current.cursor += 1
    if current.replay:
        if (index >= len(scope.records) or scope.records[index][0] is not owner
                or scope.records[index][1] != signature):
            raise RuntimeError("MegaMoE checkpoint invocation order or tensor metadata changed during replay")
        _, _, snapshot, event, differentiable = scope.records[index]
        if event is not None:
            stream = torch.npu.current_stream(hidden.device)
            stream.wait_event(event)
            if snapshot.device.type == "npu":
                snapshot.record_stream(stream)
        value = (load_activation(snapshot, "offload", hidden.device) if scope.output == "offload"
                 else snapshot.clone())
        return value.detach().requires_grad_(differentiable)
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        value = forward(hidden, ids, probs, weights, counts, **forward_options)
    # The caller may mutate the returned tensor as soon as this function exits.
    snapshot = store_activation(value.detach().clone(), scope.output)
    event = (torch.npu.current_stream(value.device).record_event()
             if scope.output == "keep" and value.device.type == "npu" else None)
    scope.records.append((owner, signature, snapshot, event, value.requires_grad))
    return value
