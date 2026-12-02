# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Optional non-reentrant PyTorch checkpoint boundary for whole MegaMoE invocations."""
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from .activation_policy import load_activation, offload_completion, store_activation


@dataclass
class _Pass:
    scope: object
    replay: bool
    cursor: int = 0
    token: object = None


_ACTIVE = ContextVar("hmc_megamoe_checkpoint_pass", default=None)


class _Scope:
    """One context_fn pair. PyTorch may enter its replay context more than once."""

    def __init__(self, records, output, replay):
        self.records = records
        self.output = output
        self.replay = replay

    def __enter__(self):
        if not self.replay:
            self.records.clear()
        current = _Pass(self, self.replay)
        current.token = _ACTIVE.set(current)
        return self

    def __exit__(self, *exc):
        _ACTIVE.reset(_ACTIVE.get().token)


def mega_moe_checkpoint_contexts(*, output="keep"):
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


def checkpoint_invocation(owner, forward, hidden, ids, probs, weights, counts):
    """Keep the original gradient edges and replay only downstream block operations."""
    current = _ACTIVE.get()
    if current is None:
        return forward(hidden, ids, probs, weights, counts)
    if owner._planner is not None:  # pylint: disable=protected-access
        raise ValueError("MegaMoE checkpoint contexts require ordinary expert placement")
    scope = current.scope
    signature = tuple((v.shape, v.dtype, v.device, v.requires_grad) if v is not None else None
                      for v in (hidden, ids, probs, *weights, counts))
    index = current.cursor
    current.cursor += 1
    if current.replay:
        if index >= len(scope.records) or scope.records[index][:2] != (owner, signature):
            raise RuntimeError("MegaMoE checkpoint invocation order or tensor metadata changed during replay")
        _, _, snapshot, event, differentiable = scope.records[index]
        if event is not None:
            torch.npu.current_stream(hidden.device).wait_event(event)
        value = (load_activation(snapshot, "offload", hidden.device) if scope.output == "offload"
                 else snapshot.clone())
        return value.detach().requires_grad_(differentiable)
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        value = forward(hidden, ids, probs, weights, counts)
    snapshot = (store_activation(value, "offload") if scope.output == "offload" else value.detach().clone())
    event = offload_completion(value.device) if value.device.type == "npu" else None
    scope.records.append((owner, signature, snapshot, event, value.requires_grad))
    return value
