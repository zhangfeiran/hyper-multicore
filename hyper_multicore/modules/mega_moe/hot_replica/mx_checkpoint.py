# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retain an owned routed output for a deterministic reentrant checkpoint."""

from dataclasses import dataclass, replace
import os

import torch

from .checkpoint import ReplayRecord, reentrant_record


# The same vote must select the same replay graph on every rank.
_VOTES = {'output': 1, 'up': 2, 'state': 3, 'input': 4}


@dataclass
class _SavedOutput:
    inputs: tuple[torch.Tensor, ...]
    stream: object
    policy: int
    retained: str
    output: torch.Tensor | None = None
    up: torch.Tensor | None = None
    columns: tuple[torch.Tensor, ...] | None = None


class _Transfer:
    """Move the activation to the first replay only, even if another replay overlaps."""

    def __init__(self, saved):
        self._slot = [saved]

    def take(self):
        """Share a single pop across the shallow per-replay copies of the record."""
        try:
            return self._slot.pop()
        except IndexError:
            return None


@dataclass
class MXOutputReplay:
    """One vote per source, piggybacked on the regular count all-gather."""

    record: ReplayRecord | None
    vote: torch.Tensor | None = None
    agreed: torch.Tensor | None = None
    retained: str = 'output'
    transfer: bool = False

    @property
    def keep_up(self):
        return self.retained != 'output'

    @property
    def keep_state(self):
        # Both modes retain the exact X operand for TN, so F must send BF16.
        return self.retained in ('state', 'input')

    @property
    def rebuild_activation(self):
        return self.retained == 'input'

    def contribute(self, payload):
        """Original forwards have no vote. Every replay participates, including misses."""
        if self.vote is None:
            return payload
        return torch.cat((payload, self.vote))

    def resolve(self, wire):
        """Strip the vote before validation and native planning, without a host read."""
        if self.vote is None:
            return wire
        self.agreed = wire[:, -1].eq(_VOTES[self.retained]).all().reshape(1)
        return wire[:, :-1].contiguous()

    def projection(self, placement):
        """Supply a private Up for R, even on a remote miss or a second replay."""
        # A peer can veto reuse. Only the sole owner may overwrite a saved tensor.
        saved = self.record.activation.up
        up = saved if self.transfer else saved.clone()
        # This descriptor controls only the forward helper. On a unanimous hit
        # neither projection reads a guest weight. Keep B's real table intact.
        copies = torch.where(self.agreed, -1, placement.copies)
        placement = replace(placement, copies=copies)
        return up, placement

    def restore_columns(self, *outputs):
        """Initialize private backward buffers before a possibly vetoed replay."""
        for dest, source in zip(outputs, self.record.activation.columns, strict=True):
            if source.shape != dest.shape or source.dtype != dest.dtype:
                raise RuntimeError('MX checkpoint changed the activation shape')
            dest.view(torch.uint8).copy_(source.view(torch.uint8))

    def take_columns(self):
        """Only a consumed checkpoint can supply writable TN storage."""
        if self.transfer and self.keep_state and self.vote is not None:
            return self.record.activation.columns
        return None

    def restore(self, computed, up=None, columns=None):
        """Only the checkpoint owns the snapshot. No backward graph retains its storage."""
        if self.record is None:
            return computed
        saved = self.record.activation
        if self.vote is None:
            saved.output = computed.detach().clone()
            if self.keep_up:
                # The no-save forward allocated a private Up. It is never a workspace view.
                saved.up = up.detach()
            if self.keep_state:
                saved.columns = tuple(t.detach() for t in columns)
            if self.transfer:
                self.record.activation = _Transfer(saved)
            return computed
        return torch.where(self.agreed, saved.output, computed)


def _same_bytes(lhs, rhs):
    # Compare signed zeros and NaN payloads as well as numerical values.
    return lhs.contiguous().view(torch.uint8).eq(rhs.contiguous().view(torch.uint8)).all()


def prepare_output_replay(owner, hidden, ids, probs, counts, flags, stream):
    """A changed generation, device, stream, policy or any changed input forces full execution."""
    mode = os.environ.get('HYPER_MULTICORE_A5_MX_CHECKPOINT_OUTPUT')
    if mode not in ('1', 'up', 'state', 'up_once', 'state_once', 'input_once'):
        return None
    transfer = mode.endswith('_once')
    retained = 'output' if mode == '1' else mode.removesuffix('_once')
    context = reentrant_record(owner)
    if context is None:
        return None
    record, replay, same_parameters = context
    tensors = (hidden, ids, probs) if counts is None else (hidden, ids, probs, counts)
    # The no-save packet format and autograd participation change between F and R.
    policy = flags >> 12
    if not replay:
        if record is None or flags & 1 or not same_parameters:
            return None
        record.activation = _SavedOutput(tuple(t.detach().clone() for t in tensors), stream, policy, retained)
        return MXOutputReplay(record, retained=retained, transfer=transfer)

    saved = record.activation if record is not None else None
    if transfer:
        saved = saved.take() if isinstance(saved, _Transfer) else None
        if record is not None:
            record.activation = saved
    if (not same_parameters or not flags & 1 or not isinstance(saved, _SavedOutput)
            or saved.output is None or saved.stream != stream or saved.policy != policy
            or saved.retained != retained
            or (saved.up is not None) != (retained != 'output')
            or (saved.columns is not None) != (retained in ('state', 'input'))
            or len(saved.inputs) != len(tensors)
            or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                   for a, b in zip(saved.inputs, tensors))):
        return MXOutputReplay(None, hidden.new_zeros((1,), dtype=torch.int32))
    matched = _same_bytes(hidden, saved.inputs[0])
    for current, previous in zip(tensors[1:], saved.inputs[1:]):
        matched = matched & _same_bytes(current, previous)
    vote = matched.reshape(1).to(torch.int32) * _VOTES[retained]
    return MXOutputReplay(record, vote, retained=retained, transfer=transfer)
