# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Device coverage for owner routing, symmetric slot reuse and SHMEM lifetime."""
from contextlib import nullcontext
from math import prod
import os

import pytest
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from hyper_multicore import shmem
from hyper_multicore.experimental import DistributedMegaMuon, MuonShardPlan


def test_distributed_mega_muon_peer_puts() -> None:
    """Compare six asynchronous batches to full matrices assembled independently on CPU."""
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        group = dist.group.WORLD
        size, rank = dist.get_world_size(group), dist.get_rank(group)
        shapes, dims = ((4 * size, 9), (7, 3 * size), (size, 6, 3)), (0, 1, 0)
        plans = [MuonShardPlan(group, shapes, [(step + i // 2) % size for i in range(3)], dims)
                 for step in range(6)]
        matrices = [[((torch.arange(prod(shape)).view(shape) + step * 13) % 79).bfloat16()
                     for shape in shapes] for step in range(len(plans))]

        def update(x):
            return x + x.reshape(-1)[-1]

        def compute_owned(xs):
            # Keep an input alias alive through a subsequent dispatch.
            return [x if x.dim() == 3 else update(x) for x in xs]

        with pytest.raises(ValueError, match="engine"):
            with DistributedMegaMuon.one_sided(plans, data_engine="invalid"):
                pass
        for engine in ("hccl", "mte", "sdma"):
            result = []
            workspace = (nullcontext(DistributedMegaMuon(group)) if engine == "hccl" else
                         DistributedMegaMuon.one_sided(plans, heap_size_bytes=64 << 20, data_engine=engine))
            with workspace as pipeline:
                for plan, xs in zip(plans, matrices):
                    shards = [x.chunk(size, dim)[rank].contiguous().npu() for x, dim in zip(xs, dims)]
                    pipeline.submit(plan, shards, compute=compute_owned,
                                    apply=lambda ys: result.append([y.clone() for y in ys]))
                if engine == "hccl":
                    pipeline.finish()
            assert len(result) == len(matrices)
            for local, xs in zip(result, matrices):
                for y, x, dim in zip(local, xs, dims):
                    expected = x if x.dim() == 3 else update(x)
                    assert torch.equal(y.cpu(), expected.chunk(size, dim)[rank])
            assert shmem.debug_state()["reference_count"] == 0
    finally:
        dist.destroy_process_group()
