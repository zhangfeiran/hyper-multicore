# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual owner exchanges, including ranks with no assigned matrices."""
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from hyper_multicore.experimental import DistributedMegaMuon, MuonShardPlan


def _exercise(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3, timeout=timedelta(seconds=35))
    try:
        pg = dist.group.WORLD
        pipeline = DistributedMegaMuon(pg)
        shapes = [(12, 7), (5, 9), (6, 2, 4)]
        dims = [0, 1, 0]
        order = []
        checked = []
        collective = dist.all_to_all_single

        def record(*args, **kwargs):
            assert kwargs["async_op"]
            order.append("exchange")
            return collective(*args, **kwargs)

        with patch.object(dist, "all_to_all_single", side_effect=record):
            for step in range(6):
                plan = MuonShardPlan(pg, shapes, [(step + i // 2) % 3 for i in range(3)], dims,
                                     contiguous_shards=bool(step % 2))
                values = [((torch.arange(torch.tensor(s).prod()).reshape(s) % 29) + step).bfloat16() for s in shapes]
                local = [v.chunk(3, dim=d)[rank] for v, d in zip(values, dims)]

                def compute(matrices, plan=plan, refs=values):
                    assert all(torch.equal(v, refs[i]) for v, i in zip(matrices, plan.owned))
                    # The first output can alias its dispatch slot.
                    return [v if i == 0 else v + v.flatten()[0] for v, i in zip(matrices, plan.owned)]

                def apply(updates, step=step, refs=values):
                    for i, (actual, v, dim) in enumerate(zip(updates, refs, dims)):
                        if step % 2:
                            assert actual.is_contiguous()
                        want = v if i == 0 else v + v.flatten()[0]
                        assert torch.equal(actual, want.chunk(3, dim=dim)[rank])
                    checked.append(step)

                pipeline.submit(plan, local, compute=compute, apply=apply, during_first_gather=lambda: order.append("local"))
            pipeline.finish()
        assert checked == list(range(6))
        assert order == ["exchange", "local"] + ["exchange"] * 11
        with pytest.raises(ValueError, match="equal nonempty"):
            MuonShardPlan(pg, [(2, 8)], [0], [0])
        # A failed user callback must join its submitted dispatch before releasing scratch.
        plan = MuonShardPlan(pg, [(3, 4)] * 3, [0, 1, 2], [0] * 3)
        def fail(_):
            raise RuntimeError("owner failed")
        pipeline.submit(plan, [torch.ones(1, 4, dtype=torch.bfloat16)] * 3, compute=fail, apply=lambda _: None)
        with pytest.raises(RuntimeError, match="owner failed"):
            pipeline.finish()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_owner_dispatch_compute_return(tmp_path):
    mp.start_processes(_exercise, args=((tmp_path / "store").as_uri(),), nprocs=3, start_method="fork")
