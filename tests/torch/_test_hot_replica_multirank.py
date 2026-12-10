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
"""Multi-rank HotReplica weight publication and gradient-return check."""

from contextlib import closing
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from hyper_multicore import MegaMoeNumericsOptions
from hyper_multicore.experimental import HotReplicaPlanner
from hyper_multicore.modules.mega_moe.hot_replica.bf16.native import load_native_extension
from tests.torch._test_hot_replica import _compare, _expert, _train


def _initialize_process_group() -> torch.device:
    """Use the cluster runner's forwarded store with PTA's static rank table."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    timeout = timedelta(seconds=300)
    if port := os.environ.get("SSH_STORE_PORT"):
        store = dist.TCPStore("127.0.0.1", int(port), world_size=None, is_master=False, timeout=timeout)
        dist.init_process_group("hccl", store=store, rank=int(os.environ["RANK"]),
                                world_size=int(os.environ["WORLD_SIZE"]), timeout=timeout)
    else:
        dist.init_process_group("hccl", timeout=timeout)
    return torch.device("npu", local_rank)


def _inputs(rank: int, round_index: int, device: torch.device):
    """Build repeatable rank-local values with fresh weights on every epoch."""
    generator = torch.Generator(device="cpu").manual_seed(519 + rank)
    tokens, hidden, intermediate = 256, 512, 256
    x = (torch.randn((tokens, hidden), generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16)
    x.requires_grad_()
    weights = tuple(
        (torch.randn(shape, generator=generator) * 0.02 + round_index * 0.001)
        .to(device=device, dtype=torch.bfloat16).requires_grad_()
        for shape in ((2, hidden, 2 * intermediate), (2, intermediate, hidden))
    )
    probabilities = torch.ones((tokens, 1), dtype=torch.float32, device=device, requires_grad=True)
    ids = torch.zeros((tokens, 1), dtype=torch.int32, device=device)
    upstream = torch.randn((tokens, hidden), generator=generator).to(device=device, dtype=torch.bfloat16)
    return ids, (x, probabilities, *weights), upstream


def _binding_receipt(operator, rank, global_rank):
    """Verify the actual expert 0 edge and the EP/SHMEM identity."""
    placement = operator._resource_group.resources.placement  # pylint: disable=protected-access
    assert placement.pool is not None and placement.statistics["placements"]
    owners = placement.bounded.geometry.owners
    assert owners == ((-1,), (0,))
    assert placement.pool.statistics.get("fused_gradient_returns", 0) > 0
    shmem_rank, shmem_size = load_native_extension("_hot_replica_shared_bridge").runtime_state()
    assert (shmem_rank, shmem_size) == (rank, 2), (rank, shmem_rank, shmem_size)
    nodes = placement.rank_nodes
    return {
        "ep_rank": rank, "global_rank": global_rank, "shmem_pe": shmem_rank, "world_size": shmem_size,
        "rank_nodes": nodes, "guest_owners": owners, "remote_edge": nodes[0] != nodes[1],
        "execution_modes": dict(placement.statistics), "bank_statistics": dict(placement.pool.statistics),
    }


def main() -> None:
    """Compare home execution to a repeated cross-rank replicated execution."""
    device = _initialize_process_group()
    try:
        assert dist.get_world_size() == 2
        ep_group = dist.new_group(ranks=(1, 0))
        rank, global_rank = dist.get_rank(ep_group), dist.get_rank()
        planner = HotReplicaPlanner(replica_slots_per_rank=1, receive_capacity_percent=100, cross_node_cost=1.5)
        options = {
            "group": ep_group, "capacity_growth_factor": 1.0, "initial_capacity_factor": 2.5,
            "numerics": MegaMoeNumericsOptions(apply_probs_before_fc2=True),
        }
        results = []
        with (closing(_expert(512, 256, 2, 1, **options)) as home,
              closing(_expert(512, 256, 2, 1, planner, **options)) as replica):
            for round_index in range(3):
                inputs = _inputs(rank, round_index, device)
                reference = _train(home, *inputs)
                _compare(_train(replica, *inputs), reference, rtol=.02, atol=.002)
                results.append(_binding_receipt(replica, rank, global_rank))
            torch.npu.synchronize()
        result_path = Path(os.environ["HOT_REPLICA_TEST_RESULTS"]) / f"rank-{global_rank}.json"
        result = {"ep_rank": rank, "global_rank": global_rank, "rounds": results}
        result_path.write_text(json.dumps(result, indent=2) + "\n")
        print("HOT_REPLICA_MULTIRANK_RESULT " + json.dumps(result), flush=True)
        dist.destroy_process_group(ep_group)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
