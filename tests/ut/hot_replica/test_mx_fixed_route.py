# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify fixed MXFP8 device quota rendering independently of transport."""

from types import SimpleNamespace

import torch

from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import MXFixedReplicaRoute


def test_fixed_replica_spills_the_exact_source_suffix():
    spec = SimpleNamespace(local_experts=2, ep_size=4, num_experts=8, max_receive_rows=4)
    route = MXFixedReplicaRoute((-1, -1, -1, 0), spec, torch.device("cpu"))
    ids = (
        torch.tensor([0, 1, 0, 3], dtype=torch.int32), torch.tensor([0, 2, 0, 3], dtype=torch.int32),
        torch.tensor([0, 4], dtype=torch.int32), torch.empty(0, dtype=torch.int32),
    )
    wire = torch.stack([
        torch.cat((torch.tensor([0, row.numel() // 2, 15]), torch.bincount(row, minlength=8))).int()
        for row in ids
    ])
    expected = ([0, 1, 0, 4], [0, 3, 11, 4], [11, 6], [])
    counts = torch.stack([torch.bincount(torch.tensor(row, dtype=torch.int64), minlength=12) for row in expected])
    for rank, row in enumerate(ids):
        inverse = row.argsort(stable=True).argsort().int()
        virtual_wire, planned = route.prepare(wire, row, inverse, rank)
        assert planned.tolist() == expected[rank]
        torch.testing.assert_close(virtual_wire[:, :3], wire[:, :3])
        torch.testing.assert_close(virtual_wire[:, 3:], counts.int())
        assert virtual_wire[:, 3:].view(4, 4, 3).sum(dim=(0, 2)).tolist() == [4, 3, 1, 2]
