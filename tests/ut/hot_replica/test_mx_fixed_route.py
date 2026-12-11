# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify fixed MXFP8 device quota rendering independently of transport."""

from types import SimpleNamespace

import torch

from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import MXDeviceReplicaRoute, MXFixedReplicaRoute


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


def test_device_planner_changes_weight_and_gradient_edges_with_route():
    """Rotate donor and guest while keeping the executor's physical width."""
    spec = SimpleNamespace(local_experts=2, ep_size=4, num_experts=8, max_receive_rows=4)
    route = MXDeviceReplicaRoute(spec, (0, 0, 0, 0), torch.device("cpu"))
    original = (torch.tensor([0, 1, 0, 3]), torch.tensor([0, 2, 0, 3]), torch.tensor([0, 4]),
                torch.empty(0, dtype=torch.int64))
    for shift in (0, 2):
        rows = tuple((row + 2 * shift) % spec.num_experts for row in original)
        wire = torch.stack([
            torch.cat((torch.tensor([0, row.numel() // 2, 15]), torch.bincount(row, minlength=8))).int()
            for row in rows
        ])
        copies = [-1] * 4
        copies[(3 + shift) % 4] = 2 * shift
        fixed = MXFixedReplicaRoute(copies, spec, torch.device("cpu"))
        for rank, row in enumerate(rows):
            inverse = row.argsort(stable=True).argsort().int()
            expected_wire, expected_ids = fixed.prepare(wire, row.int(), inverse, rank)
            actual_wire, actual_ids, edges = route.prepare(wire, row.int(), inverse, rank)
            assert edges.flatten().tolist() == copies
            torch.testing.assert_close(actual_wire, expected_wire)
            torch.testing.assert_close(actual_ids, expected_ids)
