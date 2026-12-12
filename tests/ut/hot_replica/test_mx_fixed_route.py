# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify fixed MXFP8 device quota rendering independently of transport."""

from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import MXDeviceReplicaRoute, MXFixedReplicaRoute


def test_fixed_replica_spills_the_exact_source_suffix():
    spec = SimpleNamespace(local_experts=2, ep_size=4, num_experts=8, max_receive_rows=256)
    route = MXFixedReplicaRoute((-1, -1, -1, 0), spec, torch.device("cpu"))
    ids = (
        torch.tensor([0, 1, 0, 3], dtype=torch.int32), torch.tensor([0, 2, 0, 3], dtype=torch.int32),
        torch.tensor([0, 4], dtype=torch.int32), torch.empty(0, dtype=torch.int32),
    )
    ids = tuple(row.view(-1, 2).repeat_interleave(64, dim=0).flatten() for row in ids)
    wire = torch.stack([
        torch.cat((torch.tensor([0, row.numel() // 2, 15]), torch.bincount(row, minlength=8))).int()
        for row in ids
    ])
    expected = ([0, 1, 0, 4], [0, 3, 11, 4], [11, 6], [])
    expected = [torch.tensor(row).view(-1, 2).repeat_interleave(64, dim=0).flatten().tolist() for row in expected]
    counts = torch.stack([torch.bincount(torch.tensor(row, dtype=torch.int64), minlength=12) for row in expected])
    for rank, row in enumerate(ids):
        inverse = row.argsort(stable=True).argsort().int()
        virtual_wire, planned = route.prepare(wire, row, inverse, rank)
        assert planned.tolist() == expected[rank]
        torch.testing.assert_close(virtual_wire[:, :3], wire[:, :3])
        torch.testing.assert_close(virtual_wire[:, 3:], counts.int())
        assert virtual_wire[:, 3:].view(4, 4, 3).sum(dim=(0, 2)).tolist() == [256, 192, 64, 128]


def test_device_planner_changes_weight_and_gradient_edges_with_route():
    """Rotate donor and guest while keeping the executor's physical width."""
    spec = SimpleNamespace(local_experts=2, ep_size=4, num_experts=8, max_receive_rows=256)
    route = MXDeviceReplicaRoute(spec, (0, 0, 0, 0), torch.device("cpu"))
    original = (torch.tensor([0, 1, 0, 3]), torch.tensor([0, 2, 0, 3]), torch.tensor([0, 4]),
                torch.empty(0, dtype=torch.int64))
    original = tuple(row.view(-1, 2).repeat_interleave(64, dim=0).flatten() for row in original)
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


def _render(counts, cap, *, edges=(), nodes=(), fixed=None, flags=0):
    peers, experts = counts.shape
    spec = SimpleNamespace(local_experts=experts // peers, ep_size=peers, num_experts=experts, max_receive_rows=cap)
    if fixed is None:
        planner = MXDeviceReplicaRoute(spec, nodes or (0,) * peers, "cpu", mte_edges=edges)
    else:
        planner = MXFixedReplicaRoute(fixed, spec, "cpu")
    wire = torch.zeros(peers, experts + 3, dtype=torch.int32)
    wire[:, 1] = counts.sum(1)
    wire[:, 2] = flags
    wire[:, 3:] = counts
    # Independent source intervals, including empty sources and splits within a source.
    rows = []
    for rank in range(peers):
        row = torch.arange(experts).repeat_interleave(counts[rank]).flip(0)
        inverse = row.argsort(stable=True).argsort().int()
        actual, ids, *edge = planner.prepare(wire, row, inverse, rank)
        torch.testing.assert_close(actual[:, :3], wire[:, :3])
        rows.append(torch.bincount(ids, minlength=peers * planner.width).int())
        if rank == 0:
            expected = actual[:, 3:]
            copies = (edge or [planner.copies])[0].flatten().tolist()
        torch.testing.assert_close(actual[:, 3:], expected)
        assert (edge or [planner.copies])[0].flatten().tolist() == copies
    torch.testing.assert_close(torch.stack(rows), expected)
    return copies, expected.reshape(peers, peers, planner.width)


@pytest.mark.parametrize("fixed", [None, (-1, 0)])
def test_source_suffix_keeps_full_k64_groups(fixed):
    counts = torch.tensor([[53, 9, 20, 0], [78, 13, 0, 20]], dtype=torch.int32)
    copies, wire = _render(counts, 128, fixed=fixed)
    assert copies == [-1, 0]
    assert wire[:, 0, 0].tolist() == [53, 11]
    assert wire[:, 1, -1].tolist() == [0, 67]
    assert wire.sum((0, 2)).tolist() == [86, 107]


@pytest.mark.parametrize("rows", [0, 1, 63, 64, 65, 127, 128, 129])
def test_unused_fixed_edge_does_not_split_tail(rows):
    counts = torch.tensor([[rows, 0], [0, 0]], dtype=torch.int32)
    _, wire = _render(counts, 129, fixed=(-1, 0))
    assert wire.sum((0, 2)).tolist() == [rows, 0]


def test_next_expert_can_fit_and_unreachable_or_too_small_guest_fails_closed():
    # Excess 12. Expert 0 must move 31 rows, expert 1 can move 15.
    counts = torch.tensor([[95, 79, 0, 0], [0, 0, 73, 74]], dtype=torch.int32)
    copies, wire = _render(counts, 162)
    assert copies == [-1, 1]
    assert wire.sum((0, 2)).tolist() == [159, 162]
    for kwargs in (dict(nodes=(1, 2)), dict(edges=((1, 0), (0, 1))), dict(fixed=(-1, 0))):
        _, rejected = _render(counts, 162, **kwargs)
        assert rejected.sum((0, 2)).max() > 162
        assert rejected.sum() == counts.sum()


def test_sparse_reachable_edges_replace_sorted_pairing():
    edges = tuple(tuple(i + j == 3 for i in range(4)) for j in range(4))
    copies, wire = _render(torch.diag(torch.tensor([192, 160, 32, 48])), 128, edges=edges)
    assert copies == [-1, -1, 1, 0]
    assert wire.sum((0, 2)).tolist() == [128, 128, 64, 112]


def test_all_three_by_three_graphs_agree_with_exhaustive_assignment():
    spec = SimpleNamespace(local_experts=1, ep_size=6, num_experts=6, max_receive_rows=128)
    counts = torch.diag(torch.tensor([192, 160, 144, 0, 16, 32], dtype=torch.int32))
    wire = torch.cat((torch.zeros(6, 3, dtype=torch.int32), counts), dim=1)
    wire[:, 1] = counts.diag()
    empty = torch.empty(0, dtype=torch.int32)
    for mask in range(512):
        edges = [[False] * 6 for _ in range(6)]
        for i in range(3):
            for j in range(3, 6):
                edges[i][j] = edges[j][i] = bool(mask & (1 << (3 * i + j - 3)))
        feasible = any(all(edges[i][j] for i, j in enumerate(p)) for p in permutations(range(3, 6)))
        plan = MXDeviceReplicaRoute(spec, (0,) * 6, "cpu", mte_edges=edges)
        actual, _, copies = plan.prepare(wire, empty, empty, 3)
        placed = actual[:, 3:].view(6, 6, 2)
        assert (placed.sum((0, 2)).max().item() <= 128) == feasible
        assert torch.equal(placed.sum((1, 2)), counts.sum(1))
        assert all(i < 0 or edges[i][j] for j, i in enumerate(copies.flatten().tolist()))
        if feasible:
            assert placed[:, :3, 0].sum(0).tolist() == [128] * 3


@pytest.mark.parametrize("mode,flags", [("minimum", 0), ("balanced", 1 << 14)])
def test_share_adjusts_only_the_existing_suffix(monkeypatch, mode, flags):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", mode)
    assert replica_share_mask() == flags
    # Split an expert across two sources. The last source sends none of that expert.
    counts = torch.tensor([[210, 100, 0, 0, 0, 0], [363, 0, 0, 0, 6, 0], [0, 0, 300, 0, 0, 0]])
    copies, placed = _render(counts, 640, flags=flags)
    assert copies == [-1, -1, 0]
    keep = {"minimum": 512, "balanced": 256}[mode]
    assert placed[:, 0, 0].tolist() == [210, keep - 210, 0]
    assert placed[:, 2, 2].tolist() == [0, 573 - keep, 0]
    assert placed.sum((0, 2)).tolist() == [100 + keep, 300, 579 - keep]


def test_share_matches_exhaustive_legal_cuts():
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _cpu_replica_plan

    cap = 512
    for rows in (257, 320, 400, 480, 512, 513, 576, 767, 960, 1024):
        for other in (0, 32, 127, 256):
            for guest in (0, 53, 64, 129, 256, 448, 511):
                owner = rows + other
                if owner <= cap:
                    continue
                legal = [k for k in range(0, rows, 64) if other + k <= cap and guest + rows - k <= cap]
                balanced = min(legal, key=lambda k: (abs(other + k - guest - rows + k), -k), default=0)
                counts = torch.tensor([[rows, other, guest, 0], [0, 0, 0, 0]], dtype=torch.int32)
                for flag, expected in ((0, max(legal, default=0)), (1 << 14, balanced)):
                    copies, keep = _cpu_replica_plan(counts, (0, 0), (), 2, cap, flag)
                    if legal:
                        assert copies.tolist() == [-1, 0] and int(keep[1]) == expected
                    else:
                        assert copies.tolist() == [-1, -1]


def test_selective_reduces_only_a_unique_feasible_peak(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    name = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.delenv(name, raising=False)
    assert replica_share_mask() == 0
    monkeypatch.setenv(name, "selective")
    flags = replica_share_mask()
    assert flags == 3 << 13
    # The coldest peer is remote. The next one has no MTE link to the owner.
    counts = torch.diag(torch.tensor([512, 0, 32, 64]))
    links = [[{i, j} != {0, 2} for j in range(4)] for i in range(4)]
    topology = dict(nodes=(0, 1, 0, 0), edges=links)
    for mode in (0, 1 << 14):
        assert _render(counts, 512, flags=mode, **topology)[0] == [-1] * 4
    copies, physical = _render(counts, 512, flags=flags, **topology)
    assert copies == [-1, -1, -1, 0]
    assert physical.sum((0, 2)).tolist() == [320, 0, 32, 256]
    assert _render(counts, 512, flags=flags, nodes=(0, 1, 1, 1))[0] == [-1] * 4


@pytest.mark.parametrize("loads", [(0, 0), (256, 256), (256, 192), (64, 0), (1, 0), (320, 320, 0)])
def test_selective_declines_ties_and_non_improving_moves(loads):
    copies, physical = _render(torch.diag(torch.tensor(loads)), 512, flags=3 << 13)
    assert copies == [-1] * len(loads)
    assert physical.sum((0, 2)).tolist() == list(loads)


def test_selective_preserves_required_edges_even_when_peak_cannot_be_reduced():
    counts = torch.diag(torch.tensor([576, 576, 192, 64, 128, 0]))
    for cap in (256, 512):
        expected, original = _render(counts, cap, flags=1 << 14)
        actual, physical = _render(counts, cap, flags=3 << 13)
        assert actual == expected
        assert (physical.sum((0, 2)).max().item() <= cap) == (cap == 512)
        torch.testing.assert_close(physical, original)


def test_selective_agrees_with_exhaustive_peak_feasibility():
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _cpu_replica_plan

    for rows in (0, 1, 63, 64, 65, 127, 128, 129, 320, 511):
        for other in (0, 32, 64, 127):
            peak = rows + other
            for cold in (0, 1, 64, 127, peak - 1):
                if not 0 <= cold < peak:
                    continue
                counts = torch.tensor([[rows, other, cold, 0], [0] * 4], dtype=torch.int32)
                copies, keep = _cpu_replica_plan(counts, (0, 0), (), 2, 640, 3 << 13)
                legal = {i: [k for k in range(0, size, 64) if cold + size - k < peak]
                         for i, size in enumerate((rows, other))}
                expert = max((i for i in legal if legal[i]), key=lambda i: (rows, other)[i], default=-1)
                assert copies.tolist() == [-1, expert]
                if expert >= 0:
                    size = (rows, other)[expert]
                    assert int(keep[1]) == min(legal[expert],
                                               key=lambda k: (abs(peak - cold - 2 * (size - k)), -k))


@pytest.mark.parametrize("cap", [448, 512, 640])
def test_two_pairs_preserves_first_edge_and_its_k64_prefix(monkeypatch, cap):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "two_pairs")
    flags = replica_share_mask()
    assert flags == 7 << 13
    counts = torch.diag(torch.tensor([512, 448, 48, 0]))
    one, previous = _render(counts, cap, flags=3 << 13)
    two, actual = _render(counts, cap, flags=flags)
    assert one == [-1, -1, -1, 0]
    assert two == [-1, -1, 1, 0]
    torch.testing.assert_close(actual[:, [0, 3]], previous[:, [0, 3]])
    assert actual.sum((0, 2)).tolist() == [256, 256, 240, 256]


@pytest.mark.parametrize("loads", [(512, 320, 320, 0), (512, 324, 320, 0), (512, 256, 64, 0)])
def test_second_pair_needs_a_strict_improvement(loads):
    counts = torch.diag(torch.tensor(loads))
    copies, actual = _render(counts, 512, flags=7 << 13)
    assert copies == [-1, -1, -1, 0]
    assert actual.sum((0, 2)).tolist() == [256, loads[1], loads[2], 256]


def test_second_pair_observes_sparse_access_and_node_membership():
    counts = torch.diag(torch.tensor([512, 448, 32, 64, 128, 0]))
    links = [[{i, j} != {1, 3} for j in range(6)] for i in range(6)]
    copies, actual = _render(counts, 512, flags=7 << 13, edges=links, nodes=(0, 1, 0, 1, 1, 0))
    assert copies == [-1, -1, -1, -1, 1, 0]
    assert actual.sum((0, 2)).tolist() == [256, 320, 32, 64, 256, 256]


def test_two_pairs_does_not_limit_required_matching_or_cover_up_an_overflow():
    counts = torch.diag(torch.tensor([192, 160, 144, 0, 16, 32]))
    copies, actual = _render(counts, 128, flags=7 << 13)
    assert copies == [-1, -1, -1, 0, 1, 2]
    assert actual.sum((0, 2)).max() <= 128
    impossible = torch.diag(torch.tensor([576, 513, 448, 256, 64, 0]))
    inaccessible = [[i != 1 and j != 1 for j in range(6)] for i in range(6)]
    copies, rejected = _render(impossible, 512, flags=7 << 13, edges=inaccessible)
    assert sum(k >= 0 for k in copies) == 1
    assert rejected.sum((0, 2)).max() == 513
