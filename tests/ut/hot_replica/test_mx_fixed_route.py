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


def test_live_receive_limit_tracks_variable_lengths_and_uses_ceiling():
    """One executor, two unequal sources. Both peaks fit the static reservation."""
    spec = SimpleNamespace(local_experts=2, ep_size=2, num_experts=4, max_receive_rows=341)
    route = MXDeviceReplicaRoute(spec, (0, 0), "cpu", receive_percent=133)
    for peak in (129, 153, 129):
        # ceil(193 * 133 / 200) = 129. Only the second call must split expert 0.
        counts = torch.tensor([[53, 9, 20, 0], [peak - 75, 13, 0, 173 - peak]], dtype=torch.int32)
        wire = torch.zeros(2, 7, dtype=torch.int32)
        wire[:, 1] = counts.sum(1)
        wire[:, 3:] = counts
        ids = torch.arange(4).repeat_interleave(counts[0]).int()
        result, _, copies = route.prepare(wire, ids, torch.arange(ids.numel()).int(), 0)
        assert copies.flatten().tolist() == [-1, -1 if peak == 129 else 0]
        loads = result[:, 3:].view(2, 2, 3).sum((0, 2))
        assert loads.sum() == 193 and loads.max() <= 129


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


@pytest.fixture
def multi_owner(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner")
    flags = replica_share_mask()
    assert flags == (1 << 30) | (7 << 13)
    return flags


@pytest.mark.parametrize("cap", [192, 512])
def test_joint_tied_owners_keep_complete_groups_on_multiple_nodes(multi_owner, cap):
    counts = torch.zeros((8, 24), dtype=torch.int32)
    counts[0, :3] = counts[0, 12:15] = torch.tensor([96, 65, 64])
    counts[4, :2] = counts[4, 12:14] = torch.tensor([96, 127])
    copies, wire = _render(counts, cap, flags=multi_owner, nodes=(0,) * 4 + (1,) * 4)
    assert copies == [-1, 0, 1, -1, -1, 12, 13, -1]
    assert wire.sum((0, 2)).max() == 192
    for owner in (0, 4):
        assert wire[:, owner, :3].sum(0).tolist() == [0, 64, 64]
        assert wire[[0, 4], owner + 2, -1].tolist() == [1, 127]


@pytest.mark.parametrize("spare,expected", [(0, 0), (1, 64)])
@pytest.mark.parametrize("cap", [192, 512])
def test_whole_tiebreak_preserves_optimal_peak_across_disjoint_owners(monkeypatch, multi_owner, spare, expected, cap):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    counts = torch.zeros((8, 24), dtype=torch.int32)
    counts[0, :3] = counts[0, 12:15] = torch.tensor([192, 65, 64])
    counts[4, 1] = counts[4, 13] = 127
    counts[1, [6, 9, 18, 21]] = spare
    nodes = (0,) * 4 + (1,) * 4
    old, before = _render(counts, cap, flags=multi_owner, nodes=nodes)
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_whole")
    assert replica_share_mask() == multi_owner | (1 << 12)
    copies, after = _render(counts, cap, flags=replica_share_mask(), nodes=nodes)
    assert copies == old == [-1, 0, 1, -1, -1, 12, 13, -1]
    assert before.sum((0, 2)).max() == after.sum((0, 2)).max() == 192
    for owner in (0, 4):
        assert before[:, owner, 1].sum() == 64
        assert after[:, owner, 1].sum() == expected
        assert after[[0, 4], owner + 2, -1].tolist() == [65 - expected, 127]


def test_optional_budget_cannot_block_mandatory_capacity_repair(multi_owner):
    counts = torch.zeros((6, 36), dtype=torch.int32)
    counts[0, :6] = 64
    copies, wire = _render(counts, 64, flags=multi_owner)
    assert copies == [-1, 0, 1, 2, 3, 4]
    assert wire.sum((0, 2)).tolist() == [64] * 6


def test_retry_sparse_assignment_after_consuming_constrained_guest(multi_owner):
    counts = torch.diag(torch.tensor([192, 160, 0, 0]))
    edges = [[False, False, True, True], [False, False, True, False],
             [True, True, False, False], [True, False, False, False]]
    copies, wire = _render(counts, 128, flags=multi_owner, edges=edges)
    assert copies == [-1, -1, 1, 0]
    assert wire.sum((0, 2)).max() <= 128
    edges[0][3] = edges[3][0] = False
    _, rejected = _render(counts, 128, flags=multi_owner, edges=edges)
    assert rejected.sum((0, 2)).max() > 128


def test_optional_incomplete_tied_prefix_is_discarded(multi_owner):
    counts = torch.diag(torch.tensor([256, 256, 0, 0]))
    copies, wire = _render(counts, 256, nodes=(0, 1, 0, 0), flags=multi_owner)
    assert copies == [-1] * 4
    assert wire[:, :, 0].tolist() == counts.tolist()


def test_mapped_policy_extends_only_verified_edges_and_preserves_local_ties(monkeypatch, multi_owner):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_mapped")
    mapped = replica_share_mask()
    assert mapped == multi_owner | (1 << 12) | (1 << 20)
    nodes = (0, 0, 1, 1)
    counts = torch.diag(torch.tensor([0, 0, 256, 128]))
    _, local = _render(counts, 128, flags=multi_owner, nodes=nodes)
    assert local.sum((0, 2)).max() > 128
    access = [[i == j for j in range(4)] for i in range(4)]
    _, isolated = _render(counts, 128, flags=mapped, nodes=nodes, edges=access)
    assert isolated.sum((0, 2)).max() > 128
    access[1][2] = access[2][1] = True
    copies, valid = _render(counts, 128, flags=mapped, nodes=nodes, edges=access)
    assert copies == [-1, 2, -1, -1]
    assert valid.sum((0, 2)).tolist() == [0, 128, 128, 128]
    counts[3, 3] = 0
    copies, _ = _render(counts, 128, flags=mapped, nodes=nodes)
    assert copies == [-1, -1, -1, 2]


def test_mapped_retry_rematches_constrained_guest_across_hosts(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_mapped")
    counts = torch.diag(torch.tensor([192, 160, 0, 0]))
    access = [[False, False, True, True], [False, False, True, False],
              [True, True, False, False], [True, False, False, False]]
    copies, physical = _render(counts, 128, nodes=(0, 0, 1, 1), flags=replica_share_mask(), edges=access)
    assert copies == [-1, -1, 1, 0]
    assert physical.sum((0, 2)).max() <= 128


@pytest.mark.parametrize("last", [1, 2])
def test_two_guest_cuts_within_one_source_are_ordered_by_row_not_rank(monkeypatch, last):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_split")
    nodes = tuple(0 if i in (0, last) else 1 for i in range(4))
    counts = torch.zeros((4, 4), dtype=torch.int32)
    counts[:, 0] = torch.tensor([0, 115, 146, 116])
    counts[3, 3] = 128
    flags = replica_share_mask()
    copies, layout = _render(counts, 128, nodes=nodes, flags=flags)
    assert copies == [-1, 0, 0, -1]
    assert layout[:, 0, 0].tolist() == [0, 115, 13, 0]
    assert layout[:, 3 - last, 1].tolist() == [0, 0, 128, 0]
    assert layout[:, last, 1].tolist() == [0, 0, 5, 116]
    spec = SimpleNamespace(local_experts=1, ep_size=4, num_experts=4, max_receive_rows=128)
    plan = MXDeviceReplicaRoute(spec, nodes, "cpu")
    header = torch.stack((torch.zeros(4, dtype=torch.int32), counts.sum(1).int(), torch.full((4,), flags)), dim=1)
    inverse = torch.arange(145, -1, -1, dtype=torch.int32)
    _, slots, _ = plan.prepare(torch.cat((header, counts), 1), torch.zeros_like(inverse), inverse, 2)
    assert slots.tolist() == [2 * last + 1] * 5 + [2 * (3 - last) + 1] * 128 + [0] * 13


def test_split_guests_honor_access_and_cannot_create_a_third_cut(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_split")
    counts = torch.diag(torch.tensor([384, 0, 0, 0], dtype=torch.int32))
    flags = replica_share_mask()
    copies, slots = _render(counts, 128, flags=flags)
    assert copies == [-1, 0, 0, -1] and slots.sum((0, 2)).tolist() == [128, 128, 128, 0]
    edges = [[{i, j} == {0, 1} for j in range(4)] for i in range(4)]
    _, blocked = _render(counts, 128, flags=flags, edges=edges)
    assert blocked.sum((0, 2)).max() > 128
    counts[0, 0] += 1
    _, impossible = _render(counts, 128, flags=flags)
    assert impossible.sum((0, 2)).max() > 128


@pytest.mark.parametrize("policy,grad,edges", [
    ("multi_owner_elastic", 0, 2), ("multi_owner_elastic", 1, 2),
    ("multi_owner_phase", 0, 2), ("multi_owner_phase", 1, 1),
])
def test_live_target_decouples_storage_from_training_transfers(monkeypatch, policy, grad, edges):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", policy)
    counts = torch.diag(torch.tensor([350, 250, 150, 50], dtype=torch.int32))
    flags = replica_share_mask() | grad
    copies, layout = _render(counts, 512, flags=flags)
    assert sum(e >= 0 for e in copies) == edges
    assert int(layout.sum((0, 2)).max()) == (250 if edges == 1 else 208)
    other, large = _render(counts, 2048, flags=flags)
    assert other == copies and torch.equal(layout, large)


@pytest.mark.parametrize("policy", ["multi_owner_elastic", "multi_owner_phase"])
def test_live_target_undoes_both_cuts_and_never_relaxes_storage(monkeypatch, policy):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", policy)
    counts = torch.zeros((8, 8), dtype=torch.int32)
    flags = replica_share_mask() | 1
    empty, slots = _render(counts, 192, flags=flags)
    assert empty == [-1] * 8 and not slots.any()
    # A target of 128 allows 384 rows across the owner and both guests.
    # Retry with the physical bound only after undoing both transfers.
    counts[:, 0] = 64
    copies, layout = _render(counts, 192, flags=flags)
    assert copies == [-1, 0, 0, -1, -1, -1, -1, -1]
    assert layout.sum((0, 2)).tolist() == [192, 192, 128, 0, 0, 0, 0, 0]
    _, overflow = _render(counts, 128, flags=flags)
    assert int(overflow.sum((0, 2)).max()) > 128


@pytest.mark.parametrize("grad", [0, 1])
def test_one_expert_headroom_distinguishes_forward_from_training(monkeypatch, grad):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    # Four home experts per rank, 2x mean storage. One expert of headroom
    # gives a target of 21 groups, below the usual 26-group elastic bound.
    counts = torch.zeros((4, 16), dtype=torch.int32)
    counts[0] = torch.tensor([2, 3, 2, 1, 6, 3, 2, 3, 4, 0, 1, 3, 23, 6, 1, 7]) * 64
    for policy in ("multi_owner_fill", "multi_owner_forward"):
        monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", policy)
        _, layout = _render(counts, 2112, flags=replica_share_mask() | grad)
        relax = grad and policy == "multi_owner_forward"
        expected = [1408, 896, 960, 1024] if relax else [1344, 896, 1024, 1024]
        assert layout.sum((0, 2)).tolist() == expected


def test_tight_placement_retries_at_elastic_bound_before_physical_capacity(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    counts = torch.zeros((4, 16), dtype=torch.int32)
    counts[0] = torch.tensor([19, 12, 19, 23, 1, 2, 7, 2, 19, 12, 12, 19, 1, 1, 0, 2]) * 64
    for policy in ("multi_owner_fill", "multi_owner_forward", "multi_owner_elastic"):
        monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", policy)
        _, layout = _render(counts, 8192, flags=replica_share_mask())
        assert layout.sum((0, 2)).tolist() == [3200, 1984, 2752, 1728]


@pytest.mark.parametrize("grad", [0, 1])
def test_guest_window_keeps_two_ordered_cuts_and_a_short_final_slot(monkeypatch, grad):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    counts = torch.zeros((4, 16), dtype=torch.int32)
    counts[0] = torch.tensor([4995, 64, 64, 128, 64, 64, 0, 0, 64, 64, 64, 0, 1024, 256, 576, 256])
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_window")
    cp, layout = _render(counts, 4096, flags=replica_share_mask() | grad)
    assert cp == [-1, 0, 0, 3]
    assert layout.sum(0)[:, -1].tolist() == [0, 1411, 1472, 128]
    assert layout.sum((0, 2)).max() <= 2432


def test_guest_window_retries_at_same_rank_limit(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    counts = torch.zeros((4, 16), dtype=torch.int32)
    counts[0] = torch.tensor([3139, 64, 64, 128, 64, 64, 0, 0, 64, 64, 64, 0, 640, 1024, 960, 192])
    # Two small suffixes taken by the first owner leave no guest for the
    # second. Undo both, then recover the one-cut placement at the same limit.
    for policy in ("multi_owner_window", "multi_owner_fill"):
        monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", policy)
        cp, layout = _render(counts, 4096, flags=replica_share_mask())
        assert cp == [-1, 0, 13, -1]
        assert layout.sum(0)[:, -1].tolist() == [0, 1603, 1024, 0]
        assert layout.sum((0, 2)).max() <= 2048


def test_guest_window_relaxes_for_one_extreme_expert():
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _multi_owner_plan

    rows = 101 * 64 + 3
    edges = _multi_owner_plan([rows, 0, 0], (0, 0, 0), (), [rows, 0, 0], 1, 38 * 64,
                              split=True, mapped=True, slot_target=20 * 64)
    assert len(edges) == 2
    first, second = (e[2] for e in edges)
    assert first % 64 == second % 64 == 0
    assert max(rows - first, first - second, second) <= 38 * 64


@pytest.mark.parametrize("share", ["multi_owner_split", "multi_owner_elastic", "multi_owner_phase",
                                   "multi_owner_fill", "multi_owner_forward", "multi_owner_window"])
def test_logical_order_wire_bit_keeps_both_guest_cuts(monkeypatch, share):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import logical_source, replica_share_mask

    key = "HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE"
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", share)
    monkeypatch.delenv(key, raising=False)
    physical = replica_share_mask()
    monkeypatch.setenv(key, "1")
    logical = replica_share_mask()
    assert logical == physical | (64 << 20)
    assert not logical_source(physical) and logical_source(logical | 1)
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "two_pairs")
    assert replica_share_mask() == 7 << 13
    assert not logical_source(replica_share_mask() | (64 << 20))


def test_logical_device_route_keeps_map_private(monkeypatch):
    from hyper_multicore.torch import ops
    planner = MXDeviceReplicaRoute.__new__(MXDeviceReplicaRoute)
    planner.slots = 1
    planner.native_inputs = ("nodes", "edges", 253952, 4096, 8)
    planner.cap = 65536
    planner.receive_percent = 200
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_fill")

    def render(*args):
        assert args == ("payload", "nodes", "edges", 31, 253952, 65536, 4096, 8, 5120, 200)
        return "wire", "copies", "offsets", "sizes"

    monkeypatch.setattr(ops, "logical_replica_route", render)
    assert planner.prepare_logical("payload", 31, 5120) == ("wire", "copies", "offsets", "sizes")


@pytest.mark.parametrize('ep', [3, 8, 16, 48])
def test_home_prefix_layout_preserves_size_views_and_scale_units(monkeypatch, ep):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        home_prefix, replica_share_mask, spread_sources,
    )
    from hyper_multicore.modules.mega_moe.route import _unpack_route_offsets
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    monkeypatch.setenv(key, "multi_owner_prefix_spread_bands")
    mask = replica_share_mask()
    assert home_prefix(mask) and spread_sources(mask)
    monkeypatch.setenv(key, "multi_owner_search")
    assert not home_prefix(replica_share_mask() | (15 << 16))
    spec = SimpleNamespace(ep_size=ep, num_experts=7 * ep, local_experts=7, hidden_size=5120, dispatch_mode="push")
    n = ep * 8
    stride = (n + 31) // 32 * 32
    width = stride + 16 * ep
    sizes = torch.arange(2 * (width + stride), dtype=torch.int32)
    offsets = torch.arange(2 * (4 * stride + 7))
    result = _unpack_route_offsets(offsets, sizes, spec, 65536, guest_bands=True, home_prefix=True)
    for unit, view in enumerate((result, result.for_kernel(5120))):
        start = unit * (width + stride)
        assert torch.equal(view.dispatch_size, sizes[start:start + n])
        assert torch.equal(view.dispatch_payload(), sizes[start:start + width])
        assert view.dispatch_payload().data_ptr() == sizes[start:].data_ptr()
        assert torch.equal(view.combine_size, sizes[start + width:start + width + n])
    packet = result.for_kernel(5280)
    assert torch.equal(packet.dispatch_size, sizes[:n] * 5280)
    assert torch.equal(packet.dispatch_payload()[stride:], sizes[stride:width])


def test_banded_layout_is_distinct_from_parallel_price(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        guest_bands, local_empty_dispatch, replica_share_mask,
    )
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv(key, "multi_owner_bands")
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", raising=False)
    with pytest.raises(ValueError, match="logical"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    a = replica_share_mask()
    monkeypatch.setenv(key, "multi_owner_sparse_bands")
    b = replica_share_mask()
    monkeypatch.setenv(key, "multi_owner_search")
    c = replica_share_mask() | (1 << 16)
    assert guest_bands(a) and guest_bands(b) and not guest_bands(c)
    assert not local_empty_dispatch(a) and local_empty_dispatch(b)


@pytest.mark.parametrize("bands", [False, True])
def test_spread_layout_is_disjoint_from_parallel_search(monkeypatch, bands):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        guest_bands, replica_share_mask, spread_sources,
    )
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv(key, "multi_owner_spread_bands" if bands else "multi_owner_spread")
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", raising=False)
    with pytest.raises(ValueError, match="logical"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    mask = replica_share_mask()
    assert spread_sources(mask) and guest_bands(mask) == bands
    monkeypatch.setenv(key, "multi_owner_fill")
    assert mask == replica_share_mask() | ((2 + int(bands)) << 16)
    monkeypatch.setenv(key, "multi_owner_search")
    for value in range(16):
        search = replica_share_mask() | (value << 16)
        assert not spread_sources(search) and not guest_bands(search)


@pytest.mark.parametrize("local,remote,allowed,expected", [
    (128, 128, True, 2), (127, 128, True, 2), (128, 129, True, 1), (127, 128, False, 1),
])
def test_domain_uses_only_reachable_peers_in_the_coldest_k64_bucket(monkeypatch, local, remote, allowed, expected):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        _cpu_replica_plan, guest_bands, replica_share_mask, spread_sources,
    )
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv(key, "multi_owner_domain_spread_bands")
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", raising=False)
    with pytest.raises(ValueError, match="logical"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    flag = replica_share_mask()
    assert guest_bands(flag) and spread_sources(flag)
    rows = torch.tensor([[256, local, remote, 192]])
    access = [[i != j for j in range(4)] for i in range(4)]
    access[0][2] = access[2][0] = allowed
    nodes = (0, 0, 1, 1)
    for phase in (0, 1):
        copies, keep = _cpu_replica_plan(rows, nodes, access, 1, 384, flag | phase)
        assert copies[expected].item() == 0 and keep[expected].item() == 192
        assert copies.tolist().count(-1) == 3
    monkeypatch.setenv(key, "multi_owner_spread_bands")
    assert _cpu_replica_plan(rows, nodes, access, 1, 384, replica_share_mask())[0][1].item() == 0
    # The parallel planner uses all four bits for a cost and cannot opt into this policy.
    monkeypatch.setenv(key, "multi_owner_search")
    search = replica_share_mask() | (11 << 16)
    assert not guest_bands(search) and not spread_sources(search)


def test_balanced_links_keep_the_ordered_layout_separate_from_search_prices(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        guest_bands, home_prefix, replica_share_mask, spread_sources,
    )
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv(key, "multi_owner_link_balance")
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", raising=False)
    with pytest.raises(ValueError, match="logical"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    mask = replica_share_mask()
    assert (mask >> 16) & 15 == 13
    assert guest_bands(mask) and spread_sources(mask) and home_prefix(mask)
    monkeypatch.setenv(key, "multi_owner_prefix_spread_bands")
    assert mask ^ replica_share_mask() == 2 << 16
    monkeypatch.setenv(key, "multi_owner_search")
    search = replica_share_mask() | (13 << 16)
    assert not guest_bands(search) and not spread_sources(search) and not home_prefix(search)


@pytest.mark.parametrize("missing,expected", [(None, [1, 6, 7, 2, 3]), (2, [1, 6, 7, 3, 4]), (7, [1, 6, 8, 2, 3])])
def test_balanced_links_tie_follows_previous_reachable_tier(missing, expected):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _multi_owner_plan

    nodes = [21] * 6 + [8] * 6
    access = [[i != j and j != missing for j in range(12)] for i in range(12)]
    edges = _multi_owner_plan([128] * 6 + [0] * 66, nodes, access, [768] + [0] * 11,
                              6, 128, mapped=True, split=True, links="balanced")
    assert edges == [(g, idx, 0) for idx, g in enumerate(expected)]


def test_balanced_links_count_owners_independently_across_tied_peaks():
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _multi_owner_plan

    nodes = (0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 2, 2)
    edges = _multi_owner_plan([64] * 8 + [0] * 48, nodes, (), [256, 256] + [0] * 12,
                              4, 64, mapped=True, split=True, links="balanced")
    assert edges == [(2, 0, 0), (3, 4, 0), (4, 1, 0), (5, 5, 0), (7, 2, 0), (6, 6, 0)]


def test_home_prefix_recenter_preserves_peers_and_rebalances_two_cuts(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        _cpu_replica_plan, guest_bands, home_prefix, replica_share_mask, spread_sources,
    )
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv(key, "multi_owner_prefix_recenter_bands")
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", raising=False)
    with pytest.raises(ValueError, match="logical"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    mask = replica_share_mask()
    assert (mask >> 16) & 15 == 9
    assert guest_bands(mask) and spread_sources(mask) and home_prefix(mask)
    counts = torch.tensor([[1409, 192, 128, 64, 32, 24, 32, 32]], dtype=torch.int32)
    args = (counts, (0, 0, 0, 0), (), 2, 1024)
    monkeypatch.setenv(key, "multi_owner_prefix_spread_bands")
    orig = replica_share_mask()
    for phase in (0, 1):
        peers, before = _cpu_replica_plan(*args, orig | phase)
        target, after = _cpu_replica_plan(*args, mask | phase)
        assert peers.flatten().tolist() == [-1, -1, 0, 0] and torch.equal(target, peers)
        assert before.flatten().tolist()[2:] == [704, 320]
        assert after.flatten().tolist()[2:] == [896, 384]
    monkeypatch.setenv(key, "multi_owner_search")
    price = replica_share_mask() | (9 << 16)
    assert not guest_bands(price) and not spread_sources(price) and not home_prefix(price)


@pytest.mark.parametrize("selector,name,reference", [
    (8, "multi_owner_local_sources", "multi_owner_prefix_spread_bands"),
    (10, "multi_owner_local_recenter", "multi_owner_prefix_recenter_bands"),
])
def test_node_local_sources_keep_negotiated_sizes(monkeypatch, selector, name, reference):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        _cpu_replica_plan, _local_sources, guest_bands, home_prefix, replica_share_mask, spread_sources,
    )
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv(key, name)
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", raising=False)
    with pytest.raises(ValueError, match="logical"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    mask = replica_share_mask()
    monkeypatch.setenv(key, reference)
    before = replica_share_mask()
    assert mask != before and (mask >> 16) & 15 == selector
    assert _local_sources(mask) and not _local_sources(before)
    assert guest_bands(mask) and home_prefix(mask) and spread_sources(mask)
    counts = torch.tensor([[1409, 192, 128, 64, 32, 24, 32, 32]], dtype=torch.int32)
    args = (counts, (9, 2, 5, 2), (), 2, 1024)
    for phase in (0, 1):
        original = _cpu_replica_plan(*args, before | phase)
        current = _cpu_replica_plan(*args, mask | phase)
        assert all(torch.equal(a, b) for a, b in zip(original, current, strict=True))
    monkeypatch.setenv(key, "multi_owner_search")
    price = replica_share_mask() | (selector << 16)
    assert not _local_sources(price) and not guest_bands(price) and not home_prefix(price)


@pytest.mark.parametrize("suffix", ["", "_bands", "_spread", "_spread_bands"])
def test_recenter_keeps_the_ordered_route_mask(monkeypatch, suffix):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        guest_bands, replica_share_mask, spread_sources,
    )
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv(key, "multi_owner_recenter" + suffix)
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", raising=False)
    with pytest.raises(ValueError, match="logical"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    mask = replica_share_mask()
    assert guest_bands(mask) == ("bands" in suffix)
    assert spread_sources(mask) == ("spread" in suffix)
    monkeypatch.setenv(key, "multi_owner" + (suffix or "_fill"))
    assert mask == replica_share_mask() | (4 << 16)


@pytest.mark.parametrize("tail", [0, 1, 63])
def test_recenter_minimizes_peak_with_two_guests_and_another_expert(tail):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _recenter_cuts

    n = 512 + tail
    totals = [n, 256, 1, 72, 21, 1, 16, 16]
    base = [sum(totals[i:i + 2]) for i in range(0, 8, 2)]
    original = [(2, 0, 192), (3, 1, 128), (1, 0, 64)]

    def score(a, b, c):
        slots = [(b, c), (1, 72, a - b), (21, 1, n - a), (16, 16, 256 - c)]
        return max(map(sum, slots)), max(sum(s) + max(s) for s in slots)

    cap, _ = score(192, 64, 128)
    best = min(cost for a in range(64, n, 64) for b in range(0, a, 64) for c in range(0, 256, 64)
               for rows, cost in [score(a, b, c)] if rows <= cap)
    updated = _recenter_cuts(totals, base, 2, original)
    assert [(g, e) for g, e, _ in updated] == [(2, 0), (1, 0), (3, 1)]
    a, b, c = (k for _, _, k in updated)
    assert 0 <= b < a < n and 0 <= c < 256 and not (a % 64 or b % 64 or c % 64)
    peak, cost = score(a, b, c)
    assert peak <= cap and cost == best


def test_local_empty_dispatch_is_in_the_logical_wire(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        local_empty_dispatch, replica_share_mask,
    )
    key = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    monkeypatch.setenv(key, "multi_owner_sparse")
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "0")
    with pytest.raises(ValueError, match="logical source order"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    mode = replica_share_mask()
    monkeypatch.setenv(key, "multi_owner_fill")
    assert mode == replica_share_mask() | (1 << 29)
    assert local_empty_dispatch(mode) and not local_empty_dispatch(replica_share_mask())


def test_search_requires_logical_wire_and_uses_matching_operator(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        logical_source, phase_invariant_source, replica_share_mask,
    )
    from hyper_multicore.torch import ops

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_search")
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", raising=False)
    with pytest.raises(ValueError, match="logical source order"):
        replica_share_mask()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    mask = replica_share_mask()
    assert logical_source(mask) and phase_invariant_source(mask | 1)
    planner = object.__new__(MXDeviceReplicaRoute)
    planner.slots = 1
    planner.native_inputs = "nodes", "edges", 253952, 4096, 8
    planner.cap = 65536
    planner.receive_percent = 200
    monkeypatch.setattr(ops, "logical_replica_route", lambda *args, search=False: search)
    assert planner.prepare_logical("payload", 31, 5120)
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_fill")
    assert mask == replica_share_mask() | (256 << 20)
    assert not planner.prepare_logical("payload", 31, 5120)


@pytest.mark.parametrize("grad", [0, 1])
def test_parallel_search_reduces_load_with_two_cuts_and_another_expert(monkeypatch, grad):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import replica_share_mask

    totals = torch.tensor([1587, 132, 69, 582, 3, 130, 389, 69, 325, 196, 65, 259, 258, 448, 132, 256])
    counts = torch.stack([totals // 3, totals - totals // 3, totals * 0, totals * 0]).int()
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_fill")
    _, original = _render(counts, 4096, flags=replica_share_mask() | grad)
    assert original.sum((0, 2)).max() == 1474
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_search")
    copies, layout = _render(counts, 4096, flags=replica_share_mask() | grad)
    assert copies == [-1, 0, 0, 3]
    assert layout.sum((0, 2)).tolist() == [1225, 1218, 1229, 1228]
    assert layout.sum(0)[:, -1].tolist() == [0, 627, 384, 134]
    assert layout.sum(0)[0].tolist() == [576, 132, 69, 448, 0]
    assert torch.equal(layout.sum((1, 2)), counts.sum(1))
    # Sparse edges cannot be invented when no other assignment fits.
    edges = [[int(i == 0 and j == 1) for j in range(4)] for i in range(4)]
    copy, sparse = _render(counts, 1228, edges=edges, flags=replica_share_mask() | grad)
    assert copy[2:] == [-1, -1] and sparse.sum((0, 2)).max() > 1228


@pytest.mark.parametrize("peers", [16, 32, 48, 64])
def test_parallel_search_preserves_balanced_and_does_not_worsen_feasible_plan(monkeypatch, peers):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _cpu_replica_plan, replica_share_mask

    nodes = tuple(i // 8 for i in range(peers))
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    gen = torch.Generator().manual_seed(710 + peers)
    for mode in ("empty", "balanced", "tied", "uneven"):
        counts = torch.full((peers, peers * 6), 0 if mode == "empty" else 64, dtype=torch.int32)
        if mode == "tied":
            counts[:, [0, 6]] += 660
        if mode == "uneven":
            counts = torch.randint(0, 128, counts.shape, generator=gen, dtype=torch.int32)
            counts[:, :3] *= 5

        def score(policy):
            monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", policy)
            copies, keep = _cpu_replica_plan(counts, nodes, (), 6, 65536, replica_share_mask())
            total = counts.sum(0).tolist()
            loads = counts.view(peers, peers, 6).sum((0, 2)).tolist()
            for cut, guest, expert in sorted(zip(keep.tolist(), range(peers), copies.tolist()), reverse=True):
                if expert < 0:
                    continue
                assert 0 <= cut < total[expert] and cut % 64 == 0
                assert copies[expert // 6] == -1 and expert // 6 != guest
                rows = total[expert] - cut
                loads[guest] += rows
                loads[expert // 6] -= rows
                total[expert] = cut
            assert min(loads) >= 0 and max(loads) <= 65536 and sum(loads) == counts.sum()
            return max(loads), (copies >= 0).sum().item()

        winner = score("multi_owner_search")
        assert winner <= score("multi_owner_fill")
        assert (winner[1] == 0) == (mode in ("empty", "balanced"))


@pytest.mark.parametrize("peers,intermediate,units", [(8, 1792, 14), (32, 1792, 3), (48, 1792, 2),
                                                       (128, 128, 1), (8, 8192, 15)])
def test_volume_policy_encodes_only_an_agreed_search_price(monkeypatch, peers, intermediate, units):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import phase_invariant_source, replica_share_mask

    spec = SimpleNamespace(ep_size=peers, intermediate_size=intermediate)
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_search")
    search = replica_share_mask(spec)
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_volume")
    with pytest.raises(ValueError, match="EP size"):
        replica_share_mask()
    assert replica_share_mask(spec) == search | (units << 16)
    assert phase_invariant_source(replica_share_mask(spec) | 1)
    monkeypatch.delenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE")
    with pytest.raises(ValueError, match="logical source order"):
        replica_share_mask(spec)


@pytest.mark.parametrize("excess,bound,expected", [
    (384, 65536, 0), (896, 65536, 0), (960, 65536, 1), (384, 32768, 1),
])
def test_volume_compares_empty_and_partial_at_the_real_receive_limit(monkeypatch, excess, bound, expected):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _cpu_replica_plan, replica_share_mask

    spec = SimpleNamespace(ep_size=8, intermediate_size=1792)
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_volume")
    counts = torch.tensor([1024, 1024, 512, 512, 512, 512], dtype=torch.int32).repeat(8, 8)
    counts[:, 0] += excess // 8
    counts[:, 6] -= excess // 8
    for grad in (0, 1):
        copies, keep = _cpu_replica_plan(counts, (0,) * 8, (), 6, bound, replica_share_mask(spec) | grad)
        assert (copies >= 0).sum() == expected
        if expected:
            assert copies[1] == 0 and keep[1] == 8192
        else:
            assert copies.tolist() == [-1] * 8
            assert (keep == torch.iinfo(torch.int32).max).all()


def test_exchange_keeps_both_cuts_and_requires_two_reachable_endpoints(monkeypatch):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        _cpu_replica_plan, _local_sources, guest_bands, home_prefix, replica_share_mask, spread_sources,
    )

    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_REPLICA_SHARE", "multi_owner_exchange")
    monkeypatch.setenv("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE", "1")
    flags = replica_share_mask()
    assert (flags >> 16) & 15 == 12
    assert _local_sources(flags) and guest_bands(flags) and home_prefix(flags) and spread_sources(flags)
    counts = torch.tensor([[900, 32, 900, 32]], dtype=torch.int32)
    for phase in (0, 1):
        for blocked in (None, (0, 3), (2, 1)):
            access = [[(src, dst) != blocked for dst in range(4)] for src in range(4)]
            assignments, kept = _cpu_replica_plan(counts, (11, 11, 7, 7), access, 1, 900, flags | phase)
            assert assignments.tolist() == ([-1, 0, -1, 2] if blocked else [-1, 2, -1, 0])
            assert kept[[1, 3]].tolist() == [448, 448]


@pytest.mark.parametrize("totals, home, edges, nodes", [
    # A local pair stays in place if swapping increases peak rows.
    ([320, 8, 256, 72], 1, [(1, 0, 128), (3, 2, 128)], (1, 1, 2, 2)),
    # Peak would still be 192, but peak plus longest would rise from 288 to 320.
    ([192, 0, 0, 0, 128, 0, 64, 0, 96, 96], 2, [(1, 0, 64), (3, 4, 64)], (1, 1, 2, 2, 3)),
    # Moving guest 1 past guest 2 would exchange the order of FP32 additions.
    ([384, 0, 0, 256, 0], 1, [(1, 0, 256), (2, 0, 128), (4, 3, 128)], (1, 1, 2, 2, 2)),
    # No owner should become a guest, even on an empty table.
    ([64, 32], 1, [], (1, 2)),
])
def test_exchange_preserves_both_bounds_and_peer_order(totals, home, edges, nodes):
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import _exchange_guests

    assert _exchange_guests(totals, home, edges, nodes, ()) == edges


@pytest.mark.parametrize("length, prefixed", [(4096, True), (8192, False)])
def test_public_bounded_policy_and_repair_operator(monkeypatch, length, prefixed):
    """The public configuration alone selects multi-owner planning and the matching layout."""
    from types import SimpleNamespace
    from hyper_multicore.modules.mega_moe.hot_replica.mx_fixed_route import (
        guest_bands, home_prefix, logical_source, replica_share_mask, spread_sources,
    )
    from hyper_multicore.torch import ops

    share = "HYPER_MULTICORE_A5_MX_REPLICA_SHARE"
    logical = "HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE"
    monkeypatch.delenv(share, raising=False)
    monkeypatch.delenv(logical, raising=False)
    spec = SimpleNamespace(device_replica_planner=True, transport_engine="udma", dispatch_split=4096,
                           local_num_tokens=length, ready_depth=0, local_experts=6, ep_size=48,
                           num_experts=288, max_receive_rows=65536)
    flags = replica_share_mask(spec)
    assert logical_source(flags)
    assert guest_bands(flags) == home_prefix(flags) == spread_sources(flags) == prefixed
    route = MXDeviceReplicaRoute(spec, (0,) * 48, "cpu", receive_percent=200, slots=2)
    route.native_inputs = ("nodes", "edges", 253952, length, 8)
    monkeypatch.setattr(ops, "capacity_replica_route", lambda *args: args)
    args = route.prepare_logical("wire", 3, 5120, bands=prefixed, spread=prefixed, prefix=prefixed)
    assert args == ("wire", "nodes", "edges", 3, 253952, 65536, length, 8, 5120, 200, 2, prefixed)
    monkeypatch.setenv(share, "multi_owner_exchange" if prefixed else "multi_owner_recenter")
    monkeypatch.setenv(logical, "1")
    assert flags == replica_share_mask()
