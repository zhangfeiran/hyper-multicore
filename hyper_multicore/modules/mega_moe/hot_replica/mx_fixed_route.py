# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan MXFP8 source suffixes without splitting a 64-row reduction group."""

import os

import torch

from hyper_multicore._device import device_ub_bytes
from hyper_multicore.torch import ops as multicore_ops
from ..route import _upload_route_tensor
from .planner.receive import receive_limit


_PREFER_WHOLE = 1 << 12
_OPTIONAL_EDGE = 1 << 13
_BALANCED = 1 << 14
_SECOND_EDGE = 1 << 15
_VOLUME_SHIFT = 16
_VOLUME_MASK = 15 << _VOLUME_SHIFT
_MULTI_OWNER = 1 << 30
_POLICY_SHIFT = 20
_MAPPED_PEERS = 1 << _POLICY_SHIFT
_SECOND_GUEST = 2 << _POLICY_SHIFT
_SOFT_TARGET = 4 << _POLICY_SHIFT
_LIMIT_TRAINING = 8 << _POLICY_SHIFT
_ONE_EXPERT = 16 << _POLICY_SHIFT
_FORWARD_ONLY = 32 << _POLICY_SHIFT
_LOGICAL_SOURCE = 64 << _POLICY_SHIFT
_SLOT_WINDOW = 128 << _POLICY_SHIFT
_PARALLEL_SEARCH = 256 << _POLICY_SHIFT
_LOCAL_EMPTY = 512 << _POLICY_SHIFT
_SPLIT_POLICIES = {
    "multi_owner_split": 0,
    "multi_owner_elastic": _SOFT_TARGET,
    "multi_owner_phase": _SOFT_TARGET | _LIMIT_TRAINING,
    "multi_owner_fill": _SOFT_TARGET | _ONE_EXPERT,
    # Without parallel search this field selects the guest layout, not a price.
    "multi_owner_bands": _SOFT_TARGET | _ONE_EXPERT | (1 << _VOLUME_SHIFT),
    "multi_owner_spread": _SOFT_TARGET | _ONE_EXPERT | (2 << _VOLUME_SHIFT),
    "multi_owner_spread_bands": _SOFT_TARGET | _ONE_EXPERT | (3 << _VOLUME_SHIFT),
    "multi_owner_domain_spread_bands": _SOFT_TARGET | _ONE_EXPERT | (11 << _VOLUME_SHIFT),
    "multi_owner_local_sources": _SOFT_TARGET | _ONE_EXPERT | (8 << _VOLUME_SHIFT),
    "multi_owner_exchange": _SOFT_TARGET | _ONE_EXPERT | (12 << _VOLUME_SHIFT),
    "multi_owner_local_recenter": _SOFT_TARGET | _ONE_EXPERT | (10 << _VOLUME_SHIFT),
    "multi_owner_prefix_recenter_bands": _SOFT_TARGET | _ONE_EXPERT | (9 << _VOLUME_SHIFT),
    "multi_owner_link_balance": _SOFT_TARGET | _ONE_EXPERT | (13 << _VOLUME_SHIFT),
    "multi_owner_prefix_spread_bands": _SOFT_TARGET | _ONE_EXPERT | (15 << _VOLUME_SHIFT),
    "multi_owner_recenter": _SOFT_TARGET | _ONE_EXPERT | (4 << _VOLUME_SHIFT),
    "multi_owner_recenter_bands": _SOFT_TARGET | _ONE_EXPERT | (5 << _VOLUME_SHIFT),
    "multi_owner_recenter_spread": _SOFT_TARGET | _ONE_EXPERT | (6 << _VOLUME_SHIFT),
    "multi_owner_recenter_spread_bands": _SOFT_TARGET | _ONE_EXPERT | (7 << _VOLUME_SHIFT),
    "multi_owner_sparse_bands": _SOFT_TARGET | _ONE_EXPERT | (1 << _VOLUME_SHIFT) | _LOCAL_EMPTY,
    "multi_owner_sparse": _SOFT_TARGET | _ONE_EXPERT | _LOCAL_EMPTY,
    "multi_owner_search": _SOFT_TARGET | _ONE_EXPERT | _PARALLEL_SEARCH,
    "multi_owner_volume": _SOFT_TARGET | _ONE_EXPERT | _PARALLEL_SEARCH,
    "multi_owner_window": _SOFT_TARGET | _ONE_EXPERT | _SLOT_WINDOW,
    "multi_owner_forward": _SOFT_TARGET | _ONE_EXPERT | _FORWARD_ONLY,
}


def _replica_volume_units(spec):
    """Price both endpoints in K64 rows, using the same F + R + B mix on replay."""
    if spec is None or spec.ep_size <= 0 or spec.intermediate_size <= 0:
        raise ValueError("MX replica volume requires a positive EP size and intermediate width")
    # Three MX weight transfers plus the FP32 return cost 3*H*I*(3*33/32 + 4).
    # A resident row has one packed Dispatch and five BF16 transfers: H*353/32.
    # This is an amortized traffic estimate, independent of token capacity.
    divisor = 64 * 353 * spec.ep_size
    units = (2 * 681 * spec.intermediate_size + divisor // 2) // divisor
    return min(15, max(1, units))


def _device_policy(spec):
    # Source-local exchange needs full Dispatch messages and a paired
    # FIFO. Other shapes retain the same multi-owner K64 search.
    prefixed = (spec.transport_engine == "udma" and spec.dispatch_split >= spec.local_num_tokens
                and not spec.ready_depth and spec.local_experts > 1)
    return "multi_owner_exchange" if prefixed else "multi_owner_recenter"


def replica_share_mask(spec=None):
    """Include the quota policy in the all-rank agreement on the count wire."""
    policy = os.environ.get("HYPER_MULTICORE_A5_MX_REPLICA_SHARE")
    builtin = policy is None and getattr(spec, "device_replica_planner", False)
    if builtin:
        policy = _device_policy(spec)
    pairs = _BALANCED | _OPTIONAL_EDGE | _SECOND_EDGE
    if policy == "multi_owner":
        return pairs | _MULTI_OWNER
    if policy == "multi_owner_whole":
        return pairs | _MULTI_OWNER | _PREFER_WHOLE
    if policy == "multi_owner_mapped":
        return pairs | _MULTI_OWNER | _PREFER_WHOLE | _MAPPED_PEERS
    if policy in _SPLIT_POLICIES:
        mask = pairs | _MULTI_OWNER | _MAPPED_PEERS | _SECOND_GUEST | _SPLIT_POLICIES[policy]
        if builtin or os.environ.get("HYPER_MULTICORE_A5_MX_LOGICAL_ROUTE") == "1":
            mask |= _LOGICAL_SOURCE
        elif mask & (_PARALLEL_SEARCH | _LOCAL_EMPTY | _VOLUME_MASK):
            raise ValueError(f"{policy} requires logical source order")
        if policy == "multi_owner_volume":
            mask |= _replica_volume_units(spec) << _VOLUME_SHIFT
        return mask
    if policy == "two_pairs":
        return pairs
    if policy == "selective":
        return _BALANCED | _OPTIONAL_EDGE
    return _BALANCED if policy == "balanced" else 0


def logical_source(mask):
    """Use logical row order only with the multi-owner policy."""
    return bool(mask & _MULTI_OWNER and mask & _LOGICAL_SOURCE)


def _local_sources(mask):
    return logical_source(mask) and not mask & _PARALLEL_SEARCH and (mask & _VOLUME_MASK) in (
        8 << _VOLUME_SHIFT, 10 << _VOLUME_SHIFT, 12 << _VOLUME_SHIFT
    )


def guest_bands(mask):
    """Match the physical layout selector in BoundedRouteValidation."""
    return _local_sources(mask) or (
        logical_source(mask) and not mask & _PARALLEL_SEARCH and bool(mask & (1 << _VOLUME_SHIFT))
    )


def _balance_links(mask):
    return guest_bands(mask) and (mask & _VOLUME_MASK) == 13 << _VOLUME_SHIFT


def _prefix_recenter(mask):
    return guest_bands(mask) and (mask & _VOLUME_MASK) in (
        9 << _VOLUME_SHIFT, 10 << _VOLUME_SHIFT, 12 << _VOLUME_SHIFT
    )


def home_prefix(mask):
    """All ordered home layouts use the same physical descriptor."""
    return _local_sources(mask) or _prefix_recenter(mask) or _balance_links(mask) or (
        guest_bands(mask) and (mask & _VOLUME_MASK) == _VOLUME_MASK
    )


def spread_sources(mask):
    """Distribute complete K64 groups from each source across the chosen receivers."""
    return home_prefix(mask) or (
        logical_source(mask) and not mask & _PARALLEL_SEARCH and bool(mask & (2 << _VOLUME_SHIFT))
    )


def local_empty_dispatch(mask):
    """Use receiver credits only on the negotiated logical multi-owner wire."""
    return logical_source(mask) and bool(mask & _LOCAL_EMPTY)


def phase_invariant_source(mask):
    """Return whether identical checkpoint inputs also imply identical physical rows."""
    return logical_source(mask) and not mask & (_LIMIT_TRAINING | _FORWARD_ONLY)


class MXFixedReplicaRoute:
    """Use one fixed guest slot per rank and keep complete reduction groups at home."""

    def __init__(self, copies, spec, device):
        self.copies_by_rank = tuple((expert,) for expert in copies)
        self.copies = _upload_route_tensor(torch.tensor(self.copies_by_rank, dtype=torch.int32), device)
        self.home = spec.local_experts
        self.width = self.home + 1
        self.peers = spec.ep_size
        self.cap = spec.max_receive_rows
        edges = [(guest, expert) for guest, expert in enumerate(copies) if expert >= 0]
        home_slots = [expert // self.home * self.width + expert % self.home for expert in range(spec.num_experts)]
        guest_slots = home_slots.copy()
        donor_experts, donor_ranks, target_slots = [], [], []
        for guest, expert in edges:
            guest_slot = guest * self.width + self.home
            donor_experts.append(expert)
            donor_ranks.append(expert // self.home)
            target_slots.append(guest_slot)
            guest_slots[expert] = guest_slot
        size = len(edges)
        packed = _upload_route_tensor(torch.tensor(
            donor_experts + donor_ranks + target_slots + home_slots + guest_slots, dtype=torch.int64,
        ), device)
        (self.donor_experts, self.donor_ranks, self.target_slots, self.home_slots, self.guest_slots) = (
            packed.split((size, size, size, spec.num_experts, spec.num_experts))
        )

    def prepare(self, gathered, flat_ids, inverse, rank):
        """Return a complete virtual count wire and the current token assignment."""
        counts = gathered[:, 3:]
        totals = counts.sum(dim=0, dtype=torch.int32)
        loads = totals.view(self.peers, self.home).sum(dim=1, dtype=torch.int32)
        edge_counts = counts.index_select(1, self.donor_experts)
        rows = totals.index_select(0, self.donor_experts)
        excess = (loads.index_select(0, self.donor_ranks) - self.cap).clamp_min(0)
        aligned = (rows - excess).clamp_min(0).div(64, rounding_mode="floor") * 64
        keep = torch.where(excess > 0, aligned, rows)
        # Spill suffixes in source-rank order. When the edge cannot absorb a
        # donor's demand, the bounded metadata validator rejects the actual loads.
        move = torch.minimum((edge_counts.cumsum(dim=0, dtype=torch.int32) - keep).clamp_min(0), edge_counts)
        retained = counts.clone(memory_format=torch.contiguous_format)
        retained.index_copy_(1, self.donor_experts, edge_counts - move)
        layout = counts.new_zeros((self.peers, self.peers, self.width))
        layout[:, :, :self.home].copy_(retained.view(self.peers, self.peers, self.home))
        virtual_counts = layout.view(self.peers, -1)
        virtual_counts.index_copy_(1, self.target_slots, move)

        local_counts = counts[rank]
        begins = local_counts.cumsum(dim=0, dtype=torch.int32) - local_counts
        logical = flat_ids.to(torch.int64)
        occurrence = inverse - begins.index_select(0, logical)
        keep_local = retained[rank].index_select(0, logical)
        home = self.home_slots.index_select(0, logical)
        guest = self.guest_slots.index_select(0, logical)
        virtual_ids = torch.where(occurrence < keep_local, home, guest).to(torch.int32)
        return torch.cat((gathered[:, :3], virtual_counts), dim=1), virtual_ids


def _multi_owner_plan(totals, nodes, access, initial, home, cap, *, prefer_whole=False, mapped=False, split=False,
                      stop_at_limit=False, slot_target=0, links=None):
    """Keep the shortest minimum-peak prefix. Return None to retry the sparse matcher."""
    loads = initial.copy()
    received = set()
    degree = [0] * len(nodes)
    used = set()
    remaining = totals.copy()
    edges = []
    best, best_peak = None, cap + 1
    while True:
        peak = max(loads)
        if peak < best_peak:
            best, best_peak = len(edges), peak
            if stop_at_limit:
                break
        # A guest cannot forward rows. A tied set of owners can be lowered
        # jointly, so continue through equal peaks until a guest blocks progress.
        if any(loads[i] == peak for i in received):
            break
        owner = loads.index(peak)
        if peak <= cap and degree[owner] >= 4:
            break
        guests = (i for i, rows in enumerate(loads)
                  if rows < min(peak, cap) and not degree[i] and i not in received
                  and (mapped or nodes[i] == nodes[owner]) and (not access or access[owner][i]))
        if links == "remote" or (links == "balanced" and degree[owner]):
            local_first = False
            if links == "balanced":
                # First transfer uses exact rows. Thereafter compare link
                # usage only in the lowest K64 bucket, per owner.
                local = [nodes[g] == nodes[owner] for g, e, _ in edges if e // home == owner]
                delta = 2 * sum(local) - len(local)
                local_first = local[-1] if delta == 0 else delta < 0
            guest = min(guests, key=lambda i: ((loads[i] + 63) // 64, (nodes[i] == nodes[owner]) != local_first,
                                               loads[i]), default=None)
        else:
            guest = min(guests, key=lambda i: (loads[i], nodes[i] != nodes[owner]), default=None)
        if guest is None:
            break
        cold = loads[guest]
        spare = min(peak - 1, cap) - cold
        experts = range(owner * home, (owner + 1) * home)
        # A retained nonempty prefix is a multiple of 64. The final partial
        # quantization group must move in its entirety even under a hard cap.
        eligible = (e for e in experts if remaining[e] and ((remaining[e] - 1) % 64 + 1) <= spare)
        expert = max(eligible, key=remaining.__getitem__, default=None)
        if expert is None:
            break
        rows = remaining[expert]
        if slot_target:
            # Leave a shorter final slot on otherwise cold guests. An expert
            # larger than the owner target must still fit its remaining cuts.
            cuts = 1 if expert in used else 2
            unit = 64 * cuts
            required = ((max(0, rows - cap) + unit - 1) // unit) * 64 + 63
            spare = min(spare, max(slot_target, required))
        minimum = max(0, (rows - spare + 63) // 64 * 64)
        maximum = (rows - max(1, peak - cap)) // 64 * 64
        balanced = (2 * rows - peak + cold + 64) // 128 * 64
        # When one edge cannot repair the owner, move as much as fits and
        # revisit it on a subsequent pass, possibly after a different owner.
        keep = max(minimum, min(balanced, maximum))
        edges.append((guest, expert, keep))
        received.add(guest)
        # A second guest may take another suffix of the retained K64
        # prefix. Each receiving rank still has just one physical guest slot.
        remaining[expert] = keep if split and expert not in used else 0
        used.add(expert)
        degree[owner] += 1
        loads[owner] -= rows - keep
        loads[guest] += rows - keep
    if best is None:
        return None
    chosen = edges[:best]
    if prefer_whole:
        # A guest receives a single expert and cannot forward rows. It can
        # absorb the owner's remaining groups independently of every other move.
        return [(g, e, 0 if initial[g] + totals[e] <= best_peak else keep) for g, e, keep in chosen]
    return chosen


def _choose_replica_bound(totals, nodes, access, loads, home, cap, original, edge_rows=0):
    """Compare legal K64 plans by adjusted peak, then edge count, then trial order."""
    def score(edges):
        physical = loads.copy()
        remaining = totals.copy()
        for guest, expert, keep in edges:
            moved = remaining[expert] - keep
            remaining[expert] = keep
            physical[guest] += moved
            physical[expert // home] -= moved
        return max(physical) + edge_rows * len(edges), len(edges)

    # A single expert occupies at most three ranks. The two coldest possible
    # guests cannot forward their home rows, even if all peers are reachable.
    total = sum(loads)
    width = 64 * len(nodes)
    start = max((total + width - 1) // width, (max(totals) + sum(sorted(loads)[:2]) + 191) // 192)
    stride = max(1, (total + 128 * width - 1) // (128 * width))
    best = original
    for index in range(31):
        limit = (start + index * stride) * 64
        if limit > cap or not total:
            break
        plan = _multi_owner_plan(totals, nodes, access, loads, home, limit, mapped=True, split=True,
                                 stop_at_limit=bool(edge_rows))
        if plan is not None and (best is None or score(plan) < score(best)):
            best = plan
    return best


def _recenter_cuts(totals, base, home, edges):
    """Minimize max(load + longest slot) without increasing each group's peak."""
    by_owner = {}
    loads, remaining = base.copy(), totals.copy()
    largest = [max(totals[i:i + home]) for i in range(0, len(totals), home)]
    for guest, expert, keep in edges:
        owner = expert // home
        by_owner.setdefault(owner, {}).setdefault(expert, []).append(guest)
        moved = remaining[expert] - keep
        loads[owner] -= moved
        loads[guest] += moved
        remaining[expert] = keep

    def fit(owner, grouped, cap, bound):
        prefix = totals[owner * home:(owner + 1) * home]
        cuts = []
        for expert, guests in grouped.items():
            rows = totals[expert]
            for i, guest in enumerate(guests):
                slack = bound - base[guest]
                limit = min(cap - base[guest], slack - largest[guest], slack // 2)
                keep = max((rows - limit + 63) // 64, len(guests) - i - 1) * 64
                if keep >= rows:
                    return None
                cuts.append((guest, expert, keep))
                rows = keep
            prefix[expert % home] = rows
        if sum(prefix) > cap or sum(prefix) + max(prefix) > bound:
            return None
        return cuts

    adjusted = []
    for owner, grouped in by_owner.items():
        cap = max(loads[owner], max(loads[g] for guests in grouped.values() for g in guests))
        lo, hi = 0, 2 * cap
        while lo < hi:
            mid = (lo + hi) // 2
            if fit(owner, grouped, cap, mid) is None:
                lo = mid + 1
            else:
                hi = mid
        adjusted.extend(fit(owner, grouped, cap, hi))
    return adjusted


def _exchange_guests(totals, home, edges, nodes, access):
    """Exchange complete, ordered contributions after the final cut decision."""
    remaining = totals.copy()
    table = {}
    for guest, expert, keep in edges:
        table[guest] = (expert, keep, remaining[expert] - keep)
        remaining[expert] = keep
    blocks = [remaining[i:i + home] for i in range(0, len(totals), home)]

    def cost(guest, rows):
        load = sum(blocks[guest]) + rows
        return load, load + max(max(blocks[guest]), rows)

    def ordered(old, new):
        return all(k == old or (k < old) == (k < new)
                   for k, entry in table.items() if entry[0] == table[old][0])

    cap, bound = map(max, zip(*(cost(p, table[p][2] if p in table else 0) for p in range(len(nodes)))))
    for p in sorted(table):
        a, _, left = table[p]
        if nodes[a // home] != nodes[p]:
            continue
        candidates = []
        for q, (b, _, right) in table.items():
            if nodes[p] in (nodes[q], nodes[b // home]):
                continue
            if access and not (access[a // home][q] and access[b // home][p]):
                continue
            load, penalty = map(max, zip(cost(p, right), cost(q, left)))
            if load <= cap and penalty <= bound and ordered(p, q) and ordered(q, p):
                candidates.append((nodes[b // home] != nodes[q], penalty, abs(left - right), q))
        if candidates:
            q = min(candidates)[-1]
            table[p], table[q] = table[q], table[p]
    # Preserve the original order of the cuts, even when a target has two guests.
    destinations = {(e, k): p for p, (e, k, _) in table.items()}
    return [(destinations[e, k], e, k) for _, e, k in edges]


def _cpu_replica_plan(counts, nodes, access, home, cap, flags=0):
    """CPU reference for exercising the tensor renderer without an NPU runtime."""
    totals = counts.sum(0).tolist()
    loads = [sum(totals[i:i + home]) for i in range(0, len(totals), home)]
    copies = [-1] * len(nodes)
    prefixes = [torch.iinfo(torch.int32).max] * len(nodes)
    if flags & _MULTI_OWNER:
        mapped = bool(flags & _MAPPED_PEERS)
        split = bool(flags & _SECOND_GUEST)
        links = None
        if _balance_links(flags):
            links = "balanced"
        elif guest_bands(flags) and (flags & _VOLUME_MASK) == 11 << _VOLUME_SHIFT:
            links = "remote"
        # Allocation and scheduling have separate limits. A tight target can
        # fail on real skew, so roll back before retrying at physical capacity.
        goal = cap
        if flags & _SOFT_TARGET:
            divisor = 128 * len(loads)
            goal = min(cap, (3 * sum(loads) + divisor - 1) // divisor * 64)
        edges = None
        if flags & _ONE_EXPERT and not (flags & _FORWARD_ONLY and flags & 1):
            # Leave room for one mean logical expert above the per-rank mean.
            divisor = 64 * len(totals)
            fill = ((home + 1) * sum(loads) + divisor - 1) // divisor * 64
            if fill < goal and max(totals) <= 3 * fill:
                if flags & _SLOT_WINDOW and home > 1:
                    slot = ((home - 1) * sum(loads) + divisor - 1) // divisor * 64
                    edges = _multi_owner_plan(totals, nodes, access, loads, home, fill, mapped=True, split=True,
                                              slot_target=slot)
                if edges is None:
                    edges = _multi_owner_plan(totals, nodes, access, loads, home, fill, mapped=True, split=True,
                                              links=links)
                    if edges is None and links:
                        edges = _multi_owner_plan(totals, nodes, access, loads, home, fill, mapped=True, split=True)
        if edges is None:
            edges = _multi_owner_plan(totals, nodes, access, loads, home, goal,
                                      stop_at_limit=bool(flags & _LIMIT_TRAINING and flags & 1),
                                      prefer_whole=bool(flags & _PREFER_WHOLE), mapped=mapped, split=split,
                                      links=links)
        if edges is None and links:
            # An endpoint preference cannot make a previously feasible route fail.
            edges = _multi_owner_plan(totals, nodes, access, loads, home, goal, mapped=True, split=True)
        if edges is None and goal < cap:
            edges = _multi_owner_plan(totals, nodes, access, loads, home, cap, mapped=True, split=True)
        if edges is None and split:
            edges = _multi_owner_plan(totals, nodes, access, loads, home, cap, prefer_whole=True, mapped=True)
        if edges is None and mapped:
            edges = _multi_owner_plan(totals, nodes, access, loads, home, cap, prefer_whole=True)
        if flags & _PARALLEL_SEARCH:
            edge_rows = ((flags & _VOLUME_MASK) >> _VOLUME_SHIFT) * 64
            edges = _choose_replica_bound(totals, nodes, access, loads, home, cap, edges, edge_rows)
        elif edges is not None and logical_source(flags):
            if _prefix_recenter(flags) or (flags & (4 << _VOLUME_SHIFT) and not home_prefix(flags)):
                edges = _recenter_cuts(totals, loads, home, edges)
                if flags & _VOLUME_MASK == 12 << _VOLUME_SHIFT:
                    edges = _exchange_guests(totals, home, edges, nodes, access)
        if edges is None and mapped:
            # The original augmenting path remains available on the MTE graph.
            nodes = (0,) * len(nodes)
        if edges is not None:
            for guest, expert, keep in edges:
                copies[guest], prefixes[guest] = expert, keep
            return counts.new_tensor(copies), counts.new_tensor(prefixes)
    if flags & _OPTIONAL_EDGE:
        peak = max(loads)
        if 0 < peak <= cap and loads.count(peak) == 1:
            cap = peak - 1

    def candidate(owner, guest, limit=cap):
        if access and not access[owner][guest]:
            return None
        excess = loads[owner] - limit
        experts = range(owner * home, (owner + 1) * home)
        for expert in sorted(experts, key=totals.__getitem__, reverse=True):
            rows = totals[expert]
            keep = (rows - excess) // 64 * 64
            if keep >= 0 and rows - keep <= limit - loads[guest]:
                if flags & _BALANCED:
                    minimum = max(0, (rows + loads[guest] - limit + 63) // 64 * 64)
                    target = (2 * rows - loads[owner] + loads[guest] + 64) // 128 * 64
                    keep = max(minimum, min(target, keep))
                return expert, keep
        return None

    for node in dict.fromkeys(nodes):
        group = [rank for rank, label in enumerate(nodes) if label == node]
        owners = sorted((i for i in group if loads[i] > cap), key=loads.__getitem__, reverse=True)
        guests = sorted((i for i in group if loads[i] < cap), key=loads.__getitem__)
        if len(owners) > len(guests):
            continue
        choices = {i: {j: edge for j in guests if (edge := candidate(i, j)) is not None} for i in owners}
        if all(j in choices[i] for i, j in zip(owners, guests)):
            for i, j in zip(owners, guests):
                copies[j], prefixes[j] = choices[i][j]
            continue
        for root in sorted(owners, key=lambda i: len(choices[i])):
            queue, via, parent = [root], {root: None}, {}
            for owner in queue:
                for guest in choices[owner]:
                    if guest in parent:
                        continue
                    parent[guest] = owner
                    if copies[guest] >= 0:
                        other = copies[guest] // home
                        via[other] = guest
                        queue.append(other)
                        continue
                    while guest is not None:
                        donor = parent[guest]
                        copies[guest], prefixes[guest] = choices[donor][guest]
                        guest = via[donor]
                    break
                else:
                    continue
                break
    if flags & _SECOND_EDGE:
        active = [i for i, expert in enumerate(copies) if expert >= 0]
        if len(active) == 1:
            guest = active[0]
            owner = copies[guest] // home
            moved = totals[copies[guest]] - prefixes[guest]
            remaining = [i for i in range(len(nodes)) if i not in (owner, guest)]
            peak = max((loads[i] for i in remaining), default=0)
            if max(loads[owner] - moved, loads[guest] + moved) < peak <= cap and loads.count(peak) == 1:
                donor = loads.index(peak)
                for dest in sorted(remaining, key=loads.__getitem__):
                    if nodes[dest] == nodes[donor] and loads[dest] < peak - 1:
                        edge = candidate(donor, dest, peak - 1)
                        if edge is not None:
                            copies[dest], prefixes[dest] = edge
                            break
    return counts.new_tensor(copies), counts.new_tensor(prefixes)


def _cpu_split_slots(counts, flat_ids, inverse, rank, copies, keep, home):
    """Consume unique suffixes from highest to lowest cut, independent of guest rank."""
    peers = counts.size(0)
    layout = counts.new_zeros((peers, peers, home + 1))
    layout[:, :, :home] = counts.view(peers, peers, home)
    ids = flat_ids.long()
    virtual = (ids + ids // home).int()
    starts = counts[rank].cumsum(0) - counts[rank]
    occurrence = inverse - starts[ids]
    for guest in keep.argsort(descending=True).tolist():
        expert = int(copies[guest])
        if expert < 0:
            continue
        owner, local = divmod(expert, home)
        left = layout[:, owner, local]
        moved = (left.cumsum(0, dtype=torch.int32) - keep[guest]).clamp_min(0).minimum(left)
        layout[:, guest, home] = moved
        end = left[rank].clone()
        left.sub_(moved)
        selected = (ids == expert) & (occurrence >= left[rank]) & (occurrence < end)
        virtual[selected] = guest * (home + 1) + home
    return layout.flatten(1), virtual


class MXDeviceReplicaRoute:
    """Try ordinary single-guest placement before planning K64 capacity repair."""

    def __init__(self, spec, rank_nodes, device, *, mte_edges=(), receive_percent=0, slots=1):
        self.home = spec.local_experts
        self.slots = slots
        self.width = self.home + slots
        self.peers = spec.ep_size
        self.num_experts = spec.num_experts
        self.cap = spec.max_receive_rows
        self.receive_percent = receive_percent
        self.native_inputs = None
        if torch.device(device).type == "cpu":
            self.cpu_inputs = rank_nodes, mte_edges
        else:
            ub = device_ub_bytes(torch.device(device).index)
            if ub is None:
                raise RuntimeError("Bounded replica planning requires the NPU UB size")
            nodes = _upload_route_tensor(torch.tensor(rank_nodes, dtype=torch.int32), device)
            allowed = mte_edges or ((1,) * spec.ep_size,) * spec.ep_size
            edges = _upload_route_tensor(torch.tensor(allowed, dtype=torch.int32), device)
            self.native_inputs = nodes, edges, ub, spec.max_local_num_tokens, spec.top_k
        if slots > 1:
            return
        home_slots = [expert // self.home * self.width + expert % self.home for expert in range(spec.num_experts)]
        guest_slots = [rank * self.width + self.home for rank in range(self.peers)]
        unused = list(range(spec.num_experts, spec.num_experts + self.peers))
        packed = _upload_route_tensor(torch.tensor(home_slots + guest_slots + unused, dtype=torch.int64), device)
        self.home_slots, self.guest_slots, self.unused = packed.split((spec.num_experts, self.peers, self.peers))

    def prepare_logical(self, gathered, rank, hidden_size, *, bands=False, spread=False, prefix=False):
        """Preserve logical source order through both phases of the exchange."""
        nodes, edges, ub, source_cap, top_k = self.native_inputs
        args = gathered, nodes, edges, rank, ub, self.cap, source_cap, top_k, hidden_size, self.receive_percent
        if self.slots > 1 or os.environ.get("HYPER_MULTICORE_A5_MX_REPLICA_SHARE") is None:
            if bands != prefix or spread != prefix:
                raise ValueError("Capacity repair requires contiguous logical rows or prefixed guest bands")
            return multicore_ops.capacity_replica_route(*args, self.slots, prefix)
        if prefix:
            return multicore_ops.logical_replica_route(*args, bands=bands, spread=spread, prefix=True)
        if spread:
            return multicore_ops.logical_replica_route(*args, bands=bands, spread=True)
        if bands:
            return multicore_ops.logical_replica_route(*args, bands=True)
        if os.environ.get("HYPER_MULTICORE_A5_MX_REPLICA_SHARE") in ("multi_owner_search", "multi_owner_volume"):
            return multicore_ops.logical_replica_route(*args, search=True)
        return multicore_ops.logical_replica_route(*args)

    def prepare(self, gathered, flat_ids, inverse, rank):
        """Pair overflows with spare capacity and render exact source-rank suffixes."""
        counts = gathered[:, 3:]
        if self.native_inputs is None:
            flags = int(gathered[0, 2])
            cap = self.cap
            if self.receive_percent:
                cap = min(cap, receive_limit(self.receive_percent, int(counts.sum()), self.peers))
            copies, keep = _cpu_replica_plan(counts, *self.cpu_inputs, self.home, cap, flags)
            if flags & _MULTI_OWNER and flags & _SECOND_GUEST:
                layout, virtual = _cpu_split_slots(counts, flat_ids, inverse, rank, copies, keep, self.home)
                return torch.cat((gathered[:, :3], layout), dim=1), virtual, copies.view(self.peers, 1)
        else:
            nodes, edges, ub, source_cap, top_k = self.native_inputs
            split = os.environ.get("HYPER_MULTICORE_A5_MX_REPLICA_SHARE") in _SPLIT_POLICIES
            wire, copies, mapping = multicore_ops.bounded_replica_plan(
                gathered.contiguous(), nodes, edges, rank, ub, self.cap, source_cap, top_k, self.receive_percent,
                parallel=split or os.environ.get("HYPER_MULTICORE_A5_MX_PARALLEL_PLAN") == "1",
                split=split,
            )
            if wire is not None:
                if split or os.environ.get("HYPER_MULTICORE_A5_MX_FUSED_SLOT_IDS") == "1":
                    virtual = multicore_ops.replica_slot_ids(flat_ids.contiguous(), inverse, mapping, self.home, ub)
                    return wire, virtual, copies
                starts, retained, targets = mapping.unbind()
                logical = flat_ids.to(torch.int64)
                occurrence = inverse - starts.index_select(0, logical)
                virtual = torch.where(occurrence < retained.index_select(0, logical),
                                      self.home_slots.index_select(0, logical),
                                      targets.index_select(0, logical)).to(torch.int32)
                return wire, virtual, copies
            copies, keep = copies.view(-1), mapping

        logical_copies = copies.clamp_min(0).to(torch.int64)
        source = counts.index_select(1, logical_copies)
        move = torch.minimum((source.cumsum(dim=0, dtype=torch.int32) - keep).clamp_min(0), source)
        retained = counts.scatter_add(1, logical_copies.expand(self.peers, -1), -move)
        layout = counts.new_empty((self.peers, self.peers, self.width))
        layout[:, :, :self.home].copy_(retained.view(self.peers, self.peers, self.home))
        layout[:, :, self.home].copy_(move)

        departures = torch.where(copies >= 0, logical_copies, self.unused)
        targets = torch.cat((self.home_slots, self.guest_slots))
        targets.index_copy_(0, departures, self.guest_slots)
        local_counts = counts[rank]
        logical = flat_ids.to(torch.int64)
        begins = local_counts.cumsum(dim=0, dtype=torch.int32) - local_counts
        occurrence = inverse - begins.index_select(0, logical)
        keep_local = retained[rank].index_select(0, logical)
        virtual_ids = torch.where(occurrence < keep_local, self.home_slots.index_select(0, logical),
                                  targets.index_select(0, logical)).to(torch.int32)
        virtual_wire = torch.cat((gathered[:, :3], layout.view(self.peers, -1)), dim=1)
        return virtual_wire, virtual_ids, copies.view(self.peers, 1)
