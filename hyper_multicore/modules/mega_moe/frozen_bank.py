# Copyright 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A3 joint BF16 execution with separate trainable and frozen expert banks."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
import os

import numpy as np
import torch

from hyper_multicore._loader import validate_native_compatibility
from hyper_multicore._native_manifest import select_shmem_backend
from hyper_multicore.diagnostics.api import is_tensor_dump_active

from .backends.bf16.autograd import execute_mega_moe_with_permutation
from .hot_replica.bf16.bank import ReplicaExecutionMode
from .hot_replica.checkpoint import is_checkpointing
from .hot_replica.placement import _LoweredPlacement, remap_expert_ids
from .hot_replica.planner.hot_replica import HotReplicaPlanner
from .invocation import prepare_expert_invocation
from .module import MegaMoeExperts
from .numerics import MegaMoeNumericsOptions
from .route import _host_count_metadata, _packed_route_metadata, _upload_route_tensor


_route_range = torch.profiler.record_function if os.getenv("HMC_PROFILE_JOINT_ROUTE") == "1" else nullcontext


def _joint_host_route(wire, plan, rank):
    """Merge GEN quotas with home-only AR in the order of the joint logical IDs."""
    config = plan.config
    ranks, home = config.ep_size, config.home_experts
    width = home + plan.compact_borrowed_width
    trainable = np.frombuffer(plan.dispatch_counts_bytes, dtype=np.int32).reshape(ranks, ranks, config.slots_per_rank)
    trainable = trainable[:, :, :width]
    ar_counts = wire.reshape(ranks, ranks, 2 * home)[:, :, home:]
    counts = np.concatenate((trainable[:, :, :home], ar_counts, trainable[:, :, home:]), axis=-1)
    counts = counts.reshape(ranks, -1)
    gen_logical = np.asarray(plan.slot_to_logical, dtype=np.int32)[:, :width]
    gen_logical = gen_logical + (gen_logical // home) * home
    ar_logical = np.arange(ranks, dtype=np.int32)[:, None] * (2 * home) + home + np.arange(home, dtype=np.int32)
    logical = np.concatenate((gen_logical[:, :home], ar_logical, gen_logical[:, home:]), axis=-1)
    # Stable ties preserve the physical destination order of each GEN expert's cuts.
    slots = np.argsort(logical.reshape(-1), kind="stable").astype(np.int32, copy=False)
    sorted_joint = np.repeat(slots, counts[rank, slots])
    owners = tuple(row[home:width] for row in plan.slot_to_logical)
    return sorted_joint, counts, trainable.copy().reshape(ranks, -1), owners


def _joint_route_metadata(counts, table, spec, tokens, plan_tokens):
    """Build descriptors for the physical GEN, AR and compact guest columns."""
    physical = replace(spec, num_experts=table.shape[1])
    loads = counts.sum(axis=0, dtype=np.int64).reshape(spec.ep_size, physical.local_experts)
    receive = loads.sum(axis=1)
    local = int(receive[spec.rank_id])
    capacity = max(1, local)
    metadata = _packed_route_metadata(table, physical, capacity)
    if metadata is None:
        metadata = _host_count_metadata(counts, physical, capacity, table.device)
    active = bool(loads[spec.rank_id].min() > 0)
    return metadata.with_active_experts(active, tokens, plan_tokens), local, int(receive.max())


class FrozenBankJoint(MegaMoeExperts):
    """Run two equal HY106 expert banks under one route and one task graph.

    GEN home slots retain their physical index and are the only dW owners.
    AR is read-only. Its parameters remain owned by its caller's FSDP module.
    """

    @classmethod
    def _resolve_specification(cls, specification):
        spec = super()._resolve_specification(specification)
        # Reserve a second symmetric receive area only for single-backward joint execution.
        spec["joint_replay_buffers"] = (
            os.environ.get("HMC_A3_SKIP_FIRST_F_SAVE") == "1"
            and os.environ.get("HMC_A3_JOINT_REPLAY_BUFFERS", "1") == "1"
        )
        return spec

    def __init__(self, gen_executor):
        from .module import MegaMoeTuningOptions

        native = validate_native_compatibility()
        _, backend = select_shmem_backend(native["manifest"], 2201)
        capabilities = backend.get("capabilities", {})
        if not capabilities.get("frozen_expert_bank", False):
            raise RuntimeError("The loaded HMC vendor has no A3 frozen-bank joint kernel")
        partial_dtype = gen_executor._resource_group.specification.get("partial_weight_grad_dtype")
        super().__init__(hidden_size=gen_executor.hidden_size, intermediate_size=gen_executor.intermediate_size,
                         num_experts=2 * gen_executor.num_experts, top_k=gen_executor.top_k,
                         ep_group=gen_executor._ep_group,
                         activation=gen_executor.activation,
                         numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype=partial_dtype),
                         tuning_options=MegaMoeTuningOptions(dispatch_mode="push", expert_placement=HotReplicaPlanner()))
        self.bank_home = gen_executor.num_experts // gen_executor.ep_size
        self._weight_shapes = {layout: tuple((self.bank_home, *shape[1:]) for shape in shapes)
                               for layout, shapes in self._weight_shapes.items()}
        self._id_maps = {}

    def forward(self, gen, ar, gen_ids, ar_ids, gen_probs, ar_probs, gen_weights, ar_weights, *,
                gen_executor=None, overlap_route=None, wait_for_weights=None):
        """Consume both FSDP banks while the caller holds both forward lifetimes."""
        if gen.device != ar.device or gen.dtype != ar.dtype or is_tensor_dump_active():
            raise ValueError("Joint BF16 experts require a common device and dtype outside tensor dumps")
        gen = gen.reshape(-1, self.hidden_size)
        ar = ar.reshape(-1, self.hidden_size)
        for rows, ids, probs in ((gen, gen_ids, gen_probs), (ar, ar_ids, ar_probs)):
            if ids.shape != probs.shape or ids.shape != (rows.shape[0], self.top_k):
                raise ValueError("Each joint bank requires its own [tokens, top_k] route")
        if gen_probs.dtype != ar_probs.dtype:
            raise ValueError("Joint experts require the same probability dtype in both banks")

        if gen.device not in self._id_maps:
            logical = torch.arange(self.num_experts // 2, dtype=torch.int32, device="cpu")
            gen_map = logical + (logical // self.bank_home) * self.bank_home
            self._id_maps[gen.device] = (gen_map.to(gen.device), (gen_map + self.bank_home).to(gen.device))
        gen_map, ar_map = self._id_maps[gen.device]
        hidden = torch.cat((gen, ar), dim=0)
        ids = torch.cat((gen_map.index_select(0, gen_ids.flatten()), ar_map.index_select(0, ar_ids.flatten()))).view(-1, self.top_k)
        probs = torch.cat((gen_probs, ar_probs), dim=0)
        hidden, weight_error = self._prepare_forward_inputs(hidden, ids, probs, gen_weights)
        if not weight_error:
            _, weight_error = self._prepare_forward_inputs(hidden, ids, probs, ar_weights)
        if any(tensor.requires_grad for tensor in ar_weights):
            weight_error = True
        resources = self._get_execution_resources(hidden)
        spec = resources.spec
        if (spec.architecture != 2201 or spec.expert_weight_layout != "EOI" or spec.recompute_gmm1
                or spec.recompute_gmm2 or self.activation_policy.enabled):
            raise ValueError("Frozen-bank joint execution requires A3 EOI BF16 Push with full layer replay")

        selector = None
        if gen_executor is not None and gen_executor._planner is not None:
            _, bad_gen = gen_executor._prepare_forward_inputs(gen, gen_ids, gen_probs, gen_weights)
            weight_error |= bad_gen
            gen_resources = gen_executor._get_execution_resources(gen)
            selector = partial(self._select_gen_replicas, resources, gen_resources, gen_executor._planner)
        pending = prepare_expert_invocation(hidden, ids, probs, None, gen_weights, resources,
                                            weight_error=weight_error, select_placement=selector,
                                            executor=self,
                                            scheduled=overlap_route is not None and selector is not None)
        if overlap_route is not None:
            overlap_route()
        with pending as route:
            binding = route.weight_binding
            options = {"frozen_home_experts": self.bank_home, "weight_gradients": route.weight_gradients_required}
            if binding is not None:
                options.update(route_experts=binding.route.counts_by_source.shape[1], replica_pipeline=True,
                               reserve_merge_workers=binding.owns_returns and route.weight_gradients_required)
                if binding.mode is ReplicaExecutionMode.FP32_BAND:
                    options["weight_grad_dtype"] = torch.float32
            plan = resources.plan_for_tokens(route.metadata.plan_tokens, hidden.device, **options)
            if wait_for_weights is not None:
                # Route preparation reads only shape and storage metadata. The
                # replica binding can read GEN weights as soon as execution starts.
                wait_for_weights()
            output = execute_mega_moe_with_permutation(
                hidden, ids, *gen_weights, route, plan, resources.workspace, topk_weights=probs,
                workspace_claimed=route.workspace_claimed, weight_binding=binding, frozen_weights=ar_weights,
            )
        if binding is not None:
            gen_resources.placement.record_submission(binding.mode)
        return output.split((gen.shape[0], ar.shape[0]), dim=0)

    def _select_gen_replicas(self, resources, gen_resources, planner, hidden, ids, _gathered, summary,
                             _source_rows, inverse, _mask, *, snapshot=None, host_rows=None):
        """Use the same GEN-only planner on the GEN columns of the joint count wire."""
        if snapshot is None:
            raise RuntimeError("Joint replica selection requires the single bounded placement wire")
        spec = resources.spec
        rank, ranks, home = spec.rank_id, spec.ep_size, self.bank_home
        wire = snapshot.wire[:, 3:]
        with _route_range("HMC::joint_policy"):
            totals = snapshot.expert_loads[:, :home]
            loads = totals.sum(axis=1)
            training = is_checkpointing() or (_mask & 13) == 13
            prices, limit, keep_home = planner._policy(
                spec.hidden_size, spec.intermediate_size, spec.num_cube_cores,
                training, spec.transport_engine, int(loads.max()), int(loads.sum()), ranks,
            )
        if keep_home:
            return None
        placement = gen_resources.placement
        bounded = placement.bounded
        with _route_range("HMC::joint_search"):
            counts = wire.reshape(ranks, ranks, 2 * home)[:, :, :home].reshape(ranks, -1)
            plan = planner._search(counts, bounded.config, bounded.nodes, prices, limit, totals=totals.ravel().tolist())
        if plan is None:
            return None
        with _route_range("HMC::joint_quotas"):
            sorted_ids, joint_counts, gen_counts, owners = _joint_host_route(wire, plan, rank)
            slots = len(owners[rank])
            replicas = torch.tensor(owners, dtype=torch.int32, device="cpu")
            published = max((index + 1 for index, owner in enumerate(owners[rank]) if owner >= 0), default=0)
            gen_route = _LoweredPlacement(ids, torch.from_numpy(gen_counts), replicas, slots,
                                          max(plan.destination_loads), plan.destination_loads[rank], published, owners,
                                          plan.destination_counts[rank][:home], None)
        with _route_range("HMC::joint_bind"):
            binding = placement.bind(hidden, gen_route, tokens=summary.plan_tokens, training=training)
        if binding is None or not binding.fused:
            return None
        with _route_range("HMC::joint_remap"):
            raw_ids = _upload_route_tensor(torch.from_numpy(sorted_ids), hidden.device)
            virtual_ids = remap_expert_ids(hidden, ids, raw_ids, inverse)
        with _route_range("HMC::joint_metadata"):
            table = _upload_route_tensor(torch.from_numpy(joint_counts), hidden.device)
            metadata, local_load, peak = _joint_route_metadata(
                joint_counts, table, spec, hidden.shape[0], summary.plan_tokens,
            )
        binding.joint_route = _LoweredPlacement(
            virtual_ids, table, replicas, slots, peak, local_load, published, owners, gen_route.owner_rows, metadata,
        )
        return binding
