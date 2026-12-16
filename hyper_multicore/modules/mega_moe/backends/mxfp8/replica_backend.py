# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""MX experts reuse the managed MoE lifecycle and precision-independent transport."""
from collections import OrderedDict
from dataclasses import replace

from hyper_multicore import shmem
from ...resources import _MegaMoeExecutionResources
from .autograd import execute_mxfp8_experts
from .backend import _device_runtime, _expert_shapes, _MXFP8Plan, validate_weights
from .replica_execution import MXFP8Execution
from .replica_graph import build_mxfp8_runtime
from .launch import _require_mxfp8_capability


__all__ = ["Resources", "forward", "validate_weights"]


class Resources(_MegaMoeExecutionResources):
    """Own MX execution plans for the bound workspace."""
    def __init__(self, specification, tensor, *, expert_weight_layout, shared, active_specifications):
        super().__init__(
            specification, tensor, expert_weight_layout=expert_weight_layout, shared=shared,
            active_specifications=active_specifications,
        )
        self._plans = OrderedDict()
        self._plan_cache_size = 8 if self.placement is not None else 4

    def _initial_plan(self, tensor):
        # Capability rejection participates in the common construction collective.
        if self.spec.architecture != 3510:
            raise ValueError("MXFP8 experts require arch35")
        if self.spec.apply_probs_before_fc2:
            _require_mxfp8_capability("before_fc2")

    def plan_for_capacity(self, capacity, device, *, tokens, route_experts, row_only_input, packed_input,
                          guest_bands):
        """Cache the immutable FIFO plans for this physical bank and source format."""
        coverage = tokens
        if coverage > self._token_capacity:
            raise ValueError("MX plan exceeds committed source capacity")
        key = coverage, capacity, route_experts, row_only_input, packed_input, guest_bands
        if key not in self._plans:
            spec = replace(self._route_spec(route_experts), local_num_tokens=coverage, receive_capacity=capacity)
            # Token QP0 can stripe onto QP5 only after reserving QP1..4 for replica traffic.
            stripe = shmem.debug_state()['config']['udma_qp_count'] > 5
            common = dict(home_experts=self.spec.local_experts, guest_bands=guest_bands, stripe=stripe)
            forward_plan = build_mxfp8_runtime(spec, forward=True, row_only_input=row_only_input,
                                          packed_input=packed_input, **common)
            backward = build_mxfp8_runtime(spec, forward=False, **common)
            self._plans[key] = _MXFP8Plan(spec, _device_runtime(forward_plan, device, spec),
                                        _device_runtime(backward, device, spec))
        self._plans.move_to_end(key)
        while len(self._plans) > self._plan_cache_size:
            self._plans.popitem(last=False)
        return self._plans[key]


def forward(module, hidden_states, hidden_flat, topk_ids, topk_weights, weights, resources, route):
    """Launch MX experts over the route already prepared by the frontend."""
    del hidden_flat, topk_ids
    shapes = _expert_shapes(module)
    binding = route.weight_binding
    execution = MXFP8Execution(resources, nograd_no_clone=module.nograd_no_clone,
                               placement=binding.placement, weight_prefetch=binding.prefetch,
                               gradient_pool=binding.gradients)
    return execute_mxfp8_experts(hidden_states, *weights, route, topk_weights, shapes, execution)
