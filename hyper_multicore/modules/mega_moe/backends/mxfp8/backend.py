# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""MX experts reuse the managed MoE lifecycle and precision-independent transport."""
import ctypes
import os
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property

import torch

from hyper_multicore import shmem
from hyper_multicore.scheduler.runtime import serialize_runtime_config
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType
from hyper_multicore.tasks.gmm_mxfp8 import MX_GMM_TASK_TYPE
from ...resources import _MegaMoeExecutionResources
from .diagnostics import prepare_mx_diagnostics
from .execution import MXFP8Execution
from .autograd import execute_mxfp8_experts
from .graph import build_mxfp8_runtime
from .launch import require_mxfp8_before_fc2
from .weights import MXFP8ExpertWeightBinding


def _device_bytes(data, device):
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device=device)


def _checkpoint_config(host, retained):
    """Remove only work covered by a unanimous vote, preserving queues and completion counts.

    A complete Push Combine grid sends one credit per task to the same final
    event on its destination. With the unanimous replay vote there is no
    remote consumer. The equally sized local grid retires those credits here.
    """
    if retained not in ('output', 'up', 'input', 'state'):
        raise ValueError("Unknown MX checkpoint graph")
    cfg = host.config
    result = type(cfg)()
    ctypes.memmove(ctypes.addressof(result), ctypes.addressof(cfg), ctypes.sizeof(cfg))
    result.__dict__.update(cfg.__dict__)
    final = cfg.all_tasks[cfg.task_num].dependent_event
    offset = 0
    removed = set()
    disabled = {'down', 'combine'}
    if retained != 'output':
        disabled.add('up')
    skip_dispatch = retained in ('input', 'state')
    if skip_dispatch:
        disabled.update(('quant_x', 'dispatch'))
    if retained == 'state':
        disabled.add('swiglu_quant')
    for op in host.graph.topological_sort():
        end = offset + op.task_num
        if op.name in disabled:
            for index in range(offset, end):
                task = result.all_tasks[index]
                if op.name == 'combine':
                    if (task.task_type != TaskType.TASK_SHMEM_PUT_MEM_SIGNAL or task.trigger_event != final
                            or cfg.all_event_num_triggers[final] != op.task_num):
                        raise ValueError('MX output replay requires a complete Push Combine grid')
                elif skip_dispatch:
                    # No remote Dispatch on a hit. Drop consumers' waits, preserving
                    # the input handshake and the separate local termination grid.
                    if task.trigger_event in (final, cfg.ready_event):
                        raise ValueError('MX checkpoint cannot reuse a protocol event')
                elif task.task_type not in (MX_GMM_TASK_TYPE, TaskType.TASK_BEGIN_TASK_GRAPH):
                    raise ValueError('MX output replay requires a projection to be a matrix multiplication')
                task.task_type = TaskType.TASK_BEGIN_TASK_GRAPH
                if skip_dispatch:
                    task.dependent_event = EVENT_INVALID_ID
            removed.add(op.name)
        elif retained == 'input' and op.name == 'swiglu_quant':
            # Up and received probabilities are local and live before launch.
            for index in range(offset, end):
                result.all_tasks[index].dependent_event = EVENT_INVALID_ID
        offset = end
    if offset != cfg.task_num or removed != disabled:
        raise ValueError('MX output replay requires a fully lowered forward graph')
    return result


@dataclass
class _DeviceRuntime:
    """Hold device copies of an immutable MX runtime and its descriptors."""
    runtime: torch.Tensor
    gmm: torch.Tensor
    quant: torch.Tensor
    event_capacity: int
    host: object
    spec: object

    @cached_property
    def diagnostics(self):
        """Build the diagnostic binding only on first use."""
        return prepare_mx_diagnostics(self.host, self.spec, self.runtime.device)

    @cached_property
    def checkpoint_prefix(self):
        """Match the full launch ABI so the group's vote can select either graph on device."""
        return self._checkpoint_bytes('output')

    @cached_property
    def checkpoint_activation(self):
        """Reuse the first projection as well as the final result."""
        return self._checkpoint_bytes('up')

    @cached_property
    def checkpoint_state(self):
        """Retain both TN inputs, scales and pre-weight activation in the checkpoint."""
        return self._checkpoint_bytes('state')

    @cached_property
    def checkpoint_input(self):
        """Rebuild only the activation and its TN columns from Up and received scores."""
        return self._checkpoint_bytes('input')

    def _checkpoint_bytes(self, retained):
        if not self.spec.apply_probs_before_fc2 or self.spec.dispatch_mode != 'push':
            raise ValueError('MX checkpoint output requires a probability-weighted Push forward')
        data = serialize_runtime_config(_checkpoint_config(self.host, retained))
        if len(data) != self.runtime.numel():
            raise ValueError('MX checkpoint output changed the worker storage bounds')
        return _device_bytes(data, self.runtime.device)


def _device_runtime(host, device, spec):
    return _DeviceRuntime(_device_bytes(serialize_runtime_config(host.config), device),
                          _device_bytes(host.gmm_descriptors, device),
                          _device_bytes(host.quant_descriptors, device), host.config.event_capacity, host, spec)


@dataclass(frozen=True)
class _MXFP8Plan:
    spec: object
    forward: _DeviceRuntime
    backward: _DeviceRuntime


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
            require_mxfp8_before_fc2()

    def plan_for_capacity(self, capacity, device, *, tokens=None, route_experts=None, row_only_input=False,
                          packed_input=False, packet_row_offsets=False, packet_fold_empty=False, local_empty=False,
                          guest_bands=False, home_prefix=False):
        """Cache pointer-free plans by graph width and committed capacities."""
        coverage = self.spec.local_num_tokens if tokens is None else tokens
        if coverage > self._token_capacity:
            raise ValueError("MX plan exceeds committed source capacity")
        if self.spec.dispatch_mode == 'pull':
            limit = min(self.spec.ep_size * coverage * self.spec.top_k, (1 << 32) - 1)
            if not 1 <= capacity <= limit:
                raise ValueError(f"Pull receive capacity must be in [1, {limit}]")
            capacity = limit
        priority = route_experts is None and self.spec.prioritize_routed_backward
        waves = os.getenv('HYPER_MULTICORE_A5_MX_ROW_WAVES', 'off')
        if waves not in ('off', 'stream_train', 'stream_workers', 'stream_bands_dx', 'interleave_guest'):
            raise ValueError("Unsupported HYPER_MULTICORE_A5_MX_ROW_WAVES policy")
        streamed = waves != 'off'
        direct = waves in ('stream_workers', 'stream_bands_dx', 'interleave_guest')
        ready_head = os.getenv('HYPER_MULTICORE_A5_MX_READY_HEAD') == '1'
        stripes = os.getenv('HYPER_MULTICORE_A5_MX_LOCAL_STRIPES', 'off')
        reserve_return = os.getenv('HYPER_MULTICORE_A5_MX_RESERVE_RETURN', '0')
        if reserve_return not in ('0', '1'):
            raise ValueError("HYPER_MULTICORE_A5_MX_RESERVE_RETURN must be 0 or 1")
        rotation = os.getenv('HYPER_MULTICORE_A5_MX_CUBE_ROTATION', 'off')
        if rotation not in ('off', 'forward', 'both'):
            raise ValueError("HYPER_MULTICORE_A5_MX_CUBE_ROTATION must be off, forward or both")
        tail = os.getenv('HYPER_MULTICORE_A5_MX_GMM_TAIL', 'off')
        if tail not in ('off', 'rows', 'tn', 'both'):
            raise ValueError("HYPER_MULTICORE_A5_MX_GMM_TAIL must be off, rows, tn or both")
        fence = os.getenv('HYPER_MULTICORE_A5_MX_DX_FENCE', 'tn')
        if fence not in ('tn', 'activation'):
            raise ValueError('HYPER_MULTICORE_A5_MX_DX_FENCE must be tn or activation')
        independent_dx = route_experts is not None and fence == 'activation'
        output = os.getenv('HYPER_MULTICORE_A5_MX_OUTPUT_WAVES', 'off')
        if output not in ('off', 'home'):
            raise ValueError("HYPER_MULTICORE_A5_MX_OUTPUT_WAVES must be off or home")
        home_output = guest_bands and output == 'home'
        drain = os.getenv('HYPER_MULTICORE_A5_MX_COMBINE_DRAIN', 'off')
        if drain not in ('off', 'peer'):
            raise ValueError("HYPER_MULTICORE_A5_MX_COMBINE_DRAIN must be off or peer")
        peer_drain = guest_bands and drain == 'peer'
        put = os.getenv('HYPER_MULTICORE_A5_MX_PUT', 'off')
        if put not in ('off', 'stripe'):
            raise ValueError("HYPER_MULTICORE_A5_MX_PUT must be off or stripe")
        heads = os.getenv('HYPER_MULTICORE_A5_MX_FORWARD_HEADS', '0')
        if heads not in ('0', '1', '2'):
            raise ValueError("MX forward heads must be 0, 1 or 2")
        key = (coverage, capacity, route_experts, priority, row_only_input, packed_input,
               packet_row_offsets, packet_fold_empty, waves, ready_head, local_empty, guest_bands, home_prefix, stripes,
               reserve_return, rotation, tail, independent_dx, home_output, put, heads, peer_drain)
        if key not in self._plans:
            if put == 'stripe':
                # Query the initialized transport on a cache miss. Environment
                # changes after SHMEM initialization cannot add queues.
                config = shmem.debug_state()['config']
                second = 5 if route_experts is not None else 1
                if config['data_engine'] != 'mte_udma' or config['udma_qp_num'] <= second:
                    raise ValueError(f"MX striped PUT requires mte_udma with QP{second} available")
            spec = replace(self._route_spec(route_experts), local_num_tokens=coverage, receive_capacity=capacity)
            home_experts = self.spec.local_experts if route_experts is not None else None
            forward = build_mxfp8_runtime(spec, forward=True, home_experts=home_experts,
                                          row_only_input=row_only_input, packed_input=packed_input,
                                          packet_row_offsets=packet_row_offsets, packet_fold_empty=packet_fold_empty,
                                          row_waves=streamed, split_input=streamed, wave_lookahead=streamed,
                                          direct_workers=direct, ready_head=ready_head, local_empty=local_empty,
                                          guest_bands=guest_bands, home_prefix=home_prefix, put=put, peer_drain=peer_drain,
                                          interleave_guest=waves == 'interleave_guest', home_output=home_output,
                                          early_heads=int(heads),
                                          local_stripes=stripes, rotate_cubes=rotation != 'off', tail_split=tail)
            backward = build_mxfp8_runtime(spec, forward=False, home_experts=home_experts,
                                          gradient_helpers=home_experts is not None,
                                          split_activation=streamed, wave_lookahead=streamed,
                                          direct_workers=direct, ready_head=ready_head, local_empty=local_empty,
                                          guest_bands=guest_bands, home_prefix=home_prefix, put=put, peer_drain=peer_drain,
                                          split_dx=waves == 'stream_bands_dx',
                                          local_stripes=stripes, reserve_return=reserve_return == '1',
                                          rotate_cubes=rotation == 'both', tail_split=tail,
                                          independent_dx=independent_dx)
            self._plans[key] = _MXFP8Plan(spec, _device_runtime(forward, device, spec),
                                        _device_runtime(backward, device, spec))
        self._plans.move_to_end(key)
        while len(self._plans) > self._plan_cache_size:
            self._plans.popitem(last=False)
        return self._plans[key]


def validate_weights(module, weights, hidden):
    """Check logical shapes and physical forward inputs."""
    shapes = ((module.local_experts, module.hidden_size, 2 * module.intermediate_size),
              (module.local_experts, module.intermediate_size, module.hidden_size))
    for root, shape in zip(weights, shapes):
        binding = MXFP8ExpertWeightBinding(root, shape)
        physical = binding.resolve("forward")
        if any(t.device != hidden.device for t in (root, physical.col_data, physical.col_scale)):
            raise ValueError("MX physical weights and hidden states must share a device")


def forward(module, hidden_states, hidden_flat, topk_ids, topk_weights, weights, resources, route):
    """Launch MX experts over the route already prepared by the frontend."""
    del hidden_flat, topk_ids
    shapes = ((module.local_experts, module.hidden_size, 2 * module.intermediate_size),
              (module.local_experts, module.intermediate_size, module.hidden_size))
    binding = route.weight_binding
    if binding is None:
        execution = MXFP8Execution(resources, nograd_no_clone=module.nograd_no_clone)
    else:
        execution = MXFP8Execution(resources, nograd_no_clone=module.nograd_no_clone,
                                   placement=binding.placement, weight_prefetch=binding.prefetch,
                                   gradient_pool=binding.gradients)
    return execute_mxfp8_experts(hidden_states, *weights, route, topk_weights, shapes, execution)
