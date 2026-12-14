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
"""Compose forward/backward expert DAGs from standard MX mathematical tasks."""
from dataclasses import dataclass, replace
from typing import Any
from hyper_multicore.modules.mega_moe.numerics import validate_mxfp8_activation
from hyper_multicore.scheduler.config import (EVENT_INVALID_ID, TaskAiCoreType, TaskDescC, TaskSplitValue, TaskType,
    init_task_split_value, configure_ready_handshake, validate_runtime_config, mega_moe_event_capacity)
from hyper_multicore.scheduler.graph import ComputeGraph, OperatorNode, OpType, TensorSpec, SplitSpec
from hyper_multicore.scheduler.runtime import allocate_runtime_config
from hyper_multicore.scheduler.scheduler import revise_task_queue
from hyper_multicore.tasks.alltoall import AllToAllFillConfig, AllToAllType
from hyper_multicore.tasks.gmm_mxfp8 import (MX_GMM_LAYOUTS, MX_GMM_SPLIT_TAIL, MX_GMM_TASK_TYPE,
                                            Mxfp8GmmFillConfig, serialize_mx_gmm_descriptors)
from hyper_multicore.tasks.quantization_mxfp8 import (MX_QUANT_TASK, MX_SWIGLU_TASK, MX_SWIGLU_GRAD_TASK,
    Mxfp8QuantFillConfig, serialize_mx_quant_descriptors)
from hyper_multicore.tasks.activation import encode_activation_bound
from hyper_multicore.tasks.swiglu_mxfp8 import Mxfp8SwiGLUFillConfig
from hyper_multicore.tasks.utils import add_dynamic_data, add_terminate, advance_tsv_vector_only
from .row_waves import (add_dispatch_tails, bind_guest_bands, expand_row_waves, group_combine_credits,
                        order_dispatch_tails, stripe_local_bands)
from ...spec import MegaMoeSpec
from ...probability import ProbabilityLayout, probability_stride
from ...task_options import MegaMoeTransportPayload
from hyper_multicore.scheduler.worker_queues import WAIT_HEAD
from ...schedule import REPLICA_HELPERS, TWO_EXPERT_PIPELINE, configure_expert_queues

_PACKED_DISPATCH_ROW_OFFSETS = 1 << 5
_PACKED_DISPATCH_EMPTY_CREDITS = 1 << 6
_STRIPED_PUT = 1 << 7
_RESERVE_REPLICA_QPS = 1 << 9


@dataclass
class _MXTaskValues(TaskSplitValue):
    compute_stages: int = 4

    @property
    def all_event_num(self) -> int:
        """Count the dispatch and per-expert compute events."""
        return 1 + self.all_expert_num + self.compute_stages * self.single_rank_expert_num


@dataclass(frozen=True)
class MXFP8Runtime:
    """Package a generated MX graph and its runtime side records."""
    graph: ComputeGraph
    config: Any
    gmm_descriptors: bytes
    quant_descriptors: bytes
    buffer_count: int
    transport_schedule: str = 'QP1'
    native_operator: str = 'HyperMegaMoeMxfp8'
    gradient_ready_events: tuple[tuple[int, ...], ...] = ()


def _add_compute(graph: ComputeGraph, name: str, specs: dict[int, TensorSpec],
                 inputs: list[int], outputs: list[int], fill: Any, workers: int,
                 op_type: OpType = OpType.GMM) -> None:
    parameter_position = None
    if isinstance(fill, Mxfp8GmmFillConfig) and (fill.guest_weights is not None or fill.guest_output is not None):
        parameter_position = fill.diagnostic_parameter_position
    graph.add_op(OperatorNode(
        name=name, op_type=op_type, inputs=[specs[index] for index in inputs],
        outputs=[specs[index] for index in outputs], param_positions=inputs + outputs,
        split_value=1, split_spec=SplitSpec(
            split_inputs=None, split_output_dims=[0] * len(outputs),
            task_num_fn=lambda tsv: tsv.single_rank_expert_num * workers,
        ), tiling_position=-1, fill_config=fill, diagnostic_parameter_position=parameter_position,
    ))


def _add_transport(graph: ComputeGraph, specs: dict[int, TensorSpec], *, forward: bool,
                   dispatch_split: int, combine_split: int) -> None:
    """Add dispatch and combine tasks using the shared transport contract."""
    source, target, size, destination = (13, 14, 15, 12) if forward else (14, 15, 16, 13)
    payload = 11 if forward else 12
    for name, inputs, output, split, kind, group in (
        ('dispatch', [1, 2, 3, 4], 0, dispatch_split, AllToAllType.DISPATCH, 'dispatch'),
        ('combine', [source, payload, target, size], destination, combine_split, AllToAllType.COMBINE, 'combine'),
    ):
        fill = AllToAllFillConfig(moe_type=kind, advance='vector', event_group=1)
        graph.add_op(OperatorNode(
            name=name, op_type=OpType.ALLTOALL, inputs=[specs[index] for index in inputs],
            outputs=[specs[output]], param_positions=inputs + [output], split_value=split,
            split_spec=SplitSpec(split_inputs=None, split_output_dims=[0],
                                 task_num_fn=lambda tsv, tile=split: (
                                     tsv.all_expert_num * ((tsv.seq_size + tile - 1) // tile))),
            tiling_position=-1, fill_config=fill,
        ))
        if group == 'dispatch':
            fill.event_group = specs[1].shape[0]


def _buffer_specs(spec: MegaMoeSpec, forward: bool, guests: bool, gradient_helpers: bool) -> dict[int, TensorSpec]:
    """Define logical buffer positions for the selected MX graph direction."""
    h, width, rows, experts = spec.hidden_size, spec.intermediate_size, spec.routed_slots, spec.local_experts
    count = (27 if forward else 33) + (5 if guests else 0) + (3 if gradient_helpers else 0)
    result = {index: TensorSpec(f'buffer_{index}', [rows, h], index, dtype_size=1) for index in range(count)}
    ordinary = ({0: h, 2: h, 7: 2 * width, 11: h, 12: h} if forward
                else {0: h, 2: h, 6: h, 8: width, 9: 2 * width, 12: h, 13: h, 18: 2 * width})
    for index, columns in ordinary.items():
        result[index].shape, result[index].dtype_size = [rows, columns], 2
    if not forward and spec.partial_weight_grad_dtype == "float32":
        for index in (6, 18):
            result[index].dtype_size = 4
    metadata = ([1, 3, 13, 14] if forward else [1, 3, 14, 15])
    sizes = [4, 15] if forward else [4, 16]
    for index in metadata + sizes:
        result[index].shape = [spec.num_experts]
        result[index].dtype_size = 4 if index in sizes else 8
    for index in ([6, 10] if forward else [19]):
        result[index].shape, result[index].dtype_size = [experts], 8
    # Only the transport worker uses dynamic tensor offsets. MX tasks
    # resolve token and packed-scale ranges directly from the live group list.
    result[0].is_dynamic = True
    payload = 11 if forward else 12
    result[payload].is_dynamic, result[payload].tensor_type = True, 1
    return result


def _mx_gradient_ready_events(cfg: Any, experts: int, cubes: int) -> tuple:
    """Read the full-K producer fences from the actual FP32 TN tasks."""
    projections = {6: 0, 38: 0, 18: 1, 39: 1}
    events = [[[] for _ in range(experts)] for _ in range(2)]
    for task in cfg.all_tasks[:cfg.task_num]:
        if task.task_type != MX_GMM_TASK_TYPE:
            continue
        position = task.outputs[0].input_position
        if position in projections:
            events[projections[position]][task.task_index // cubes].append(task.trigger_event)
    if any(len(group) != cubes or len(set(group)) != 1 or cfg.all_event_num_triggers[group[0]] != cubes
           for projection in events for group in projection):
        raise ValueError("FP32 return must wait for every TN Cube producer")
    return tuple(tuple(group[0] for group in projection) for projection in events)


def _dx_join_event(values):
    # Terminate uses Combine + 1, and peer readiness starts at Combine + 3.
    return values.all_event_num + 2


class _JoinExpertDx:
    """Publish one credit for each complete expert dX."""

    @staticmethod
    def fill(cfg, op, values):
        event = _dx_join_event(values)
        cfg.all_event_num_triggers[event] = op.task_num
        for expert in range(op.task_num):
            index = values.pre_task_num + expert
            cfg.all_tasks[index] = TaskDescC(
                task_type=TaskType.TASK_BEGIN_TASK_GRAPH,
                task_aicore_type=TaskAiCoreType.TASK_AICORE_VECTOR,
                dependent_event=values.pre_pre_event_num + expert + 1, trigger_event=event,
                task_index=expert, task_split_num=op.task_num, task_split_value=1,
            )
            cfg.vector_task_indices[values.pre_vector_task_num + expert] = index
        cfg.task_index_num[1] += op.task_num
        advance_tsv_vector_only(values, op.task_num)


def build_mxfp8_runtime(spec: MegaMoeSpec, *, forward: bool,
                       home_experts: int | None = None, gradient_helpers: bool = False,
                       row_only_input: bool = False, packed_input: bool = False,
                       packet_row_offsets: bool = False, packet_fold_empty: bool = False,
                       local_compute: bool = False, row_waves: bool = False, split_input: bool = False,
                       split_activation: bool = False, wave_lookahead: bool = False,
                       direct_workers: bool = False, ready_head: bool = False,
                       local_empty: bool = False, guest_bands: bool = False, home_prefix: bool = False,
                       home_output: bool = False, split_dx: bool = False, interleave_guest: bool = False,
                       local_stripes: str = 'off', put: str = 'off', peer_drain: bool = False,
                       reserve_return: bool = False, rotate_cubes: bool = False,
                       tail_split: str = 'off', independent_dx: bool = False,
                       early_heads: int = 0) -> MXFP8Runtime:
    """Wire per-expert dependencies; preserve adopted math, transport and task boundaries."""
    activation_parameters = spec.activation_parameters
    validate_mxfp8_activation(activation_parameters)
    if local_compute and (spec.ep_size != 1 or spec.rank_id != 0 or spec.dispatch_mode != "push"
                          or home_experts is not None or spec.device_replica_planner or gradient_helpers
                          or spec.prioritize_routed_backward or packed_input or not spec.apply_probs_before_fc2):
        raise ValueError("Local MX compute requires already dispatched, weighted rows without replicas")
    clamp_bits = encode_activation_bound(activation_parameters.clamp_limit, name="clamp_limit")
    if home_experts is not None and not 0 < home_experts < spec.local_experts:
        raise ValueError("An MX replica graph requires an original home bank and guest slots")
    if gradient_helpers and (forward or home_experts is None or spec.partial_weight_grad_dtype != "float32"
                             or spec.dispatch_mode != 'push'):
        raise ValueError("MX gradient return requires guest slots and FP32 TN output")
    if row_only_input and not forward:
        raise ValueError("Row-only input quantization requires an MX forward graph")
    if packed_input and (not row_only_input or spec.dispatch_mode != "push"):
        raise ValueError("Packed native input requires a row-only MX Push forward graph")
    if packet_row_offsets and not packed_input:
        raise ValueError("Row offsets require packed MXFP8 Dispatch")
    if packet_fold_empty and not packed_input:
        raise ValueError("Empty credit folding requires packed MXFP8 Dispatch")
    if local_empty and (spec.architecture != 3510 or spec.dispatch_mode != "push" or
                        spec.transport_engine != "udma" or not spec.device_replica_planner or
                        home_experts is None or spec.dispatch_split < spec.local_num_tokens):
        raise ValueError("Local empty Dispatch requires one A5 UDMA Push task per device replica slot and peer")
    if put not in ('off', 'stripe') or (put == 'stripe' and (
            spec.architecture != 3510 or local_compute or spec.dispatch_mode != 'push'
            or spec.transport_engine != 'udma')):
        raise ValueError("MX striped PUT requires Ascend950 UDMA Push")
    put_flags = _STRIPED_PUT | (_RESERVE_REPLICA_QPS if home_experts is not None else 0)
    packet_options = _PACKED_DISPATCH_ROW_OFFSETS if packet_row_offsets else 0
    if packet_fold_empty:
        packet_options |= _PACKED_DISPATCH_EMPTY_CREDITS
    activation_first = gradient_helpers and spec.schedule_policy in ('auto', TWO_EXPERT_PIPELINE)
    if independent_dx and (not activation_first or spec.architecture != 3510 or spec.ready_depth):
        raise ValueError('Independent dX requires the A5 replica activation-first FIFO')
    values = _MXTaskValues(tp=1, ep=spec.ep_size, seq_size=spec.local_num_tokens,
                           all_expert_num=spec.num_experts, top_k=spec.top_k,
                           compute_stages=4 if forward else 6, dispatch_mode=spec.dispatch_mode)
    specs = _buffer_specs(spec, forward, home_experts is not None, gradient_helpers)
    if packed_input:
        specs[0].dtype_size = specs[2].dtype_size = 1
    graph, gmms, quants = ComputeGraph(), [], []
    if not local_compute:
        _add_transport(graph, specs, forward=forward, dispatch_split=spec.dispatch_split, combine_split=spec.combine_split)
    probability_port = len(specs) if spec.apply_probs_before_fc2 else 0
    stride = probability_stride(spec) if probability_port and not local_compute else 0
    h, width, capacity, cubes = spec.hidden_size, spec.intermediate_size, spec.receive_capacity, spec.num_cube_cores
    prioritize_routed = (spec.prioritize_routed_backward and not forward and home_experts is None
                         and spec.dispatch_mode == 'push')
    if split_input and (not row_waves or not forward):
        raise ValueError("MX input waves require the forward projection pipeline")
    if wave_lookahead and not (split_input or split_activation):
        raise ValueError("MX vector waves require paired quantization and activation tasks")
    if split_activation and (forward or row_waves or spec.architecture != 3510 or local_compute or
                             spec.dispatch_mode != 'push' or not (activation_first or prioritize_routed)):
        raise ValueError("MX dY waves require an A5 Push activation-first or dX-first backward")
    if row_waves and (spec.architecture != 3510 or spec.dispatch_mode != 'push' or local_compute or
                      spec.schedule_policy not in ('auto', TWO_EXPERT_PIPELINE) or not (forward or prioritize_routed)):
        raise ValueError("MX row waves require the A5 Push pipeline and full dX priority in backward")
    if direct_workers and (
            not wave_lookahead or not spec.device_replica_planner or spec.max_receive_rows is None
            or home_experts != spec.local_experts - 1 or spec.transport_engine != 'udma'
            or not (forward or activation_first)):
        raise ValueError("MX direct workers require the bounded replica pipeline with paired vector waves")
    if guest_bands and (not direct_workers or spec.ready_depth or spec.dispatch_mode != 'push' or
                        not (split_input if forward else split_activation)):
        raise ValueError("Guest bands require paired FIFO direct workers with A5 Push")
    if home_prefix and (not guest_bands or local_empty or interleave_guest or local_stripes not in ('off', 'combine')
                        or spec.dispatch_split < spec.local_num_tokens):
        raise ValueError("Home prefixes require a single unstriped FIFO Dispatch with guest bands")
    if home_output and (not forward or not guest_bands or interleave_guest or spec.combine_split < spec.local_num_tokens):
        raise ValueError("Home output waves require unsplit forward Combine with ordered guest bands")
    if peer_drain and (not guest_bands or spec.local_experts != 7 or spec.combine_split < spec.local_num_tokens
                       or spec.local_num_tokens * max(4, 2 * spec.hidden_size) > (1 << 28)
                       or interleave_guest or local_empty
                       or not spec.apply_probs_before_fc2 or (forward and not home_output)):
        raise ValueError("Peer drain requires unsplit ordered MX Combine with six homes and two guest bands")
    if split_dx and (forward or not guest_bands or not activation_first):
        raise ValueError("Two dX deliveries require the activation-first backward with guest bands")
    if interleave_guest and (not forward or not guest_bands or spec.local_experts < 4):
        raise ValueError("Interleaving requires a forward guest with two independent bands and three or more homes")
    if local_stripes not in ('off', 'dispatch', 'combine', 'both'):
        raise ValueError("MX local stripes must be off, dispatch, combine or both")
    if local_stripes != 'off' and (not guest_bands or interleave_guest or local_empty):
        raise ValueError("Local stripes require ordinary Push guest bands with explicit credits")
    if reserve_return and (forward or not gradient_helpers or not direct_workers):
        raise ValueError("Reserved return workers require the direct MX replica backward")
    vectors = cubes - REPLICA_HELPERS if direct_workers else 2 * cubes
    glist, gtable, qtable = (6, 25, 26) if forward else (19, 31, 32)
    types = {MX_QUANT_TASK: OpType.QUANTIZE, MX_SWIGLU_TASK: OpType.SWIGLU_QUANT,
             MX_SWIGLU_GRAD_TASK: OpType.SWIGLU_GRAD_QUANT}

    def _quant(name, kind, columns, inputs, outputs, first=False):
        if kind == MX_QUANT_TASK:
            fill = Mxfp8QuantFillConfig(kind, columns, vectors, first, quants)
        else:
            fill = Mxfp8SwiGLUFillConfig(kind, columns, vectors, first, quants, clamp_bits,
                                         probability_port, stride)
        _add_compute(graph, name, specs, inputs + [glist, qtable], outputs, fill, vectors, types[kind])

    def _gmm(name, layout, dims, inputs, output, scales, projection=None):
        guest_weights = None
        if home_experts is not None and projection is not None:
            first = 27 if forward else 33
            position = first + 2 * projection
            guest_weights = (home_experts, position, position + 1, first + 4)
        guest_output = (home_experts, 38 if output == 6 else 39) if gradient_helpers and layout == 'TN' else None
        _add_compute(graph, name, specs, inputs + [glist, gtable], [output],
                     Mxfp8GmmFillConfig(layout, *dims, *scales, cubes, gmms, guest_weights, guest_output,
                                        prezeroed_output=layout == 'TN'), cubes)

    if forward:
        _quant('quant_x', MX_QUANT_TASK, h, [0], [16, 17] if row_only_input else [16, 17, 18, 19], first=True)
        _gmm('up', 'NN', (capacity, 2 * width, h), [16, 5], 7, (17, 23), projection=0)
        _quant('swiglu_quant', MX_SWIGLU_TASK, width, [7], [8, 20, 21, 22])
        _gmm('down', 'NN', (capacity, h, width), [8, 9], 11, (20, 24), projection=1)
        order = ['dispatch', 'quant_x', 'up', 'swiglu_quant', 'down', 'combine']
    else:
        _quant('quant_dy', MX_QUANT_TASK, h, [0], [20, 21, 22, 23], first=True)
        _gmm('dw2', 'TN', (width, h, capacity), [5, 22], 6, (24, 23))
        _gmm('da', 'NT', (capacity, width, h), [20, 7], 8, (21, 25), projection=1)
        _quant('swiglu_grad_quant', MX_SWIGLU_GRAD_TASK, 2 * width, [9, 8], [10, 26, 27, 28])
        _gmm('dw1', 'TN', (h, 2 * width, capacity), [17, 27], 18, (30, 28))
        _gmm('dx', 'NT', (capacity, h, 2 * width), [10, 11], 12, (26, 29), projection=0)
        order = ['dispatch', 'quant_dy', 'dw2', 'da', 'swiglu_grad_quant', 'dw1', 'dx', 'combine']
    if local_compute:
        order = order[1:-1]
    if prioritize_routed:
        order = ['dispatch', 'quant_dy', 'da', 'swiglu_grad_quant', 'dx', 'combine']
        # Combine owns its fixed, cross-rank credit. Advancing the per-expert
        # cursor here would let the last dW producer signal that same event.
        graph.get_op('combine').fill_config.advance = 'vector_only'
        graph.add_op(OperatorNode(
            name='join_dx', op_type=OpType.BARRIER, inputs=[], outputs=[], param_positions=[],
            split_value=1, split_spec=SplitSpec(None, lambda tsv: tsv.single_rank_expert_num),
            tiling_position=-1, fill_config=_JoinExpertDx(),
        ))
        graph.add_edge('dx', 'join_dx')
        graph.add_edge('join_dx', 'dw2')
        graph.add_edge('join_dx', 'dw1')
    for left, right in zip(order, order[1:]):
        if activation_first and right == 'da':
            left = 'quant_dy'
        graph.add_edge(left, right)
    graph.propagate_splits(values)
    projections = ('up', 'swiglu_quant', 'down') if forward else ('da', 'swiglu_grad_quant', 'dx')
    waves = dict(zip(projections, (0, 1, 2))) if row_waves else {}
    if split_input:
        waves['quant_x'] = -1
    if split_activation:
        waves = {'quant_dy': -1, 'da': 0, 'swiglu_grad_quant': 1}
        if split_dx:
            waves['dx'] = 2
    tasks = 1 + sum(op.task_num * (2 if op.name in waves else 1) for op in graph.topological_sort())
    if guest_bands:
        tasks += 2 * spec.ep_size
    if early_heads not in (0, 1, 2) or early_heads and (
            not forward or not home_prefix or early_heads >= spec.local_experts or spec.ep_size < 2):
        raise ValueError("Early heads require FIFO forward home prefixes and enough home slots")
    tasks += early_heads * (spec.ep_size - 1)
    stripes = {}
    if local_stripes != 'off':
        # The two guest transfers are separate messages. A source sends at
        # most seq_size unique tokens to any one expert, including a guest.
        rows = 128 * max(1, (values.seq_size + 1023) // 1024)
        count = (values.seq_size + rows - 1) // rows
        if count > 1:
            stripes = {name: count for name in ('dispatch', 'combine') if local_stripes in (name, 'both')}
            tasks += len(stripes) * (spec.local_experts + 1) * (count - 1)
    event_capacity = mega_moe_event_capacity(spec.num_experts, spec.ep_size, compute_stages=6)
    cfg = allocate_runtime_config(tasks, event_capacity, spec.local_experts, num_workers=2 * cubes)
    init_task_split_value(values)
    values.rank_id = spec.rank_id
    dw2_start = 0
    dw1_start = 0
    event_bases = {}
    dx_join_tasks = range(0)
    dispatch_vectors = 0 if local_compute else graph.get_op('dispatch').task_num
    combine_vector_start = 0
    for op in graph.topological_sort():
        start = values.pre_task_num
        if op.name == 'combine':
            combine_vector_start = values.pre_vector_task_num
        if prioritize_routed:
            event_bases[op.name] = values.pre_event_num
            if op.predecessors and op.name not in ('dw1', 'dw2'):
                values.pre_pre_event_num = event_bases[op.predecessors[0].name]
        op.fill_config.fill(cfg, op, values)
        if op.name in waves:
            if isinstance(op.fill_config, Mxfp8GmmFillConfig):
                # Both tasks in a row pair use the same home or guest projection.
                op.fill_config.diagnostic_waves = 2
            stage = waves[op.name]
            expand_row_waves(cfg, op, values, stage, quants if stage in (-1, 1) else gmms,
                             split_input=split_input or split_activation, split_activation=split_activation)
            if split_activation and stage == -1:
                dy_fences = [cfg.all_tasks[start + offset].trigger_event
                             for offset in range(0, op.task_num, vectors)]
        if local_compute and op.name in ('quant_x', 'quant_dy'):
            for index in range(start, values.pre_task_num):
                cfg.all_tasks[index].dependent_event = EVENT_INVALID_ID
        if stride and (op.name == 'dispatch' or (op.name == 'combine' and not forward)):
            payload = (MegaMoeTransportPayload.TOKENS_WITH_PROBABILITIES if op.name == 'dispatch'
                       else MegaMoeTransportPayload.TOKENS_WITH_PROBABILITY_GRADIENTS)
            # The auxiliary output shares the token task's completion credit.
            # Declare the same physical operand on the profiler graph after tiling.
            layout = ProbabilityLayout(stride, probability_port)
            op.outputs.append(layout.tensor_spec())
            op.param_positions.append(probability_port)
            op.split_spec = replace(op.split_spec, split_output_dims=[*op.split_spec.split_output_dims, -1])
            descriptor = layout.descriptor()
            for index in range(start, values.pre_task_num):
                task = cfg.all_tasks[index]
                task.outputs[1] = descriptor
                task.num_outputs = 2
                task.extra_value_1 |= int(payload)
        if put == 'stripe' and op.name in ('dispatch', 'combine'):
            for index in range(start, values.pre_task_num):
                cfg.all_tasks[index].extra_value_1 |= put_flags
        if packet_options and op.name == 'dispatch':
            for index in range(start, values.pre_task_num):
                cfg.all_tasks[index].extra_value_1 |= packet_options
        if local_empty and op.name == 'dispatch':
            # The reverse transfer sizes are the counts received from each source.
            # The self task accounts for skipped remote credits on its own event.
            if op.task_num != spec.num_experts:
                raise ValueError("Local empty Dispatch requires a single fragment")
            for index in range(start, values.pre_task_num):
                cfg.all_tasks[index].extra_value_0 = 15 if forward else 16
        if guest_bands:
            bind_guest_bands(cfg, op, values, split_output=forward or split_dx,
                             home_prefix=home_prefix, home_output=home_output)
        if early_heads and op.name == 'dispatch':
            add_dispatch_tails(cfg, op, values, early_heads)
        if op.name in stripes:
            stripe_local_bands(cfg, op, values, rows, stripes[op.name])
        if prioritize_routed and op.name in ('dw1', 'dw2'):
            for index in range(start, values.pre_task_num):
                cfg.all_tasks[index].dependent_event = _dx_join_event(values)
        if op.name == 'join_dx':
            dx_join_tasks = range(start, values.pre_task_num)
        if activation_first and op.name == 'dw2':
            dw2_start = start
        if independent_dx and op.name == 'dw1':
            dw1_start = start
        if independent_dx and op.name == 'dx':
            # Each Cube still runs its own full-K dW1 first. The dX input is
            # the row view of the same activation derivative whose column view
            # feeds dW1. Only the gradient return needs all TN producers.
            for offset in range(op.task_num):
                dx = cfg.all_tasks[start + offset]
                expert = offset // (cubes * (1 + split_dx))
                dw1 = cfg.all_tasks[dw1_start + expert * cubes + offset % cubes]
                if not dw1_start or dx.dependent_event != dw1.trigger_event:
                    raise ValueError('Independent dX requires a matching TN producer per expert')
                dx.dependent_event = dw1.dependent_event
        if split_activation and op.name == 'dw2' and activation_first:
            for offset in range(op.task_num):
                cfg.all_tasks[start + offset].dependent_event = dy_fences[2 * (offset // cubes) + 1]
        if split_activation and op.name == 'da':
            # Each dA consumes its own quantized rows, independently of dW2.
            for offset in range(op.task_num):
                cfg.all_tasks[start + offset].dependent_event = dy_fences[offset // cubes]
        elif activation_first and op.name == 'da':
            # Both consume the same dY quantization. Leave the full TN fence
            # on dW2 for return helpers while SwiGLU can start as dW2 runs.
            for offset in range(op.task_num):
                cfg.all_tasks[start + offset].dependent_event = cfg.all_tasks[dw2_start + offset].dependent_event
    if prioritize_routed:
        values.pre_pre_event_num = values.all_event_num - 1
        values.pre_event_num = values.all_event_num
    if not local_compute:
        combine = graph.get_op('combine')
        add_terminate(cfg, values, combine.task_num)
        # RATR reorders only the original rectangular peer table. Appended
        # guest pieces have already been ordered by bind_guest_bands.
        base_combine = spec.num_experts if guest_bands else combine.task_num
        revise_task_queue(cfg, values, dispatch_vectors, combine_vector_start - dispatch_vectors, base_combine)
        if early_heads:
            order_dispatch_tails(cfg, spec, early_heads)
    add_dynamic_data(cfg, values, glist)
    cfg.task_num = sum(op.task_num for op in graph.topological_sort())
    cfg.atomic_add_values[0] = 1
    configure_ready_handshake(cfg, values)
    validate_runtime_config(cfg, values, cubes)
    cfg = configure_expert_queues(cfg, graph, spec, forward=forward, mx_gradient_helpers=gradient_helpers,
                                  mx_activation_first=activation_first, dx_join_tasks=dx_join_tasks,
                                  local_compute=local_compute, row_waves=row_waves, wave_lookahead=wave_lookahead,
                                  direct_workers=direct_workers, interleave_guest=interleave_guest,
                                  local_stripes=bool(stripes), reserve_return=reserve_return)
    if put == 'stripe':
        cfg.schedule_info.update(mx_put=put, mx_second_qp=5 if home_experts is not None else 1)
    if peer_drain:
        group_combine_credits(cfg, spec, forward=forward)
    if stripes:
        cfg.schedule_info['mx_local_stripes'] = stripes
    if local_empty:
        cfg.schedule_info['mx_local_empty_dispatch'] = True
    if guest_bands:
        cfg.schedule_info['mx_guest_bands'] = True
    if early_heads:
        cfg.schedule_info['mx_early_heads'] = early_heads
    if home_prefix:
        cfg.schedule_info['mx_home_prefix'] = True
    if home_output:
        cfg.schedule_info['mx_home_output'] = True
    if split_dx:
        cfg.schedule_info['mx_guest_dx_bands'] = True
    if independent_dx:
        cfg.schedule_info['mx_dx_from_activation'] = True
    if ready_head:
        if (spec.architecture != 3510 or spec.dispatch_mode != 'push' or spec.transport_engine != 'udma'
                or local_compute or not cfg.ready_event or any(q.ready_depth for q in cfg.worker_queues)):
            raise ValueError('MX admission interval requires A5 UDMA Push FIFO queues')
        for queue in cfg.worker_queues:
            queue.wait_mode = WAIT_HEAD
            queue.poll_interval_us = 5
        cfg.schedule_info['mx_ready_head_us'] = 5
    if rotate_cubes:
        if spec.architecture != 3510:
            raise ValueError('MX Cube rotation requires A5')
        # Blaze starts each independent matrix at logical lane zero. Vary
        # the physical holder of that lane without changing a tile or the
        # ordering of any worker queue. TN already rotates on the device.
        for record in gmms:
            if record.layout != MX_GMM_LAYOUTS['TN']:
                expert = record.group_list_offset // 8
                second = (record.flags >> 2) == 2
                shift = (2 * expert + int(record.n == h) + 4 * second) * record.cube_count // 8
                record.cube_index = (record.cube_index - shift) % record.cube_count
        cfg.schedule_info['mx_rotate_cubes'] = True
    if tail_split != 'off':
        if spec.architecture != 3510 or tail_split not in ('rows', 'tn', 'both'):
            raise ValueError('MX tail splitting requires A5 and rows, tn or both')
        count = 0
        for record in gmms:
            kind = 'tn' if record.layout == MX_GMM_LAYOUTS['TN'] else 'rows'
            if tail_split in (kind, 'both') and record.base_m == 256 and record.base_n == 256:
                record.flags |= MX_GMM_SPLIT_TAIL
                count += 1
        if count:
            cfg.schedule_info['mx_tail_records'] = count
    gradient_ready = _mx_gradient_ready_events(cfg, spec.local_experts, cubes) if gradient_helpers else ()
    native_operator = 'HyperMegaMoeMxfp8' if forward else 'HyperMegaMoeMxfp8Grad'
    extra = (2 + int(local_compute and not forward)) if probability_port else 0
    schedule = 'local' if local_compute else 'QP1'
    return MXFP8Runtime(graph, cfg, serialize_mx_gmm_descriptors(gmms),
                        serialize_mx_quant_descriptors(quants), len(specs) + extra,
                        f'{spec.schedule_policy}/{schedule}', native_operator, gradient_ready)
