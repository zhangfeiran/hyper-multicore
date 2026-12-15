# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Keep MX pre-FC2 transport, local execution and native descriptor contracts separate."""
from dataclasses import replace
import struct

import pytest

from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.schedule import explain_schedule
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.task_options import MegaMoeTransportPayload, transport_payload
from hyper_multicore.scheduler.config import EVENT_INVALID_ID, TaskType
from hyper_multicore.tasks.replica_quantization_mxfp8 import MxQuantDescriptor, MX_SWIGLU_TASK, MX_QUANT_TASK


def _spec():
    return MegaMoeSpec(256, 512, 128, 12, 2, 1.25, 2048, 2, None, 1, 32,
                       precision='mxfp8', architecture=3510, transport_engine='udma',
                       apply_probs_before_fc2=True, partial_weight_grad_dtype='float32')


def _activations(runtime):
    for record in struct.iter_unpack('<IHH10I2Q', runtime.quant_descriptors):
        if record[9] == MX_QUANT_TASK:
            assert record[1] == 2 and record[-3:] == (0, 0, 0)
        else:
            yield record


@pytest.mark.parametrize("forward", [True, False])
@pytest.mark.parametrize("guests", [True, False])
def test_auxiliary_ports_do_not_replace_replica_records(forward, guests):
    """Probability side effects use the same transfer credits under both Push layouts."""
    spec = _spec()
    options = dict(forward=forward, home_experts=5 if guests else None,
                   gradient_helpers=guests and not forward, row_only_input=forward,
                   packed_input=forward, packet_row_offsets=forward, packet_fold_empty=forward)
    plain = build_mxfp8_runtime(replace(spec, apply_probs_before_fc2=False), **options)
    weighted = build_mxfp8_runtime(spec, **options)
    for runtime in (plain, weighted):
        validate_mega_kernel_diagnostic_contract(runtime.graph, runtime.config, 68)
    assert plain.buffer_count == ((32 if guests else 27) if forward else (41 if guests else 33))
    assert weighted.buffer_count == plain.buffer_count + 2
    assert plain.gmm_descriptors == weighted.gmm_descriptors
    assert plain.gradient_ready_events == weighted.gradient_ready_events
    assert all(r[1] == 2 and r[-3:] == (0, 0, 0) for r in _activations(plain))
    records = list(_activations(weighted))
    assert len(records) == 2 * spec.num_cube_cores * spec.local_experts
    assert all(r[1] == 3 and r[-3:] == (plain.buffer_count, 1024, 0) for r in records)
    payloads = set()
    for index in range(weighted.config.task_num):
        task = weighted.config.all_tasks[index]
        ref = plain.config.all_tasks[index]
        assert (task.dependent_event, task.trigger_event) == (ref.dependent_event, ref.trigger_event)
        if task.task_type == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL:
            payloads.add(transport_payload(task))
            if task.num_outputs == 2:
                assert task.outputs[1].input_position == plain.buffer_count
                assert tuple(task.outputs[1].dim[:2]) == (4, 1024)
    assert payloads == {MegaMoeTransportPayload.TOKENS_WITH_PROBABILITIES,
                        MegaMoeTransportPayload.TOKENS if forward else
                        MegaMoeTransportPayload.TOKENS_WITH_PROBABILITY_GRADIENTS}


@pytest.mark.parametrize("forward", [True, False])
def test_external_dispatch_uses_only_b0_math(forward):
    """Local expert inputs are already visible on stream. The graph cannot reference peers."""
    spec = replace(_spec(), rank_id=0, ep_size=1)
    runtime = build_mxfp8_runtime(spec, forward=forward, local_compute=True)
    cfg = runtime.config
    assert runtime.buffer_count == (29 if forward else 36)
    assert not cfg.ready_event and not cfg.completion_event and not runtime.gradient_ready_events
    assert all(r[1] == 3 and r[-3:] == ((27 if forward else 33), 0, 0) for r in _activations(runtime))
    for task in cfg.all_tasks[:cfg.task_num]:
        assert task.task_type not in (TaskType.TASK_SHMEM_PUT_MEM_SIGNAL, TaskType.TASK_SHMEM_GET_MEM)
        assert (task.dependent_event == EVENT_INVALID_ID) == (task.task_type == MX_QUANT_TASK)
    schedules = explain_schedule(cfg)['queues']
    assert all(q['tasks'] for q in schedules)
    with pytest.raises(ValueError, match="without replicas"):
        build_mxfp8_runtime(spec, forward=forward, local_compute=True, home_experts=6)


def test_probability_descriptor_is_opt_in():
    """Keep the unweighted descriptor wire unchanged and reject invalid combinations."""
    for fields in (dict(probability_port=1), dict(probability_stride=4),
                   dict(task_type=MX_SWIGLU_TASK, probability_port=63)):
        with pytest.raises(ValueError, match="probability"):
            MxQuantDescriptor(128, 0, **fields)
