# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
"""Keep MX pre-FC2 transport and native descriptor contracts separate."""
from dataclasses import replace
from pathlib import Path
import struct
import subprocess

import pytest

from hyper_multicore.diagnostics.common.graph import validate_mega_kernel_diagnostic_contract
from hyper_multicore.modules.mega_moe.backends.mxfp8.replica_graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.modules.mega_moe.task_options import MegaMoeTransportPayload, transport_payload
from hyper_multicore.scheduler.config import TaskType
from hyper_multicore.tasks.quantization_mxfp8 import MxQuantDescriptor as OrdinaryDescriptor
from hyper_multicore.tasks.quantization_mxfp8 import MX_SWIGLU_TASK, MX_QUANT_TASK
from hyper_multicore.tasks.replica_quantization_mxfp8 import MxQuantDescriptor
from tests.common.native_sources import native_source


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
def test_auxiliary_ports_do_not_replace_replica_records(forward):
    spec = replace(_spec(), device_replica_planner=True, max_receive_rows=2048)
    options = dict(forward=forward, home_experts=5, guest_bands=False, stripe=False,
                   row_only_input=forward, packed_input=forward)
    plain = build_mxfp8_runtime(replace(spec, apply_probs_before_fc2=False), **options)
    weighted = build_mxfp8_runtime(spec, **options)
    for runtime in (plain, weighted):
        validate_mega_kernel_diagnostic_contract(runtime.graph, runtime.config, 68)
    assert plain.buffer_count == (32 if forward else 41)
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


def test_probability_descriptor_is_opt_in():
    """Keep the unweighted descriptor wire unchanged and reject invalid combinations."""
    for fields in (dict(probability_port=1), dict(probability_stride=4),
                   dict(task_type=MX_SWIGLU_TASK, probability_port=63)):
        with pytest.raises(ValueError, match="probability"):
            MxQuantDescriptor(128, 0, **fields)


def test_native_quant_record_layouts(tmp_path):
    """Check both v3 samples against the two real C++ validators without type punning."""
    contracts = Path("hyper_multicore/ops/common/mega_moe/contracts")
    for name in ("mx_row_wave.h", "mx_quant_descriptor.h", "mx_replica_quant_descriptor.h"):
        directory = native_source(contracts / name, tmp_path).parent
    source = tmp_path / "quant.cpp"
    source.write_text("""
#include <cassert>
#include <cstdio>
#include <cstring>
#include "mx_replica_quant_descriptor.h"

int main() {
  using Ordinary = MulticoreMx::MxQuantDescriptor;
  using Replica = MulticoreMx::replica::MxQuantDescriptor;
  for (int i = 0; i < 7; ++i) {
    Ordinary plain{};
    Replica borrowed{};
    assert(std::fread(&plain, sizeof(plain), 1, stdin) == 1);
    std::memcpy(&borrowed, &plain, sizeof(borrowed));
    assert(MulticoreMx::IsMxQuantDescriptorValid(plain) == (i == 0));
    assert(MulticoreMx::replica::IsMxQuantDescriptorValid(borrowed) == (i != 0));
  }
}
""")
    exe = tmp_path / "validate"
    subprocess.run(["g++", "-std=c++17", "-I", directory, source, "-o", exe], check=True)
    plain = OrdinaryDescriptor(5120, 2, task_type=145, probability_position=27,
                               origin_position=28, probability_stride=65536)
    borrowed = MxQuantDescriptor(5120, 2, task_type=145, probability_port=32, probability_stride=65536)
    base = replace(borrowed, probability_port=0, probability_stride=0)
    records = [plain, *(replace(record, row_wave=wave) for record in (borrowed, base) for wave in (0, 1, 2))]
    data = b"".join(record.serialize() for record in records)
    assert len(data) == 448 and data[:44] == data[64:108]
    subprocess.run([exe], input=data, check=True)


@pytest.mark.parametrize("descriptor", [MxQuantDescriptor, OrdinaryDescriptor])
def test_common_quant_record_boundaries(descriptor):
    for fields in (dict(worker_index=1), dict(worker_count=0), dict(worker_index=True),
                   dict(clamp_limit_bits=1), dict(task_type=145, clamp_limit_bits=0x7F800000)):
        with pytest.raises(ValueError):
            descriptor(5120, 2, **fields)
    assert len(descriptor(5120, 2, 31, 32, 145, 0x3f800000).serialize()) == 64
    with pytest.raises(ValueError):
        MxQuantDescriptor(5120, 2, task_type=145, probability_port=32, probability_stride=2**32)
    assert len(OrdinaryDescriptor(5120, 2, task_type=145, probability_position=27,
                                  origin_position=28, probability_stride=2**32).serialize()) == 64
