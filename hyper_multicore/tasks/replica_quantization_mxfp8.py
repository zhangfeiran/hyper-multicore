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
"""Versioned side records for group-aware BF16 MX quantization tasks."""

from dataclasses import dataclass

from .quantization_mxfp8 import MX_QUANT_MAGIC, MX_QUANT_TASK, _MxQuantFields, _MxQuantFill, _RECORD


@dataclass(frozen=True)
class MxQuantDescriptor(_MxQuantFields):
    """Replica probability port, stride and row wave occupy the last 20 bytes."""
    probability_port: int = 0
    probability_stride: int = 0
    row_wave: int = 0

    def __post_init__(self) -> None:
        self._validate_fields(self.probability_port, self.probability_stride, self.row_wave)
        if self.row_wave not in (0, 1, 2):
            raise ValueError("MX row wave requires a valid range")
        self._validate_shape()
        if (self.probability_port >= 63 or self.probability_stride and not self.probability_port
                or self.probability_port and self.task_type == MX_QUANT_TASK):
            raise ValueError('MX probability operands require a SwiGLU task and valid graph ports')

    def serialize(self) -> bytes:
        """Return the 64-byte little-endian native record."""
        version = (3 if self.probability_port else 2) + (2 if self.row_wave else 0)
        return _RECORD.pack(MX_QUANT_MAGIC, version, 2, self.columns, self.expert_index,
                            self.worker_index, self.worker_count, self.block_rows, self.block_columns,
                            self.task_type, _RECORD.size, self.clamp_limit_bits,
                            self.probability_port, self.probability_stride, self.row_wave)


@dataclass
class Mxfp8QuantFillConfig(_MxQuantFill):
    """Bind borrowed slots to the replica descriptors."""
    probability_port: int = 0
    probability_stride: int = 0

    def _record(self, expert, worker):
        return MxQuantDescriptor(self.columns, expert, worker, self.workers, self.kind, self.clamp_limit_bits,
                                 self.probability_port, self.probability_stride)
