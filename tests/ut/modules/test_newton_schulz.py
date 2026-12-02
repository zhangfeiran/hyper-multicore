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
"""Public forward-only Newton–Schulz contract on Torch fallback inputs."""

import pytest
import torch

from hyper_multicore import newton_schulz
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (2, 5, 3), (0, 3, 5)])
@pytest.mark.parametrize("steps", [1, 2, 5])
def test_forward(shape, steps):
    """Check each matrix's normalization, orientation and quintic update."""
    x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    original = x.detach().clone()
    coefficients = ((1.5, -0.5, 0.25),) * steps
    result = newton_schulz(x, coefficients=coefficients, epsilon=0.0)
    expected = original / original.norm(dim=(-2, -1), keepdim=True)
    for a, b, c in coefficients:
        gram = expected @ expected.mT
        expected = a * expected + (b * gram + c * (gram @ gram)) @ expected
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    assert not result.requires_grad


@arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0", card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("coefficients,epsilon", [
    ((), 0.0), (((1., 1.),), 0.0), (((1., 1., float("nan")),), 0.0), (((1., 1., 1.),), -1.0),
])
def test_invalid_configuration(coefficients, epsilon):
    """Reject malformed schedules and normalization constants."""
    with pytest.raises(ValueError):
        newton_schulz(torch.ones(2, 2), coefficients=coefficients, epsilon=epsilon)
