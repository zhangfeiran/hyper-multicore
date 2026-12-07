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
"""On-device coverage for the Ascend C symmetric writeback paths."""

import pytest
import torch
import torch_npu

from hyper_multicore import newton_schulz
from hyper_multicore.torch.ops import newton_schulz_step_out, symmetric_gemm_out


@torch.no_grad()
def test_ascendc_symmetric_matmul() -> None:
    """Compare the queued product to native matmul and check off-diagonal mirror bits."""
    torch.manual_seed(42)
    torch_npu.npu.set_device(0)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for dtype in (torch.bfloat16, torch.float16):
            for batch, n, k in ((2, 513, 257), (32, 1024, 2048), (64, 512, 2048)):
                x = torch.randn(batch, k, n, dtype=dtype, device="npu") / k**0.5
                x = x.mT
                storage = x.new_full((batch * n * n + 2,), 17)
                out = storage[1:-1].view(batch, n, n)
                symmetric_gemm_out(x, x.mT, out=out)
                expected = x @ x.mT
                torch.testing.assert_close(out, expected, rtol=0.008, atol=2e-5)
                torch.testing.assert_close(storage[[0, -1]], x.new_full((2,), 17))
                square = torch.empty_like(out)
                symmetric_gemm_out(out, out, out=square)
                torch.testing.assert_close(square, out @ out, rtol=0.008, atol=2e-5)
                for result in (out, square):
                    bits = result.view(torch.int16)
                    for row in range(256, n, 256):
                        lower = bits[..., row:row + 256, :row]
                        upper = bits[..., :row, row:row + 256].mT
                        torch.testing.assert_close(lower, upper, rtol=0, atol=0)
        stream.synchronize()


@torch.no_grad()
def test_ascendc_fused_ns_step() -> None:
    """Compare queued fused steps with standalone SYMM GEMM and Torch writebacks."""
    torch.manual_seed(42)
    torch_npu.npu.set_device(0)
    device_name = torch.npu.get_device_name(0).lower()
    if not device_name.startswith(("ascend910b", "ascend910_93", "ascend950")):
        pytest.skip(f"Fused Newton-Schulz requires Ascend A2, A3, or A5, found {device_name}")
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for shape in ((64, 128), (64, 1024), (2, 320, 448), (12, 576, 640)):
            x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
            x = x / x.norm(dim=(-2, -1), keepdim=True)
            expected_input = x.clone()
            out = torch.empty_like(x)
            gram = x.new_empty((*x.shape[:-1], x.size(-2)))
            poly = torch.empty_like(gram)
            ref_gram = torch.empty_like(gram)
            ref_square = torch.empty_like(gram)

            for a, b, c in ((1.5, -0.5, 0.25), (4.0848, -6.8946, 2.927)):
                symmetric_gemm_out(x, x.mT, out=ref_gram)
                symmetric_gemm_out(ref_gram, ref_gram, out=ref_square)
                ref_poly = (b * ref_gram) + (c * ref_square)
                expected = (a * x) + (ref_poly @ x)
                result = newton_schulz_step_out(x, a, b, c, gram=gram, poly=poly, out=out)
                torch.testing.assert_close(gram, ref_gram, rtol=0, atol=0)
                torch.testing.assert_close(poly, ref_poly, rtol=0.008, atol=2e-5)
                torch.testing.assert_close(result, expected, rtol=0.016, atol=4e-5)
                torch.testing.assert_close(x, expected_input, rtol=0, atol=0)
                x, out = out, x
                expected_input.copy_(x)
    stream.synchronize()
    _check_fused_ns_workspace_reuse()
    if device_name == "ascend910_9382":
        _check_hy106_rectangular_tiles()
    if device_name.startswith("ascend950"):
        _check_fused_ns_multistream()


def _check_hy106_rectangular_tiles() -> None:
    """Check the full-width W2 tiles and the 192-column tail of the dense update."""
    generator = torch.Generator(device="npu").manual_seed(2273)
    coefficients = ((4.0848, -6.8946, 2.927), (3.9505, -6.3029, 2.6377))
    for shape in ((8, 4096, 1408), (10944, 4096)):
        source = torch.randn(shape, dtype=torch.float32, device="npu", generator=generator).bfloat16()
        x = source.mT
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-10)
        for a, b, c in coefficients:
            gram = x @ x.mT
            x = (a * x) + ((b * gram) + (c * (gram @ gram))) @ x
        actual = newton_schulz(source, coefficients=coefficients, epsilon=1e-10)
        assert torch.equal(actual.view(torch.int16), x.mT.view(torch.int16))


def _check_fused_ns_workspace_reuse() -> None:
    """Exercise reuse of scratch allocations with more writes queued on the same stream."""
    coefficients = ((1.5, -0.5, 0.25), (1.2, -0.3, 0.15))
    stream = torch.npu.Stream()
    pending = []
    with torch.npu.stream(stream):
        for index in range(8):
            inputs = torch.randn((2, 320, 448), dtype=torch.bfloat16, device="npu")
            output = newton_schulz(inputs, coefficients=coefficients, epsilon=1e-10)
            pending.append((inputs, output))
            inputs.new_full((2, 320, 320), index)
    # Physical cache release must also respect work still queued on the host.
    torch.npu.empty_cache()
    stream.synchronize()
    with torch.npu.stream(stream):
        for inputs, output in pending:
            expected = (inputs / (inputs.norm(dim=(-2, -1), keepdim=True) + 1e-10)).contiguous()
            gram = expected.new_empty((2, 320, 320))
            poly = torch.empty_like(gram)
            alternate = torch.empty_like(expected)
            for a, b, c in coefficients:
                newton_schulz_step_out(expected, a, b, c, gram=gram, poly=poly, out=alternate)
                expected, alternate = alternate, expected
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
    stream.synchronize()


def _check_fused_ns_multistream() -> None:
    """Queue two full-core launches before waiting for either stream."""
    results = []
    for stream in (torch.npu.Stream(), torch.npu.Stream()):
        with torch.npu.stream(stream):
            x = torch.randn((12, 576, 640), dtype=torch.bfloat16, device="npu") / 1024
            gram = x.new_empty((12, 576, 576))
            out = newton_schulz_step_out(x, 1., 0., 0., gram=gram, poly=torch.empty_like(gram), out=torch.empty_like(x))
            results.append((stream, x, out))
    for stream, x, out in results:
        stream.synchronize()
        torch.testing.assert_close(out, x, rtol=0, atol=0)


@torch.no_grad()
def test_mega_muon_matrices() -> None:
    """Match one, two and five fused rounds, with independent overlapping stream lifetimes."""
    from hyper_multicore.experimental import mega_muon_ns

    torch.npu.set_device(0)
    if torch.npu.get_device_name().lower() == "ascend910_9382":
        check_muon_update_stream_lifetime()
        check_muon_nesterov_grad_scale()

    streams = [torch.npu.Stream(), torch.npu.Stream()]
    pending = []
    for k in (1, 2, 5):
        coefficients = ((4.0848, -6.8946, 2.927), (3.9505, -6.3029, 2.6377),
                        (3.7418, -5.5913, 2.3037), (2.8769, -3.1427, 1.2046),
                        (2.8366, -3.0525, 1.2012))[:k]
        for stream in streams:
            with torch.npu.stream(stream):
                inputs = [torch.randn(m, n, device="npu", dtype=torch.bfloat16)
                          for m, n in [(64, 1024), (448, 320), (576, 640), (64, 1024)]]
                original = [x.clone() for x in inputs]
                expected = [newton_schulz(x, coefficients=coefficients, epsilon=1e-10) for x in inputs]
                outputs = mega_muon_ns(inputs, coefficients=coefficients, epsilon=1e-10,
                                       max_matrix_buffer_bytes=3 << 20)
                pending.append((inputs, original, outputs, expected))
    for stream in streams:
        stream.synchronize()
    for inputs, original, outputs, expected in pending:
        for x, saved, actual, reference in zip(inputs, original, outputs, expected, strict=True):
            torch.testing.assert_close(x, saved, atol=0, rtol=0)
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)


def check_muon_nesterov_grad_scale():
    """Compare fused scaling with a separate FP32 pass on the same vector kernel."""
    from hyper_multicore.experimental import muon_nesterov_step

    for size, use_output in ((16, False), (3 * 4096 + 16, True)):
        grad = torch.randn(size, device="npu")
        original = grad.clone()
        state = torch.randn_like(grad)
        expected_state = state.clone()
        grad_scale = 0.137
        expected = muon_nesterov_step(grad * grad_scale, expected_state, .92, .83)
        out = torch.empty_like(grad, dtype=torch.bfloat16) if use_output else None
        actual = muon_nesterov_step(grad, state, .92, .83, out=out, grad_scale=grad_scale)
        if out is not None:
            assert actual is out
        torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(grad, original, atol=0, rtol=0)


def check_muon_update_stream_lifetime():
    """Release external updates after queuing work and recycle current-stream scratch."""
    from hyper_multicore.experimental import apply_muon_update_

    producer, consumer = torch.npu.Stream(), torch.npu.Stream()
    checks = []
    for transpose, owned, expert_rows in (
        (False, False, False), (True, False, False), (False, True, False), (False, True, True),
    ):
        source = consumer if owned else producer
        storage_shape = (12, 256, 512) if expert_rows else (512, 512)
        with torch.npu.stream(source):
            update = torch.randn(storage_shape, dtype=torch.bfloat16, device="npu")
            if transpose:
                update = update.mT
            if expert_rows:
                # Exercise repeated vector buffer reuse across padded expert rows.
                update = update.narrow(1, 128, 128)
            snapshot = update.clone()
            ready = torch.npu.Event()
            ready.record(source)
        with torch.npu.stream(consumer):
            consumer.wait_event(ready)
            weight = torch.ones(update.shape, device="npu")
            expected = weight.clone().mul_(.999)
            torch._foreach_add_([expected], [snapshot * 12.8], alpha=-.003)
            apply_muon_update_(weight, update, 12.8, .999, -.003, update_on_current_stream=owned,
                               allow_strided_update=expert_rows)
            checks.append((weight, expected, snapshot))
        del update
        with torch.npu.stream(source):
            torch.empty(storage_shape, dtype=torch.bfloat16, device="npu").fill_(0)
    torch.npu.empty_cache()
    torch.npu.synchronize()
    for value, expected, _ in checks:
        torch.testing.assert_close(value, expected, atol=0, rtol=0)
