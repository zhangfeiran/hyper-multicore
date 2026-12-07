"""Backward must resolve freshly gathered physical storage on the original root."""
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore import MegaMoeActivationPolicy
from hyper_multicore.modules.mega_moe.backends.mxfp8.autograd import MXFP8ForwardState, execute_mxfp8_experts
from hyper_multicore.modules.mega_moe.backends.mxfp8.weights import MXFP8ExpertWeightBinding


def physical(root, shape):
    """Attach packed row and column weights to the logical root."""
    e, m, n = shape
    root.col_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.col_scale = torch.empty((e, m // 64, n, 2), dtype=torch.uint8)
    root.row_data = torch.empty(shape, dtype=torch.float8_e4m3fn)
    root.row_scale = torch.empty((e, m, n // 64, 2), dtype=torch.uint8)


def test_missing_backward_storage_reports_required_axis():
    """Report the missing row axis when resolving backward weights."""
    shape = (1, 64, 128)
    root = torch.empty(shape, dtype=torch.bfloat16)
    physical(root, shape)
    del root.row_data
    binding = MXFP8ExpertWeightBinding(root, shape)
    binding.resolve('forward')
    with pytest.raises(ValueError, match='missing required row data/scale'):
        binding.resolve('backward')


@pytest.mark.parametrize("row_only", [True, False])
@pytest.mark.parametrize("replay", [(), ("gmm1",), ("gmm2",), ("gmm1", "gmm2")])
def test_fresh_physical_root_in_backward_and_no_grad_retention(row_only, replay):
    """Verify phase-local physical weights and inference lifetime."""
    shapes = ((1, 64, 128), (1, 64, 64))
    roots = [torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16)) for shape in shapes]
    for root, shape in zip(roots, shapes):
        physical(root, shape)
    x = torch.ones((4, 64), dtype=torch.bfloat16, requires_grad=True)
    probs = torch.ones((4, 1), requires_grad=True)

    class Execution:
        """Record which physical parameters each phase consumes."""
        def forward(self, hidden, route, probabilities, w1, w2, retained):
            """Record the forward weight and retain the requested state."""
            del route, probabilities, w2
            self.retained = retained
            assert w1.col_data.data_ptr() == roots[0].col_data.data_ptr()
            assert w1.row_data is None
            policy = MegaMoeActivationPolicy(**{stage: "recompute" for stage in replay})
            metadata = SimpleNamespace(policy_active=bool(replay), plan=SimpleNamespace(
                spec=SimpleNamespace(activation_policy=policy)))
            return MXFP8ForwardState(hidden.clone(), (), metadata)

        def backward(self, grad, saved, metadata, w1, w2, **forward_weights):
            """Check that backward consumes the newly materialized weights."""
            del saved, metadata
            assert set(forward_weights) == {"forward_weight" + stage[-1] for stage in replay}
            for stage in replay:
                index = int(stage[-1]) - 1
                fresh = forward_weights["forward_weight" + stage[-1]]
                assert fresh.col_data.data_ptr() == roots[index].col_data.data_ptr()
                assert fresh.col_scale.data_ptr() == roots[index].col_scale.data_ptr()
            for weight, root in zip((w1, w2), roots):
                assert weight.row_data.data_ptr() == root.row_data.data_ptr()
                assert weight.row_scale.data_ptr() == root.row_scale.data_ptr()
                assert weight.col_data is None and weight.col_scale is None
            return grad, torch.zeros_like(probs), *(torch.zeros_like(root) for root in roots)

    execution = Execution()
    y = execute_mxfp8_experts(x, *roots, None, probs, shapes, execution)
    assert execution.retained
    for index, (root, shape) in enumerate(zip(roots, shapes), 1):
        physical(root, shape)
        if row_only and f"gmm{index}" not in replay:
            root.col_data = root.col_scale = None
    y.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    assert all(torch.equal(root.grad, torch.zeros_like(root)) for root in roots)
    for root, shape in zip(roots, shapes):
        physical(root, shape)
        root.row_data = root.row_scale = None
    with torch.no_grad():
        execute_mxfp8_experts(x, *roots, None, probs, shapes, execution)
    assert not execution.retained
