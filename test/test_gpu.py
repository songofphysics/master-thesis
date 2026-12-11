"""The same small network on the CPU and the GPU (skipped without a GPU)."""

import pytest
import torch

from cvqnn import channels, measure, states

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")


def _layer(dev, dtype):
    f = lambda v: torch.tensor(v, dtype=torch.float64, device=dev, requires_grad=True)  # noqa: E731
    params = [f(0.2), f(0.1), f(-0.3), f(0.25), f(0.05), f(0.1)]
    x = torch.linspace(-1.5, 1.5, 64, dtype=torch.float64, device=dev)
    s = states.vacuum(1, 12, batch_shape=(64,), dtype=dtype, device=dev)
    s = states.displace(states.squeeze(s, torch.tensor(1.0, dtype=torch.float64, device=dev)), x / 2**0.5, 0.0)
    s = states.rotate(s, params[0])
    s = states.squeeze(s, params[1])
    s = states.rotate(s, params[2])
    s = states.displace(s, params[3], params[4])
    s = states.kerr(s, params[5])
    s = channels.apply_loss(s, 0.9)
    y = measure.quad_mean(s)
    (y**2).mean().backward()
    return y.detach().cpu(), torch.stack([p.grad for p in params]).cpu()


@pytest.mark.parametrize("dtype,tol", [(torch.complex128, 1e-10), (torch.complex64, 1e-4)])
def test_cpu_and_gpu_agree(dtype, tol):
    y_cpu, g_cpu = _layer(torch.device("cpu"), dtype)
    y_gpu, g_gpu = _layer(torch.device("cuda"), dtype)
    assert torch.allclose(y_cpu, y_gpu, atol=tol)
    assert torch.allclose(g_cpu, g_gpu, atol=tol * 10)
