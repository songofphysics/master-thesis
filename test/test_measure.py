"""Read-out: moments, leakage, fidelity, homodyne outcomes."""

import math

import torch

from _ref import coherent_ket, poisson_cdf
from cvqnn import measure, states
from cvqnn.states import State

C128 = torch.complex128


def test_coherent_moments(dev):
    alpha = 0.8 - 0.5j
    s = State(coherent_ket(alpha, 40, dev), 1)
    assert abs(measure.quad_mean(s, which="x").item() - math.sqrt(2) * alpha.real) < 1e-12
    assert abs(measure.quad_mean(s, which="p").item() - math.sqrt(2) * alpha.imag) < 1e-12
    assert abs(measure.quad_var(s, which="x").item() - 0.5) < 1e-12
    assert abs(measure.mean_photons(s).item() - abs(alpha) ** 2) < 1e-12


def test_squeezed_vacuum_variances(dev):
    r = 0.5
    s = states.squeeze(states.vacuum(1, 60, dtype=C128, device=dev), torch.tensor(r, dtype=torch.float64, device=dev))
    assert abs(measure.quad_var(s, which="x").item() - math.exp(-2 * r) / 2) < 1e-10
    assert abs(measure.quad_var(s, which="p").item() - math.exp(2 * r) / 2) < 1e-10


def test_leakage(dev):
    s = states.displace(states.vacuum(1, 8, dtype=C128, device=dev), torch.tensor(3.0, dtype=torch.float64, device=dev), 0.0)
    assert abs(measure.leakage(s).item() - (1 - poisson_cdf(7, 9.0))) < 1e-12


def test_fidelity_pure_and_mixed(dev):
    d = 20
    s = State(coherent_ket(0.6, d, dev), 1)
    target = coherent_ket(0.6 + 0.3j, d, dev)
    want = math.exp(-(0.3**2))
    assert abs(measure.fidelity(s, target).item() - want) < 1e-10
    assert abs(measure.fidelity(states.to_mixed(s), target).item() - want) < 1e-10


def test_homodyne_density_of_a_coherent_state(dev):
    alpha = 0.7 + 0.2j
    s = State(coherent_ket(alpha, 40, dev), 1)
    grid = torch.linspace(-6, 6, 2001, dtype=torch.float64, device=dev)
    dens = measure.homodyne_density(s, grid)
    x0 = math.sqrt(2) * alpha.real
    want = torch.exp(-((grid - x0) ** 2)) / math.sqrt(math.pi)
    assert torch.allclose(dens, want, atol=1e-10)
    assert abs(torch.trapezoid(dens, grid).item() - 1) < 1e-8


def test_exact_samples_and_shot_noise(dev, gen):
    s = State(coherent_ket(0.5, 30, dev), 1)
    shots = measure.sample_homodyne(s, 20000, generator=gen)
    assert abs(shots.mean().item() - math.sqrt(2) * 0.5) < 0.02
    assert abs(shots.var().item() - 0.5) < 0.02
    mean = torch.full((20000,), 0.3, dtype=torch.float64, device=dev)
    var = torch.full((20000,), 0.5, dtype=torch.float64, device=dev)
    avg = measure.shot_noise(mean, var, shots=100, generator=gen)
    assert abs(avg.mean().item() - 0.3) < 0.002
    assert abs(avg.std().item() - math.sqrt(0.5 / 100)) < 0.002


def test_gradient_of_mean_x_through_displacement(dev):
    re = torch.tensor(0.4, dtype=torch.float64, device=dev, requires_grad=True)
    s = states.displace(states.vacuum(1, 20, dtype=C128, device=dev), re, 0.0)
    measure.quad_mean(s).backward()
    assert abs(re.grad.item() - math.sqrt(2)) < 1e-10
