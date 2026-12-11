"""The pure-loss channel."""

import math

import pytest
import torch

from _ref import coherent_ket, random_rho
from cvqnn import channels, measure, states
from cvqnn.states import State

C128 = torch.complex128


def _mixed(rho):
    return State(rho, 1, mixed=True)


def test_single_photon_regression(dev):
    # The old LossChannel returned trace 1.10 and a non-Hermitian matrix here.
    rho = torch.zeros(4, 4, dtype=C128, device=dev)
    rho[1, 1] = 1
    out = channels.apply_loss(_mixed(rho), 0.75).data
    want = torch.diag(torch.tensor([0.25, 0.75, 0, 0], dtype=C128, device=dev))
    assert torch.allclose(out, want, atol=1e-14)


def test_matches_kraus_sum(dev, gen):
    d, t = 7, 0.6
    rho = random_rho(d, generator=gen, device=dev)
    e = channels.kraus_operators(t, d).to(dev)
    want = torch.einsum("lia,ab,ljb->ij", e, rho, e.conj())
    assert torch.allclose(channels.apply_loss(_mixed(rho), t).data, want, atol=1e-12)


@pytest.mark.parametrize("t", [0.0, 0.3, 0.9, 1.0])
def test_trace_hermiticity_positivity(dev, gen, t):
    rho = random_rho(8, generator=gen, device=dev)
    out = channels.apply_loss(_mixed(rho), t).data
    assert abs(torch.trace(out).real.item() - 1) < 1e-12
    assert torch.allclose(out, out.mH, atol=1e-13)
    assert torch.linalg.eigvalsh(out).min().item() > -1e-12


def test_coherent_state_shrinks(dev):
    d, alpha, t = 30, 1.1 - 0.4j, 0.64
    rho = coherent_ket(alpha, d, dev)
    out = channels.apply_loss(State(rho, 1), t).data  # a pure input is turned into rho first
    beta = coherent_ket(math.sqrt(t) * alpha, d, dev)
    assert torch.allclose(out, beta[:, None] * beta.conj()[None, :], atol=1e-10)


def test_photon_number_and_composition(dev, gen):
    rho = random_rho(9, generator=gen, device=dev)
    s = _mixed(rho)
    once = channels.apply_loss(s, 0.42)
    assert abs(measure.mean_photons(once).item() - 0.42 * measure.mean_photons(s).item()) < 1e-12
    twice = channels.apply_loss(channels.apply_loss(s, 0.7), 0.6)
    assert torch.allclose(twice.data, once.data, atol=1e-12)


def test_loss_on_one_mode_of_two(dev, gen):
    d = 5
    a = coherent_ket(0.5, d, dev)
    b = coherent_ket(-0.4 + 0.3j, d, dev)
    s = states.to_mixed(State(a[:, None] * b[None, :], 2))
    out = channels.apply_loss(s, 0.5, mode=1)
    rho_b = channels.apply_loss(State(b, 1), 0.5).data
    want = torch.einsum("ik,jl->ijkl", a[:, None] * a.conj()[None, :], rho_b)
    assert torch.allclose(out.data, want, atol=1e-12)


def test_batched_transmissivity(dev, gen):
    rho = random_rho(6, generator=gen, device=dev)
    s = State(rho.expand(3, 6, 6).clone(), 1, mixed=True)
    t = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float64, device=dev)
    out = channels.apply_loss(s, t).data
    for i in range(3):
        assert torch.allclose(out[i], channels.apply_loss(_mixed(rho), t[i]).data, atol=1e-12)


def test_gradient_in_transmissivity_is_finite_at_one():
    t = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    c = channels.loss_coefficients(t, 5)
    c.sum().backward()
    assert torch.isfinite(t.grad)
