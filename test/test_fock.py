"""Gate matrices against brute force, analytic results and the Heisenberg picture."""

import cmath
import math

import pytest
import torch

from _ref import big_expm_single, coherent_ket, poisson_cdf
from cvqnn import fock

C128 = torch.complex128


def test_canonical_commutator():
    d = 12
    x, p = fock.quadrature_x(d), fock.quadrature_p(d)
    comm = (x @ p - p @ x)[: d - 1, : d - 1]  # the last row/column feels the cutoff
    assert torch.allclose(comm, 1j * torch.eye(d - 1, dtype=C128), atol=1e-12)


@pytest.mark.parametrize("re,im", [(0.0, 0.0), (0.7, -0.4), (-1.3, 0.9)])
def test_displacement_matches_brute_force(re, im):
    d, alpha = 14, complex(re, im)
    ref = big_expm_single(lambda a: alpha * a.mH - alpha.conjugate() * a, d)
    assert torch.allclose(fock.displacement(re, im, d), ref, atol=1e-10)


def test_displacement_column_is_coherent_state():
    alpha = 0.9 - 0.6j
    got = fock.displacement(alpha.real, alpha.imag, 20)[:, 0]
    assert torch.allclose(got, coherent_ket(alpha, 20), atol=1e-13)


def test_truncated_displacement_leaks_like_a_poisson_tail():
    # D(3)|0> has Poissonian photon numbers with mean 9; keeping 8 Fock states
    # keeps P(n <= 7).  The old expm-of-truncated-generator never lost norm.
    col = fock.displacement(3.0, 0.0, 8)[:, 0]
    assert abs(col.abs().pow(2).sum().item() - poisson_cdf(7, 9.0)) < 1e-12


@pytest.mark.parametrize("r,phi", [(0.3, 0.0), (0.8, 1.1), (-0.5, 0.4)])
def test_squeezing_matches_brute_force(r, phi):
    d, z = 14, r * cmath.exp(1j * phi)
    ref = big_expm_single(lambda a: 0.5 * (z.conjugate() * a @ a - z * a.mH @ a.mH), d, big=160)
    assert torch.allclose(fock.squeezing(r, phi, d), ref, atol=1e-9)


def test_squeezed_vacuum_photon_number():
    r = 0.8
    col = fock.squeezing(r, 0.0, 80)[:, 0]  # at 60 states the tail still costs ~2e-10
    n = torch.arange(80, dtype=torch.float64)
    assert abs((col.abs() ** 2 * n).sum().item() - math.sinh(r) ** 2) < 1e-10


def test_diagonal_gates():
    d = 9
    n = torch.arange(d, dtype=torch.float64)
    assert torch.allclose(torch.diagonal(fock.rotation(0.3, d)), torch.exp(1j * 0.3 * n))
    assert torch.allclose(torch.diagonal(fock.kerr(0.2, d)), torch.exp(1j * 0.2 * n**2))


def test_kerr_heisenberg_picture():
    # K^dag a K = e^{i kappa (2n+1)} a, so
    # <alpha| K^dag a K |alpha> = alpha e^{i kappa} exp(|alpha|^2 (e^{2 i kappa} - 1))
    d, alpha, kappa = 40, 0.8 - 0.3j, 0.15
    psi = fock.kerr(kappa, d) @ coherent_ket(alpha, d)
    got = (psi.conj() @ fock.annihilation(d) @ psi).item()
    want = alpha * cmath.exp(1j * kappa) * cmath.exp(abs(alpha) ** 2 * (cmath.exp(2j * kappa) - 1))
    assert abs(got - want) < 1e-10


def test_cubic_phase_has_converged():
    small = fock.cubic_phase(0.3, 10, internal_cutoff=80)
    large = fock.cubic_phase(0.3, 10, internal_cutoff=160)
    assert torch.allclose(small, large, atol=1e-6)


def test_cubic_phase_shears_p_by_gamma_x_squared():
    # V^dag p V = p + gamma x^2: this is the exact map the classical twin uses.
    d, gamma, alpha = 30, 0.25, 0.4 + 0.2j
    psi = coherent_ket(alpha, d)
    out = fock.cubic_phase(gamma, d) @ psi
    p = fock.quadrature_p(d)
    x_big = fock.quadrature_x(d + 1)
    x2 = (x_big @ x_big)[:d, :d]
    got = (out.conj() @ p @ out).real
    want = (psi.conj() @ (p + gamma * x2) @ psi).real
    assert abs(got - want) < 1e-6


def test_beamsplitter_matches_brute_force():
    d, theta, phi = 5, 0.7, 0.4
    big = 2 * d  # every photon-number sector up to 2(d-1) fits completely
    a1 = fock.annihilation(big)
    eye = torch.eye(big, dtype=C128)
    a, b = torch.kron(a1, eye), torch.kron(eye, a1)
    gen = theta * (cmath.exp(1j * phi) * a @ b.mH - cmath.exp(-1j * phi) * a.mH @ b)
    ref = torch.linalg.matrix_exp(gen).reshape(big, big, big, big)[:d, :d, :d, :d]
    assert torch.allclose(fock.beamsplitter(theta, phi, d), ref, atol=1e-10)


def test_beamsplitter_on_coherent_states():
    d, theta, phi = 25, 0.7, 0.4
    alpha, beta = 0.6 + 0.0j, -0.3 + 0.5j
    psi = torch.kron(coherent_ket(alpha, d), coherent_ket(beta, d))
    u = fock.beamsplitter(theta, phi, d).reshape(d * d, d * d)
    out = u @ psi
    a1 = fock.annihilation(d)
    eye = torch.eye(d, dtype=C128)
    mean_a = (out.conj() @ torch.kron(a1, eye) @ out).item()
    mean_b = (out.conj() @ torch.kron(eye, a1) @ out).item()
    t, rr = math.cos(theta), cmath.exp(1j * phi) * math.sin(theta)
    assert abs(mean_a - (t * alpha - rr.conjugate() * beta)) < 1e-8
    assert abs(mean_b - (rr * alpha + t * beta)) < 1e-8


def test_batched_parameters_give_batched_matrices():
    re = torch.linspace(-1, 1, 6).reshape(2, 3)
    u = fock.displacement(re, 0.0, 7)
    assert u.shape == (2, 3, 7, 7)
    assert torch.allclose(u[1, 2], fock.displacement(re[1, 2].item(), 0.0, 7))
    bs = fock.beamsplitter(torch.tensor([0.1, 0.5]), 0.3, 4)
    assert bs.shape == (2, 4, 4, 4, 4)
    assert torch.allclose(bs[1], fock.beamsplitter(0.5, 0.3, 4))


@pytest.mark.parametrize(
    "fn",
    [
        lambda p: fock.displacement(p[0], p[1], 6),
        lambda p: fock.squeezing(p[0], p[1], 6),
        lambda p: fock.cubic_phase(p[0], 6),
        lambda p: fock.kerr(p[0], 6),
        lambda p: fock.beamsplitter(p[0], p[1], 3),
    ],
    ids=["displacement", "squeezing", "cubic_phase", "kerr", "beamsplitter"],
)
def test_gradients(fn):
    p = torch.tensor([0.37, -0.21], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(fn, (p,))
