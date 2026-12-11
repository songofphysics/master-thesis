"""What we read out of a state: quadrature moments, photon numbers, leakage,
fidelities, and homodyne outcomes (exact, or with finite shot noise)."""

from __future__ import annotations

import math

import torch

from . import fock
from .states import State, norm, reduced


def leakage(state: State) -> torch.Tensor:
    """1 - Tr rho: the probability that has left the truncated Fock space."""
    return 1.0 - norm(state)


def expectation(state: State, op: torch.Tensor, mode: int = 0, normalise: bool = True) -> torch.Tensor:
    """Tr(op rho_mode), real part, per batch entry.

    With ``normalise`` (the default) the result is divided by Tr rho, i.e.
    it is the expectation value *given* that the state stayed inside the
    truncated space.  Leakage itself is reported separately by :func:`leakage`
    and penalised in training, never hidden by renormalising the state.
    """
    rho = reduced(state, mode)
    val = torch.einsum("...ij,...ji->...", op.to(device=rho.device, dtype=rho.dtype), rho).real
    if normalise:
        val = val / torch.diagonal(rho, dim1=-2, dim2=-1).sum(-1).real
    return val


def quad_mean(state: State, mode: int = 0, which: str = "x") -> torch.Tensor:
    """<x> or <p>."""
    op = fock.quadrature_x(state.cutoff) if which == "x" else fock.quadrature_p(state.cutoff)
    return expectation(state, op, mode)


def quad_var(state: State, mode: int = 0, which: str = "x") -> torch.Tensor:
    """Var(x) or Var(p)."""
    op = fock.quadrature_x(state.cutoff) if which == "x" else fock.quadrature_p(state.cutoff)
    # <x^2> from the square of the infinite matrix restricted to the cutoff:
    # (x_trunc)^2 is wrong only in its last diagonal element, so build x^2
    # from one extra Fock state and cut.
    big = fock.quadrature_x(state.cutoff + 1) if which == "x" else fock.quadrature_p(state.cutoff + 1)
    sq = (big @ big)[: state.cutoff, : state.cutoff]
    mean = expectation(state, op, mode)
    return expectation(state, sq, mode) - mean**2


def mean_photons(state: State, mode: int = 0) -> torch.Tensor:
    return expectation(state, fock.number(state.cutoff), mode)


def fidelity(state: State, target_ket: torch.Tensor) -> torch.Tensor:
    """<phi|rho|phi> (or |<phi|psi>|^2) with a pure target, flattened over all modes.

    ``target_ket`` has the pure-state layout and broadcasts against the batch.
    """
    n = state.n_modes
    d = state.cutoff
    dim = d**n
    phi = target_ket.reshape(*target_ket.shape[: target_ket.dim() - n], dim).to(state.data.dtype)
    if not state.mixed:
        psi = state.data.reshape(*state.batch_shape, dim)
        return (phi.conj() * psi).sum(-1).abs() ** 2
    rho = state.data.reshape(*state.batch_shape, dim, dim)
    return torch.einsum("...i,...ij,...j->...", phi.conj(), rho, phi).real


# ---------------------------------------------------------------------------
# Homodyne detection


def hermite_functions(cutoff: int, x: torch.Tensor) -> torch.Tensor:
    """<x|n> for n < cutoff at the points x, shape (cutoff, *x.shape), float64.

    <x|n> = pi^(-1/4) H_n(x) e^(-x^2/2) / sqrt(2^n n!), computed with the stable
    three-term recurrence psi_{n+1} = sqrt(2/(n+1)) x psi_n - sqrt(n/(n+1)) psi_{n-1}.
    """
    x = x.to(torch.float64)
    psi = [math.pi**-0.25 * torch.exp(-0.5 * x**2)]
    if cutoff > 1:
        psi.append(math.sqrt(2.0) * x * psi[0])
    for n in range(1, cutoff - 1):
        psi.append(math.sqrt(2.0 / (n + 1)) * x * psi[n] - math.sqrt(n / (n + 1)) * psi[n - 1])
    return torch.stack(psi)


def homodyne_density(state: State, grid: torch.Tensor, mode: int = 0) -> torch.Tensor:
    """Probability density of an x measurement, <x|rho|x>, on ``grid``: shape (*batch, len(grid))."""
    rho = reduced(state, mode).to(torch.complex128)
    h = hermite_functions(state.cutoff, grid.to(rho.device)).to(torch.complex128)  # (d, G)
    return torch.einsum("mg,...mn,ng->...g", h, rho, h).real


def shot_noise(mean: torch.Tensor, var: torch.Tensor, shots: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """The average of ``shots`` homodyne outcomes, in the Gaussian (central limit) approximation.

    mean + sqrt(var / shots) * N(0, 1), written so that gradients flow
    through mean and var (the reparametrisation trick).  Good when shots is
    large, which is the regime we use it in; :func:`sample_homodyne` draws
    exact outcomes for checking it.
    """
    z = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
    return mean + z * torch.sqrt(torch.clamp(var, min=0) / shots)


@torch.no_grad()
def sample_homodyne(
    state: State, shots: int, mode: int = 0, generator: torch.Generator | None = None, lim: float = 8.0, points: int = 4001
) -> torch.Tensor:
    """Exact x outcomes, shape (*batch, shots), by inverse transform sampling on a fine grid."""
    grid = torch.linspace(-lim, lim, points, dtype=torch.float64, device=state.data.device)
    dens = torch.clamp(homodyne_density(state, grid, mode), min=0)
    cdf = torch.cumsum(dens, -1)
    cdf = cdf / cdf[..., -1:]
    u = torch.rand(*cdf.shape[:-1], shots, generator=generator, device=cdf.device, dtype=cdf.dtype)
    idx = torch.searchsorted(cdf.contiguous(), u).clamp(max=points - 1)
    return grid[idx]
