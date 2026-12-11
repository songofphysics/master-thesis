"""Gate matrices in a truncated Fock space.

Every function here returns the matrix of a gate restricted to the first
``cutoff`` Fock states, |0>, |1>, ..., |cutoff-1>.  The important word is
*restricted*: we compute the exact matrix elements <m|U|n> of the infinite
dimensional gate and keep the block with m, n < cutoff.  We never take the
matrix exponential of a truncated generator, because that is a different
(and always unitary) matrix that hides how much of the state has left the
truncated space.  With exact elements the norm of a state drops when
amplitude leaks past the cutoff, and that drop can be measured
(:func:`cvqnn.measure.leakage`) and penalised.

Conventions (hbar = 1)
    x = (a + a^dag)/sqrt(2),  p = (a - a^dag)/(i sqrt(2)),  [x, p] = i
    D(alpha)    = exp(alpha a^dag - conj(alpha) a),  shifts <x> by sqrt(2) Re(alpha)
    S(r, phi)   = exp((conj(z) a^2 - z a^dag^2)/2),  z = r e^{i phi},  squeezes x for phi = 0
    R(phi)      = exp(i phi n)
    K(kappa)    = exp(i kappa n^2)
    V(gamma)    = exp(i gamma x^3 / 3),   p -> p + gamma x^2
    BS(th, phi) = exp(th (e^{i phi} a b^dag - e^{-i phi} a^dag b)),
                  a -> cos(th) a - e^{-i phi} sin(th) b,  b -> e^{i phi} sin(th) a + cos(th) b

Batching
    Gate parameters may be tensors of any shape P (one value per model,
    per layer, per data point, ...).  A single-mode gate then has shape
    (*P, cutoff, cutoff) and a two-mode gate (*P, d, d, d, d), indexed
    [out_a, out_b, in_a, in_b].

Precision
    Matrices are built in complex128 whatever the state precision is.  The
    recurrences below subtract numbers of similar size, and the cost of
    building a d x d matrix per model is negligible next to applying it to
    hundreds of states.  The apply functions in :mod:`cvqnn.states` cast
    the result to the precision of the state.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch

GATE_DTYPE = torch.complex128
_REAL = torch.float64


def _real(x, device=None) -> torch.Tensor:
    """A float64 tensor (keeps autograd if ``x`` already is a tensor)."""
    if isinstance(x, torch.Tensor):
        return x.to(_REAL)
    return torch.as_tensor(x, dtype=_REAL, device=device)


def _pair(a, b):
    """Two parameters as broadcast float64 tensors on the device of whichever is a tensor."""
    dev = a.device if isinstance(a, torch.Tensor) else (b.device if isinstance(b, torch.Tensor) else None)
    return torch.broadcast_tensors(_real(a, dev), _real(b, dev))


def _arange(cutoff: int, device) -> torch.Tensor:
    return torch.arange(cutoff, dtype=_REAL, device=device)


# ---------------------------------------------------------------------------
# Fixed operators


def annihilation(cutoff: int, device=None) -> torch.Tensor:
    """a, with <n-1|a|n> = sqrt(n)."""
    return torch.diag(torch.sqrt(torch.arange(1, cutoff, dtype=_REAL, device=device)), 1).to(GATE_DTYPE)


def number(cutoff: int, device=None) -> torch.Tensor:
    """n = a^dag a (diagonal)."""
    return torch.diag(_arange(cutoff, device)).to(GATE_DTYPE)


def quadrature_x(cutoff: int, device=None) -> torch.Tensor:
    """x = (a + a^dag)/sqrt(2)."""
    a = annihilation(cutoff, device)
    return (a + a.mH) / math.sqrt(2)


def quadrature_p(cutoff: int, device=None) -> torch.Tensor:
    """p = (a - a^dag)/(i sqrt(2))."""
    a = annihilation(cutoff, device)
    return (a - a.mH) / (1j * math.sqrt(2))


# ---------------------------------------------------------------------------
# Diagonal gates


def rotation(phi, cutoff: int) -> torch.Tensor:
    """R(phi) = exp(i phi n)."""
    phi = _real(phi)
    n = _arange(cutoff, phi.device)
    return torch.diag_embed(torch.exp(1j * phi[..., None] * n))


def kerr(kappa, cutoff: int) -> torch.Tensor:
    """K(kappa) = exp(i kappa n^2).

    On a coherent state the Kerr gate turns the mean amplitude by an angle
    that grows with the photon number.  Since K^dag a K = e^{i kappa (2n+1)} a,
        <K^dag a K> = alpha e^{i kappa} exp(|alpha|^2 (e^{2 i kappa} - 1)),
    so for small kappa the phase-space point (x, p) turns by about
    +kappa (1 + x^2 + p^2) (with |alpha|^2 = (x^2 + p^2)/2).  That is the
    classical limit the quantum-inspired network uses.
    """
    kappa = _real(kappa)
    n = _arange(cutoff, kappa.device)
    return torch.diag_embed(torch.exp(1j * kappa[..., None] * n**2))


# ---------------------------------------------------------------------------
# Displacement and squeezing: exact matrix elements from recurrences


def displacement(re, im, cutoff: int) -> torch.Tensor:
    """D(alpha) with alpha = re + i im, exact elements <m|D|n> for m, n < cutoff.

    Column 0 is the coherent state, <m|D|0> = e^{-|alpha|^2/2} alpha^m / sqrt(m!).
    The other columns follow from D a^dag = (a^dag - conj(alpha)) D:
        <m|D|n> = ( sqrt(m) <m-1|D|n-1> - conj(alpha) <m|D|n-1> ) / sqrt(n).
    """
    re, im = _pair(re, im)
    alpha = torch.complex(re, im)
    device = alpha.device
    sqrt_m = torch.sqrt(_arange(cutoff, device))

    # column 0, one entry at a time (alpha^m by repeated products keeps
    # autograd well defined at alpha = 0)
    entry = torch.exp(-0.5 * (re**2 + im**2)).to(GATE_DTYPE)
    col = [entry]
    for m in range(1, cutoff):
        entry = entry * alpha / math.sqrt(m)
        col.append(entry)
    cols = [torch.stack(col, dim=-1)]

    conj_alpha = alpha.conj()[..., None]
    for n in range(1, cutoff):
        prev = cols[-1]
        up = torch.cat([torch.zeros_like(prev[..., :1]), sqrt_m[1:] * prev[..., :-1]], dim=-1)  # sqrt(m) prev[m-1]
        cols.append((up - conj_alpha * prev) / math.sqrt(n))
    return torch.stack(cols, dim=-1)  # [..., m, n]


def squeezing(r, phi, cutoff: int) -> torch.Tensor:
    """S(r, phi) = exp((conj(z) a^2 - z a^dag^2)/2), z = r e^{i phi}, exact elements.

    Column 0 is the squeezed vacuum,
        <2k|S|0> = sqrt(sech r) (-e^{i phi} tanh r)^k sqrt((2k)!) / (2^k k!),
    and the other columns follow from the recurrence used in The Walrus
    (Quesada et al.):
        <m|S|n> = sqrt((n-1)/n) e^{-i phi} tanh(r) <m|S|n-2>
                + sqrt(m/n) sech(r) <m-1|S|n-1>.
    """
    r, phi = _pair(r, phi)
    device = r.device
    sqrt_m = torch.sqrt(_arange(cutoff, device))
    t = torch.exp(1j * phi) * torch.tanh(r)  # e^{i phi} tanh r
    sech = (1.0 / torch.cosh(r)).to(GATE_DTYPE)
    r00, r01, r11 = -t, sech, t.conj()

    zero = torch.zeros_like(t)
    col = [torch.sqrt(sech)]
    for m in range(1, cutoff):
        col.append(zero if m % 2 else math.sqrt((m - 1) / m) * r00 * col[m - 2])
    cols = [torch.stack(col, dim=-1)]

    for n in range(1, cutoff):
        prev = cols[-1]
        up = torch.cat([torch.zeros_like(prev[..., :1]), sqrt_m[1:] * prev[..., :-1]], dim=-1)
        new = r01[..., None] * up / math.sqrt(n)
        if n >= 2:
            new = new + math.sqrt((n - 1) / n) * r11[..., None] * cols[-2]
        cols.append(new)
    return torch.stack(cols, dim=-1)


# ---------------------------------------------------------------------------
# Cubic phase: a function of x, computed in the eigenbasis of x


@lru_cache(maxsize=32)
def _x_eigensystem(size: int, device: torch.device):
    """Eigenvalues and (real) eigenvectors of the truncated x in a space of ``size`` Fock states.

    These are the Gauss-Hermite nodes and the normalised Hermite functions
    at the nodes, so f(x) built from them is a Gauss-Hermite quadrature of
    the exact matrix elements <m|f(x)|n>, which converges fast as ``size``
    grows for the low Fock states we keep.
    """
    x = quadrature_x(size, device).real
    lam, q = torch.linalg.eigh(x)
    return lam, q


def default_internal_cutoff(cutoff: int) -> int:
    """How many Fock states the cubic phase gate is computed in before truncation."""
    return max(4 * cutoff, cutoff + 40)


def cubic_phase(gamma, cutoff: int, internal_cutoff: int | None = None) -> torch.Tensor:
    """V(gamma) = exp(i gamma x^3 / 3), truncated to ``cutoff``.

    x^3 is unbounded, so there is no finite recurrence.  We diagonalise x in
    a larger space (``internal_cutoff`` states, see :func:`default_internal_cutoff`),
    apply the phase e^{i gamma lambda^3/3} to each eigenvalue, and keep the
    top-left cutoff x cutoff block.  test_fock.py checks that this block has
    converged.
    """
    gamma = _real(gamma)
    size = internal_cutoff or default_internal_cutoff(cutoff)
    lam, q = _x_eigensystem(size, gamma.device)
    qd = q[:cutoff].to(GATE_DTYPE)  # rows: Fock index, columns: eigenvector
    phase = torch.exp(1j * gamma[..., None] * lam**3 / 3)  # (*P, size)
    return (qd * phase[..., None, :]) @ qd.mT


# ---------------------------------------------------------------------------
# Beamsplitter: exact, because it conserves the total photon number


@lru_cache(maxsize=32)
def _beamsplitter_index(cutoff: int, device: torch.device):
    """Index arrays that place sector blocks into the d^4 tensor U[m, n, p, q]."""
    d = cutoff
    m, n, p, q = torch.meshgrid(*(torch.arange(d, device=device),) * 4, indexing="ij")
    keep = (m + n) == (p + q)
    flat = torch.arange(d**4, device=device).reshape(d, d, d, d)[keep]
    return (m + n)[keep], m[keep], p[keep], flat


def beamsplitter(theta, phi, cutoff: int) -> torch.Tensor:
    """BS(theta, phi) on two modes, shape (*P, d, d, d, d) indexed [out_a, out_b, in_a, in_b].

    The beamsplitter keeps the total photon number N = n_a + n_b, so it is a
    direct sum of (N+1) x (N+1) blocks on the states |k, N-k>.  Each block is
    finite, so its matrix exponential is exact.  We exponentiate the blocks
    for N = 0 .. 2(d-1) (all padded to the same size, which only adds
    identity entries we never read) and keep the elements with both photon
    numbers below the cutoff.
    """
    theta, phi = _pair(theta, phi)
    d = cutoff
    size = 2 * d - 1
    device = theta.device
    big_n = _arange(size, device)[:, None]  # sector N (rows of these tables)
    k = _arange(size, device)[None, :]  # photons in mode a
    # a b^dag |k, N-k> = sqrt(k (N-k+1)) |k-1, N-k+1>  ->  G[k-1, k]
    up = torch.sqrt(torch.clamp(k * (big_n - k + 1), min=0)) * ((k >= 1) & (k <= big_n))
    # a^dag b |k, N-k> = sqrt((k+1)(N-k)) |k+1, N-k-1>  ->  G[k+1, k]
    down = torch.sqrt(torch.clamp((k + 1) * (big_n - k), min=0)) * (k <= big_n - 1)
    c_up = (theta * torch.exp(1j * phi))[..., None, None, None]
    c_down = (theta * torch.exp(-1j * phi))[..., None, None, None]
    gen = c_up * torch.diag_embed(up[:, 1:].to(GATE_DTYPE), offset=1) - c_down * torch.diag_embed(
        down[:, :-1].to(GATE_DTYPE), offset=-1
    )
    blocks = torch.linalg.matrix_exp(gen)  # (*P, sector, size, size)

    sector, m_idx, p_idx, flat = _beamsplitter_index(d, device)
    values = blocks[..., sector, m_idx, p_idx]
    u = values.new_zeros(*values.shape[:-1], d**4).index_copy(-1, flat, values)
    return u.reshape(*values.shape[:-1], d, d, d, d)
