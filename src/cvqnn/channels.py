"""Photon loss.

A pure-loss channel with energy transmissivity T (loss eta = 1 - T) mixes
the mode with a vacuum mode on a beamsplitter and throws the second mode
away.  Its Kraus operators are

    E_l = sqrt((1-T)^l / l!) T^(n/2) a^l ,   l = 0, 1, 2, ...

and on matrix elements this reads

    <m|E(rho)|n> = sum_l (1-T)^l T^((m+n)/2) sqrt(C(m+l, l) C(n+l, l)) <m+l|rho|n+l>.

The channel only ever lowers photon numbers, so on a truncated space it is
exact: nothing is pushed past the cutoff, and the trace is preserved to
rounding error.  We apply it in the second form, as a sum of d shifted
copies of rho, which costs O(d^3) per mode instead of the O(d^4) of the
Kraus sum.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .states import State, to_mixed

_REAL_OF = {torch.complex64: torch.float32, torch.complex128: torch.float64}


def loss_coefficients(transmissivity, cutoff: int) -> torch.Tensor:
    """c[..., l, m, n] = (1-T)^l T^((m+n)/2) sqrt(C(m+l, l) C(n+l, l)), in float64.

    Powers are built by repeated products, so the gradient with respect to
    T is finite also at T = 0 and T = 1.
    """
    t = torch.as_tensor(transmissivity, dtype=torch.float64)
    d = cutoff
    device = t.device
    idx = torch.arange(d, dtype=torch.float64, device=device)
    # sqrt of binomials C(m+l, l), table [l, m]
    l_, m_ = idx[:, None], idx[None, :]
    sqrt_binom = torch.exp(0.5 * (torch.lgamma(m_ + l_ + 1) - torch.lgamma(l_ + 1) - torch.lgamma(m_ + 1)))

    ones = torch.ones_like(t)
    sqrt_t_pow = [ones]  # T^(k/2), k = 0 .. 2d-2
    for _ in range(2 * d - 2):
        sqrt_t_pow.append(sqrt_t_pow[-1] * torch.sqrt(t))
    sqrt_t_pow = torch.stack(sqrt_t_pow, dim=-1)  # (*P, 2d-1)
    loss_pow = [ones]
    for _ in range(d - 1):
        loss_pow.append(loss_pow[-1] * (1 - t))
    loss_pow = torch.stack(loss_pow, dim=-1)  # (*P, d)

    mn = (idx[:, None] + idx[None, :]).long()  # m + n
    t_part = sqrt_t_pow[..., mn]  # (*P, d, d)
    binom = sqrt_binom[:, :, None] * sqrt_binom[:, None, :]  # [l, m, n]
    return loss_pow[..., :, None, None] * t_part[..., None, :, :] * binom


def apply_loss(state: State, transmissivity, mode: int = 0) -> State:
    """The pure-loss channel on one mode.  A pure state is turned into a mixed one first."""
    state = to_mixed(state)
    d = state.cutoff
    real = _REAL_OF[state.data.dtype]
    coef = loss_coefficients(transmissivity, d).to(device=state.data.device, dtype=real)  # (*P, l, m, n)

    ket, bra = state.ket_axis(mode), state.bra_axis(mode)
    x = state.data.movedim((ket, bra), (-2, -1))  # (*batch, other axes, d, d)
    n_other = x.dim() - state.n_batch - 2
    coef = coef.reshape(*coef.shape[:-3], *(1,) * n_other, d, d, d)  # broadcast over the other modes

    out = coef[..., 0, :, :] * x
    for l in range(1, d):
        shifted = F.pad(x[..., l:, l:], (0, l, 0, l))  # shifted[m, n] = x[m+l, n+l]
        out = out + coef[..., l, :, :] * shifted
    return State(out.movedim((-2, -1), (ket, bra)), state.n_modes, mixed=True)


def kraus_operators(transmissivity: float, cutoff: int) -> torch.Tensor:
    """The Kraus operators E_l, shape (d, d, d), for tests and for reading."""
    from .fock import annihilation, number

    t = float(transmissivity)
    a = annihilation(cutoff)
    t_half = torch.diag(torch.diagonal(number(cutoff)).real.mul(0.5 * math.log(t)).exp()).to(a.dtype) if t > 0 else None
    ops = []
    a_pow = torch.eye(cutoff, dtype=a.dtype)
    for l in range(cutoff):
        pref = math.sqrt((1 - t) ** l / math.factorial(l))
        if t_half is None:  # T = 0: only |0> survives
            e = torch.zeros(cutoff, cutoff, dtype=a.dtype)
            e[0] = a_pow[0]
            ops.append(pref * e)
        else:
            ops.append(pref * t_half @ a_pow)
        a_pow = a_pow @ a
    return torch.stack(ops)
