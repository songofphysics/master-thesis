"""Batched multimode states in a truncated Fock space, and applying gates to them.

A :class:`State` is a plain tensor plus two facts about it.

* pure:  ``data`` has shape (*batch, d, ..., d) with one axis per mode,
  data[..., n_1, ..., n_N] = <n_1 ... n_N | psi>.
* mixed: ``data`` has shape (*batch, d,...,d, d,...,d), first the ket axes
  of all modes and then the bra axes, data[..., m, n] = <m|rho|n>.

The batch axes can mean anything, typically (models, data points).  Gate
parameters broadcast against them from the right, so a state with batch
(M, N) takes gates with parameter shape (M, 1) (one gate per model, the same
for every data point) or (N,) (one per data point, e.g. the encoding) or ().

Pure states cost d^N numbers, mixed ones d^(2N), so a network stays pure
until the first loss channel and becomes mixed only then.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import fock


@dataclass
class State:
    data: torch.Tensor
    n_modes: int
    mixed: bool = False

    @property
    def cutoff(self) -> int:
        return self.data.shape[-1]

    @property
    def n_state_axes(self) -> int:
        return self.n_modes * (2 if self.mixed else 1)

    @property
    def batch_shape(self) -> torch.Size:
        return self.data.shape[: self.data.dim() - self.n_state_axes]

    @property
    def n_batch(self) -> int:
        return self.data.dim() - self.n_state_axes

    def ket_axis(self, mode: int) -> int:
        return self.n_batch + mode

    def bra_axis(self, mode: int) -> int:
        if not self.mixed:
            raise ValueError("a pure state has no bra axes")
        return self.n_batch + self.n_modes + mode


# ---------------------------------------------------------------------------
# Making states


def vacuum(n_modes: int, cutoff: int, batch_shape=(), dtype=torch.complex64, device=None) -> State:
    """|0, ..., 0> for every batch entry."""
    data = torch.zeros(*batch_shape, *(cutoff,) * n_modes, dtype=dtype, device=device)
    data[(..., *(0,) * n_modes)] = 1
    return State(data, n_modes)


def fock_state(ns, cutoff: int, batch_shape=(), dtype=torch.complex64, device=None) -> State:
    """|n_1, ..., n_N> for every batch entry."""
    ns = tuple(ns)
    data = torch.zeros(*batch_shape, *(cutoff,) * len(ns), dtype=dtype, device=device)
    data[(..., *ns)] = 1
    return State(data, len(ns))


def from_ket(ket: torch.Tensor, n_modes: int = 1) -> State:
    """Wrap a tensor that already has the pure-state layout."""
    return State(ket, n_modes)


def to_mixed(state: State) -> State:
    """|psi><psi| (no-op for a mixed state)."""
    if state.mixed:
        return state
    shape = state.data.shape
    nb, n = state.n_batch, state.n_modes
    flat = state.data.reshape(*shape[:nb], -1)
    rho = flat[..., :, None] * flat.conj()[..., None, :]
    return State(rho.reshape(*shape[:nb], *shape[nb:], *shape[nb:]), n, mixed=True)


# ---------------------------------------------------------------------------
# Applying matrices to state axes


def _matmul_on_axes(data: torch.Tensor, u: torch.Tensor, axes: tuple[int, ...], n_batch: int) -> torch.Tensor:
    """Contract ``u`` (*P, D, D) with the given state axes (D = d^len(axes)).

    The axes are moved next to the batch axes and the remaining state axes
    are flattened, so the product is a single batched (D x D) @ (D x rest)
    matmul.  This keeps the broadcast copy of ``u`` at batch x D^2 numbers
    instead of batch x D^2 x rest.
    """
    k = len(axes)
    dest = tuple(range(n_batch, n_batch + k))
    moved = data.movedim(axes, dest)
    shape = moved.shape
    lead, block, rest = shape[:n_batch], shape[n_batch : n_batch + k], shape[n_batch + k :]
    dim = 1
    for s in block:
        dim *= s
    x = moved.reshape(*lead, dim, -1)
    y = u.to(data.dtype) @ x
    return y.reshape(*lead, *block, *rest).movedim(dest, axes)


def apply_single(state: State, u: torch.Tensor, mode: int = 0) -> State:
    """U on one mode: psi -> U psi, or rho -> U rho U^dag.  ``u`` has shape (*P, d, d)."""
    data = _matmul_on_axes(state.data, u, (state.ket_axis(mode),), state.n_batch)
    if state.mixed:
        data = _matmul_on_axes(data, u.conj(), (state.bra_axis(mode),), state.n_batch)
    return State(data, state.n_modes, state.mixed)


def apply_two(state: State, u: torch.Tensor, mode_a: int, mode_b: int) -> State:
    """A two-mode gate, ``u`` with shape (*P, d, d, d, d) indexed [out_a, out_b, in_a, in_b]."""
    d = state.cutoff
    u2 = u.reshape(*u.shape[:-4], d * d, d * d)
    axes = (state.ket_axis(mode_a), state.ket_axis(mode_b))
    data = _matmul_on_axes(state.data, u2, axes, state.n_batch)
    if state.mixed:
        axes = (state.bra_axis(mode_a), state.bra_axis(mode_b))
        data = _matmul_on_axes(data, u2.conj(), axes, state.n_batch)
    return State(data, state.n_modes, state.mixed)


# ---------------------------------------------------------------------------
# Convenience: the gates of a CV neural network layer, by name


def displace(state: State, re, im, mode: int = 0) -> State:
    return apply_single(state, fock.displacement(re, im, state.cutoff).to(state.data.device), mode)


def squeeze(state: State, r, phi=0.0, mode: int = 0) -> State:
    return apply_single(state, fock.squeezing(r, phi, state.cutoff).to(state.data.device), mode)


def rotate(state: State, phi, mode: int = 0) -> State:
    return apply_single(state, fock.rotation(phi, state.cutoff).to(state.data.device), mode)


def kerr(state: State, kappa, mode: int = 0) -> State:
    return apply_single(state, fock.kerr(kappa, state.cutoff).to(state.data.device), mode)


def cubic_phase(state: State, gamma, mode: int = 0, internal_cutoff: int | None = None) -> State:
    return apply_single(state, fock.cubic_phase(gamma, state.cutoff, internal_cutoff).to(state.data.device), mode)


def beamsplit(state: State, theta, phi, mode_a: int, mode_b: int) -> State:
    return apply_two(state, fock.beamsplitter(theta, phi, state.cutoff).to(state.data.device), mode_a, mode_b)


# ---------------------------------------------------------------------------
# Reductions


def norm(state: State) -> torch.Tensor:
    """<psi|psi> or Tr rho, one real number per batch entry.  Below 1 means leakage."""
    if not state.mixed:
        return (state.data.abs() ** 2).reshape(*state.batch_shape, -1).sum(-1)
    dim = state.cutoff**state.n_modes
    rho = state.data.reshape(*state.batch_shape, dim, dim)
    return torch.diagonal(rho, dim1=-2, dim2=-1).sum(-1).real


def reduced(state: State, mode: int = 0) -> torch.Tensor:
    """Reduced density matrix of one mode, shape (*batch, d, d), not renormalised."""
    nb, d = state.n_batch, state.cutoff
    if not state.mixed:
        x = state.data.movedim(state.ket_axis(mode), -1).reshape(*state.batch_shape, -1, d)
        return torch.einsum("...ri,...rj->...ij", x, x.conj())
    n = state.n_modes
    others = [m for m in range(n) if m != mode]
    order = [state.ket_axis(m) for m in others] + [state.ket_axis(mode)]
    order += [state.bra_axis(m) for m in others] + [state.bra_axis(mode)]
    x = state.data.permute(*range(nb), *order)
    rest = d ** (n - 1)
    x = x.reshape(*state.batch_shape, rest, d, rest, d)
    return torch.einsum("...aiaj->...ij", x)


def inner(state: State, target: State) -> torch.Tensor:
    """<target|psi> for pure states (complex, per batch entry)."""
    if state.mixed or target.mixed:
        raise ValueError("inner() needs two pure states; use measure.fidelity for mixed states")
    t = target.data.reshape(*target.batch_shape, -1)
    s = state.data.reshape(*state.batch_shape, -1)
    return (t.conj() * s).sum(-1)
