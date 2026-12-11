"""Applying gates to batched multimode states, pure and mixed."""

import torch

from _ref import random_ket
from cvqnn import states
from cvqnn.states import State

C128 = torch.complex128


def _random_unitary(n, gen, dev):
    q, _ = torch.linalg.qr(random_ket((n, n), gen, dev))
    return q.contiguous()  # qr returns a column-major q, which torch.kron can't view


def test_vacuum_and_norm(dev):
    s = states.vacuum(2, 5, batch_shape=(3,), dtype=C128, device=dev)
    assert s.data.shape == (3, 5, 5)
    assert torch.allclose(states.norm(s), torch.ones(3, dtype=torch.float64, device=dev))


def test_apply_single_is_kron(dev, gen):
    d = 4
    psi = random_ket((2, d, d, d), gen, dev)
    u = _random_unitary(d, gen, dev)
    out = states.apply_single(State(psi, 3), u, mode=1).data
    eye = torch.eye(d, dtype=C128, device=dev)
    full = torch.kron(torch.kron(eye, u), eye)
    want = (full @ psi.reshape(2, -1).T).T.reshape(2, d, d, d)
    assert torch.allclose(out, want, atol=1e-12)


def test_apply_two_on_non_adjacent_modes(dev, gen):
    d = 3
    psi = random_ket((d, d, d), gen, dev)
    u = _random_unitary(d * d, gen, dev).reshape(d, d, d, d)
    out = states.apply_two(State(psi, 3), u, 0, 2).data
    assert torch.allclose(out, torch.einsum("abij,iyj->ayb", u, psi), atol=1e-12)
    out = states.apply_two(State(psi, 3), u, 2, 0).data
    assert torch.allclose(out, torch.einsum("zxki,iyk->xyz", u, psi), atol=1e-12)


def _circuit(s: State, dev) -> State:
    t = lambda v: torch.tensor(v, dtype=torch.float64, device=dev)  # noqa: E731
    s = states.squeeze(s, t(0.3), t(0.2), mode=0)
    s = states.displace(s, t(0.4), t(-0.1), mode=1)
    s = states.beamsplit(s, t(0.6), t(0.3), 0, 1)
    s = states.kerr(s, t(0.1), mode=0)
    s = states.cubic_phase(s, t(0.05), mode=1)
    return states.rotate(s, t(0.7), mode=1)


def test_pure_and_mixed_paths_agree(dev):
    s = states.vacuum(2, 6, dtype=C128, device=dev)
    pure = _circuit(s, dev)
    mixed = _circuit(states.to_mixed(s), dev)
    assert mixed.mixed and mixed.data.shape == (6, 6, 6, 6)
    assert torch.allclose(states.to_mixed(pure).data, mixed.data, atol=1e-12)


def test_parameter_batch_broadcasts_from_the_right(dev):
    # batch (models=3, points=5); displacement per point, squeezing per model
    s = states.vacuum(1, 8, batch_shape=(3, 5), dtype=C128, device=dev)
    x = torch.linspace(-1, 1, 5, dtype=torch.float64, device=dev)
    r = torch.tensor([[0.1], [0.2], [0.3]], dtype=torch.float64, device=dev)
    out = states.squeeze(states.displace(s, x, 0.0), r).data
    assert out.shape == (3, 5, 8)
    for i in range(3):
        for j in range(5):
            one = states.vacuum(1, 8, dtype=C128, device=dev)
            one = states.squeeze(states.displace(one, x[j], 0.0), r[i, 0])
            assert torch.allclose(out[i, j], one.data, atol=1e-12)


def test_reduced_state_of_a_product(dev, gen):
    d = 4
    a, b = random_ket((d,), gen, dev), random_ket((d,), gen, dev)
    s = State(a[:, None] * b[None, :], 2)
    assert torch.allclose(states.reduced(s, 1), b[:, None] * b.conj()[None, :], atol=1e-12)
    assert torch.allclose(states.reduced(states.to_mixed(s), 0), a[:, None] * a.conj()[None, :], atol=1e-12)


def test_complex64_follows_complex128(dev):
    s64 = _circuit(states.vacuum(2, 6, dtype=torch.complex64, device=dev), dev)
    s128 = _circuit(states.vacuum(2, 6, dtype=C128, device=dev), dev)
    assert s64.data.dtype == torch.complex64
    assert torch.allclose(s64.data.to(C128), s128.data, atol=1e-5)


def test_gates_inside_a_unitary_sector_keep_the_norm(dev):
    # 1 photon in a 2-mode space with cutoff 3: a beamsplitter can't leak it
    s = states.fock_state((1, 0), 3, dtype=C128, device=dev)
    s = states.beamsplit(s, torch.tensor(0.9, dtype=torch.float64, device=dev), 0.2, 0, 1)
    assert abs(states.norm(s).item() - 1) < 1e-12

