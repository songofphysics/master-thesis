"""Reference constructions for the tests: brute-force matrix exponentials in
a big Fock space, analytic coherent states, random states."""

import math

import torch

from cvqnn import fock

C128 = torch.complex128


def big_expm_single(generator_of_a, cutoff: int, big: int = 120) -> torch.Tensor:
    """exp(G(a)) computed with ``big`` Fock states, then cut to ``cutoff``."""
    a = fock.annihilation(big)
    return torch.linalg.matrix_exp(generator_of_a(a))[:cutoff, :cutoff]


def coherent_ket(alpha: complex, cutoff: int, device=None) -> torch.Tensor:
    m = torch.arange(cutoff, dtype=torch.float64)
    logfact = torch.lgamma(m + 1)
    amp = torch.exp(-0.5 * abs(alpha) ** 2 - 0.5 * logfact).to(C128) * torch.tensor(alpha, dtype=C128) ** m.to(C128)
    return amp.to(device)


def random_ket(shape, generator=None, device=None, dtype=C128) -> torch.Tensor:
    re = torch.randn(*shape, generator=generator, dtype=torch.float64, device=device)
    im = torch.randn(*shape, generator=generator, dtype=torch.float64, device=device)
    k = torch.complex(re, im)
    n = k.abs().pow(2).reshape(-1).sum().sqrt()
    return (k / n).to(dtype)


def random_rho(d: int, rank: int = 3, generator=None, device=None) -> torch.Tensor:
    vecs = [random_ket((d,), generator, device) for _ in range(rank)]
    w = torch.rand(rank, generator=generator, dtype=torch.float64, device=device)
    w = w / w.sum()
    return sum(wi * v[:, None] * v.conj()[None, :] for wi, v in zip(w, vecs))


def poisson_cdf(k: int, lam: float) -> float:
    return sum(math.exp(-lam) * lam**j / math.factorial(j) for j in range(k + 1))
