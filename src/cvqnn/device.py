"""Choosing where to compute (CPU or GPU), in what precision, and seeding.

Every function in this package takes its tensors from the caller and never
moves them, so the device is decided once, here, at the top of a script.
"""

from __future__ import annotations

import torch

# Below this many state entries per layer (models x data points x d^2 for one mode) the GPU loses to the
# CPU, because each update step is a handful of tiny kernel launches.  Measured
# with scripts/benchmark.py; see README "Timings".
GPU_MIN_WORK = 2**16  # first guess; set from scripts/benchmark.py (step 5)


def gpu_available() -> bool:
    """True if PyTorch can use an NVIDIA GPU."""
    return torch.cuda.is_available()


def select_device(choice: str = "auto", work: int | None = None) -> torch.device:
    """Turn a command-line ``--device`` value into a :class:`torch.device`.

    choice : "cpu", "gpu" (or "cuda") or "auto".
    work   : rough size of one batched layer (models x data points x d^2 per mode).  With
             ``auto``, the GPU is chosen only when it is available *and* the
             work is large enough for it to pay off.
    """
    choice = choice.lower()
    if choice == "cpu":
        return torch.device("cpu")
    if choice in ("gpu", "cuda"):
        if not gpu_available():
            raise RuntimeError(
                "--device gpu was requested, but PyTorch sees no usable NVIDIA GPU. "
                "Check `nvidia-smi`, and that the CUDA build of PyTorch is installed (bash setup.sh)."
            )
        return torch.device("cuda")
    if choice != "auto":
        raise ValueError(f"unknown device {choice!r}; use cpu, gpu or auto")
    if gpu_available() and (work is None or work >= GPU_MIN_WORK):
        return torch.device("cuda")
    return torch.device("cpu")


def parse_dtype(name: str) -> torch.dtype:
    """The complex state precision: "complex64" (also "c64", "float32", "f32") or
    "complex128" (also "c128", "float64", "f64").  Gate matrices are always
    built in complex128 and cast (see cvqnn.fock)."""
    c64, c128 = torch.complex64, torch.complex128
    table = {"complex64": c64, "c64": c64, "float32": c64, "f32": c64,
             "complex128": c128, "c128": c128, "float64": c128, "f64": c128}
    try:
        return table[name.lower()]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}; use complex64 or complex128") from None


def make_generator(seed: int, device: torch.device) -> torch.Generator:
    """A seeded random number generator living on ``device``.

    The CPU and the GPU use different generator algorithms, so the same seed
    gives *statistically* equivalent but not identical random numbers on the
    two devices.
    """
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def synchronize(device: torch.device) -> None:
    """Wait for the GPU to finish (needed for honest timings)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def describe(device: torch.device) -> str:
    """One line naming the hardware, for logs and the README timings."""
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        return f"{p.name} ({p.total_memory / 2**30:.1f} GB, sm_{p.major}{p.minor}), PyTorch {torch.__version__}"
    return f"CPU ({torch.get_num_threads()} threads), PyTorch {torch.__version__}"
