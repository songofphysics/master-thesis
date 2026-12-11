"""cvqnn: continuous-variable quantum neural networks and their quantum-inspired
classical twins, simulated in a truncated Fock space with PyTorch.

Modules
    fock      exact gate matrices (displacement, squeezing, rotation, Kerr,
              cubic phase, beamsplitter) and fixed operators
    states    batched pure and mixed multimode states, applying gates
    channels  photon loss
    measure   quadrature moments, leakage, fidelity, homodyne outcomes
    device    CPU/GPU choice, precision, seeding
"""

from . import channels, device, fock, measure, states  # noqa: F401
from .states import State  # noqa: F401

__version__ = "0.1.0"
