# Quantum-inspired neural networks in phase space

Code for the master thesis *Quantum-Inspired Neural Networks in Phase Space*
(Sangeet Srinivasan, University of Cologne, 2025): continuous-variable (CV)
quantum neural networks, simulated in a truncated Fock space, against
classical networks that copy their phase-space operations.

The code is being rewritten in steps (PyTorch, GPU when it helps). This
README grows with it. **Status: step 1 of 5, the Fock-space core.**

## Layout

```
src/cvqnn/      the library
  fock.py       exact gate matrices: displacement, squeezing, rotation, Kerr, cubic phase, beamsplitter
  states.py     batched pure and mixed multimode states, applying gates
  channels.py   photon loss (exact on the truncated space)
  measure.py    quadrature moments, leakage, fidelity, homodyne outcomes, shot noise
  device.py     CPU/GPU choice, precision, seeding
test/           correctness tests (pytest)
scripts/        one script per figure (from step 3)
legacy/         the original TensorFlow code, notebooks, results and notes
```

## Install and test

From bash (Git Bash on Windows):

```bash
bash setup.sh          # installs only what is missing, under D:\Software (or ~/Software)
bash run.sh test       # the tests, and again on the GPU if there is one
```

## Conventions

hbar = 1, x = (a + a†)/√2, p = (a − a†)/(i√2). A data point x is encoded as
D(x/√2) S(r)|0>, so <x> = x before the first layer. Gate definitions are at
the top of `src/cvqnn/fock.py`.

Gates are the exact matrix elements of the infinite-dimensional operators,
restricted to the first `cutoff` Fock states. They are not matrix
exponentials of truncated generators, so a state that spreads past the cutoff
loses norm, and `measure.leakage` reports how much.
