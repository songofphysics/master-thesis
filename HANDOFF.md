# Hand-off: master-thesis rewrite, step 1 (state on 11 Dec 2026)

For Claude Code in VS Code on Song's laptop, in `D:\master-thesis`. This step
adds the Fock-space core library and its tests. Nothing here has been run yet:
the cloud side only checked that every file parses. Your job is to install,
run the tests, fix what fails, and report back.

## Ground rules (Song's)

- Song commits and pushes personally. No AI attribution in commits or files.
- Everything installed (uv, Python, venv, caches) goes under `D:\Software`,
  never C:. `setup.sh` and `run.sh` handle that; run everything through them
  from Git Bash.
- Song works in tandem with a cloud Claude thread that wrote this code. Keep
  every fix small and list it in your report (file, what, why), so the cloud
  copy can be updated before step 2.

## 1. Put the files in place

Unzip `master_thesis_step1.zip` into `D:\master-thesis` (it adds `src/`,
`test/`, `pyproject.toml`, `requirements.txt`, `setup.sh`, `run.sh`,
`.gitignore`, and replaces `README.md`).

## 2. Move the old work to legacy/ (Song approved, 11 Dec)

From Git Bash in `D:\master-thesis`:

```bash
mkdir -p legacy
git mv QNN.py benchmark.ipynb test2.ipynb test3.ipynb wigner_view.ipynb MLP_alt.ipynb legacy/
git mv main.tex ref.bib CV_QNN.pdf quantumness.png Regular_MLP_fit.png legacy/
git mv "Classical Models" "Model Histories" "Lossy Model Histories" Parameters Params images images_lossy literature legacy/
git rm -r --cached __pycache__ .ipynb_checkpoints .virtual_documents my_model.h5 2>/dev/null || true
rm -rf __pycache__ .ipynb_checkpoints .virtual_documents my_model.h5
```

If a path doesn't exist, skip it. Leave `.vscode/` alone. Don't put the
thesis PDF in the repo.

## 3. Install

```bash
bash setup.sh
```

With the GTX 1050 it should choose the CUDA 12.6 build of torch 2.14.1 and
end with "test layer on the GPU ok". If the driver is too old it falls back to
the CPU build and says so.

## 4. Test

```bash
bash run.sh test
```

Expect 50 tests per pass (the 2 in `test/test_gpu.py` compare CPU and GPU
directly, so they run whenever a GPU exists and are skipped otherwise); the
whole suite then runs again with `--device gpu`. The tests compare every gate with a brute-force matrix exponential in a
big Fock space, check the loss channel (including the single-photon case the
old code got wrong), the Kerr and cubic-phase Heisenberg pictures, coherent
and squeezed moments, homodyne statistics, and CPU vs GPU.

Where to look first if something fails:

- `test_squeezing_matches_brute_force`: a sign in the recurrence in
  `fock.squeezing` (r00 = −e^{iφ} tanh r, r01 = sech r, r11 = e^{−iφ} tanh r).
- `test_beamsplitter_*`: the sector generator in `fock.beamsplitter`
  (`up` on the superdiagonal, `down` on the subdiagonal) or the gather index.
- `test_cubic_phase_has_converged`: raise the default in
  `fock.default_internal_cutoff`, or loosen the tolerance if the difference is
  ~1e-6 and clearly shrinking with size. Say which you did.
- Device errors ("expected all tensors on the same device"): parameters given
  as Python floats are created on the CPU; `fock._pair` and the `.to(device)`
  calls in `states.py` should handle it.
- GPU complex64 tolerances in `test_gpu.py` (1e-4): report the actual
  difference before loosening.

## 5. Report back to the cloud thread

Paste:
1. the last lines of `bash setup.sh` (torch version, GPU line),
2. the pytest summaries (CPU and GPU runs),
3. every change you made, with a one-line reason.

Then Song commits (suggested message: "Step 1: PyTorch Fock-space core and tests; old code to legacy/").

## What comes next (not in this zip)

Step 2: network layers (single-mode and multimode with interferometers), the
classical twin (Kerr angle ∝ r² default, ∝ r option, vacuum-noise twin), the
trainer (many models batched, 5-fold CV, 20 % test set, leakage penalty).
Step 3: experiments and figures. Step 4: Wigner negativity, state learning.
Step 5: benchmark, README, final setup.
