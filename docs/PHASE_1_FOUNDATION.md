# Phase 1 — Foundation implementation and workstation validation

Status: implementation increment complete; validation on the user's GPU
workstation is pending. Approval Gate 2 was granted on 2026-12-21.

## Verified user preflight

- Ubuntu 20.04.6, NVIDIA driver 550.54.14, CUDA Toolkit 12.4.99.
- Physical GPU indices 0, 1, 2: GeForce RTX 2080 Ti, 11264 MiB each.
- GPU 2 was least occupied during the reported check; begin there.
- Conda 24.1.2. The existing quantum_triad environment reports Python 3.10,
  PennyLane 0.42.3, Lightning 0.42.0, CUDA-Q 0.12.0.post1, NumPy 2.2.6.
- Existing lastq reports Python 3.11, Torch 2.6.0+cu124, CUDA-Q 0.16.0.
  These are installed-version observations, not evidence of joint runtime
  compatibility with the reference stack. The new environment is barbeq_final.
- Independent GPU workers are planned. Memory is not implicitly pooled.

## Implemented changes

- Replaced nonportable dependency export with core/reference/optional CUDA-Q
  profiles; preserved the exact old dependency export in legacy/.
- Archived the two old apps, processed CSV/checkpoint and duplicate CI
  workflows using their original Git blobs. Raw tracks are unchanged.
- Added clean README, candidate workstation configuration and isolated preflight
  (core imports, real reference expectation/fidelity evaluation, Torch GPU
  arithmetic, CUDA-Q target execution, numerical parity and progress contract).
- Corrected row-wise A/B scaling order and branch-width weighting. The weights
  are applied as sqrt((1-w)/d_A) and sqrt(w/d_B) after train-only
  standardization, so squared Euclidean distances use complementary average
  per-channel weights. The graph latent fusion is unchanged.
- Reject oversized and nonfinite angle vectors consistently; protect manual,
  cached and BO qubit selection against feature truncation.
- Added explicit PennyLane single-vector and circuit-drawing interface methods,
  local random seed, and CUDA-Q progress callback compatibility.
- Added regressions for feature truncation, weighting, four-model benchmark,
  PennyLane contract and 2-/3-qubit CUDA-Q parity.
- Updated CI for final-development and ignore rules for generated artifacts.

## Validation performed in the inspection environment

- All active Python files compile.
- Six new dependency-light unittest checks passed with Python 3.12.16,
  NumPy 2.3.5 and scikit-learn 1.8.0. These are not the target pinned versions.
- Preflight CLI help passed. A core probe deliberately reports failure in the
  inspection environment because NetworkX and pytest are unavailable; the
  failure JSON and nonzero exit were verified.
- Full reference, CUDA-Q, GPU and existing pytest coverage are unverified until
  user-side setup or CI completes. No model training or data regeneration done.

## Workstation acceptance criteria

Follow README steps in order. Verify package installs, pip check, reference
GPU preflight and optional CUDA-Q GPU preflight, then run the full pytest
suite. Do not change system driver or LAST environments. If a stage fails,
report the error and stop before progressing. Preserve the preflight JSON
and versions for reproducibility.

The current app retains legacy stateful orchestration; headless data
extraction, immutable run manifests/checkpoint scheduling, actual model
optimization, fidelity CUDA-Q migration and all simulated noise channels
remain planned work, not completed functionality. No actual quantum-noise
training or test has been run yet. Phase 2 starts only after environment
acceptance; final experiments require the frozen dataset approval.
