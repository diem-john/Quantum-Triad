# Phase 1 — Foundation implementation and workstation validation

Status: Phase 1 technical acceptance passed on 2026-12-21. Both GPU
preflight profiles and both dependency checks passed on the workstation;
reference tests 40/40 and CUDA-Q parity tests 8/8 passed. GitHub core and
reference jobs passed. Approval Gate 2 was granted on 2026-12-21.
Phase 2 implementation was subsequently approved on 2026-12-21; see
[Phase 2 data preparation](PHASE_2_DATA_PREPARATION.md).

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

## First workstation run (2026-12-21)

Commit tested: 77bdd6052d3335af30eea7c564d12becf6dfa024. Python 3.11.18,
CUDA_VISIBLE_DEVICES=2, driver 550.54.14. The reference preflight at
06:45 UTC passed all three probes (core, reference, torch_gpu), including
a finite two-qubit expectation vector, symmetric unit-diagonal PSD fidelity
Gram matrix, and actual Torch CUDA arithmetic on one visible RTX 2080 Ti.
GitHub BarbeQ Validation also completed successfully on that commit.

The CUDA-Q install replaced Torch's required nvidia-cusparse-cu12
12.3.1.170 with 12.5.10.65; pip check then reported the exact incompatibility.
The following preflight at 06:56 UTC passed core but failed reference,
torch_gpu (undefined nvJitLink symbol) and cudaq (RandomState.standard_normal
does not accept dtype). Pytest discovered 31 items but stopped on two
collection errors. No workstation full-suite result or CUDA-Q GPU result
is available yet. No performance or noise conclusions can be drawn.

Remediation: preserve the working GPU Torch version, isolate CUDA-Q in
barbeq_cudaq with the CPU Torch wheel, and keep the exact RandomState
sequence used in the PennyLane implementation by removing the unsupported
dtype argument. Preflight now requires only the GPU relevant to the
selected profile. The parity suite explicitly checks identical initialized
weights as well as equivalent numerical circuit output.

## Recovery procedure

For the affected barbeq_final environment only, remove the CUDA-Q packages
newly introduced by the optional install and restore the exact cuSPARSE
version specified by Torch. Keep the preflight reports for provenance.

```bash
conda activate barbeq_final
python -m pip uninstall -y cudaq cuda-quantum-cu12 cudaq-logical \
    cudensitymat-cu12 cupy-cuda12x custatevec-cu12 cutensor-cu12 \
    cutensornet-cu12 astpretty fastrlock
python -m pip install nvidia-cusparse-cu12==12.3.1.170
python -m pip check
CUDA_VISIBLE_DEVICES=2 python -m scripts.preflight --profile reference --require-gpu
CUDA_VISIBLE_DEVICES=2 python -m pytest tests/ -v -rs --ignore=tests/test_qkn_cudaq_parity.py
```

Then follow the README to create and validate barbeq_cudaq. Stop on errors;
do not alter other environments or system drivers.

## Corrected workstation revalidation (2026-12-21)

Tested commit: 473b0341611767d6f8675394cbf412158af55306. Both profiles
are isolated in distinct Python 3.11.18 environments, with physical GPU 2
selected through CUDA_VISIBLE_DEVICES=2. Reviewed original successful
preflight JSON is retained for reproducibility:

- [Reference GPU preflight, 07:05 UTC](validation/phase1/20261221T070527-200a36cf.json):
  3/3 probes passed; torch 2.6.0+cu124, CUDA 12.4,
  cuSPARSE 12.3.1.170, one RTX 2080 Ti visible. CUDA-Q not installed.
- [CUDA-Q GPU preflight, 07:50 UTC](validation/phase1/20261221T075009-2799748f.json):
  3/3 probes passed; torch 2.6.0+cpu, CUDA-Q 0.16.0, cuSPARSE 12.5.10.65,
  nvJitLink 12.9.86, CUDA runtime wheel 12.9.79; NVIDIA target requested,
  one GPU visible. The CUDA runtime wheel is distinct from the reported
  system CUDA toolkit version.

The three-qubit GPU sample expectation vector was
[0.2730467701330781, -0.5915459590032697, 0.48133876640349627] versus the
PennyLane reference [0.27304683466797997, -0.5915459770416653,
0.48133877131789016]. Maximum absolute error 6.453490186686395e-08,
within the configured tolerance. Temporal output shape [1, 1, 3, 1]
and progress contract passed. This is ideal-circuit agreement, not a
noise or speedup benchmark.

User terminal output: tests/test_qkn_cudaq_parity.py, 8 passed in 4.98 s.
Includes two- and three-qubit StronglyEntangling and BasicEntangler
cases, initialized weight equality, temporal output, backend factory
and invalid-backend checks. The numerical parity tests in this suite use
the qpp-cpu target; the separate preflight exercises the NVIDIA GPU.

[GitHub Actions run 50747632198](https://github.com/diem-john/Quantum-Triad/actions/runs/50747632198)
on the same commit completed successfully (core and CPU reference jobs,
including pip check, non-CUDA-Q pytest and two legacy-fixture smoke
benchmarks). This does not substitute for the user workstation's own
reference pytest or dependency checks.

## Final workstation acceptance (2026-12-21)

The researcher subsequently supplied the remaining terminal output. Both
environments returned "No broken requirements found." The reference suite
collected 40 tests and passed all 40 in 22.08 s (CUDA-Q parity module
excluded); the separately reported CUDA-Q suite passed all 8 in 4.98 s.
The two non-overlapping suites therefore passed 48/48 tests in total,
with no failures or skips reported. The 27.06 s sum is test execution
time across separate sessions, not an end-to-end benchmark.

[Structured test evidence](validation/phase1/workstation_test_results.json)
records the extracted test IDs, counts and dependency checks without
personal shell paths. The pytest output itself does not print a Git SHA;
the preflight reports establish the corrected code SHA in this validation
sequence. All defined Phase 1 technical criteria are satisfied.

Only physical GPU 2 was exercised; GPUs 0 and 1 are inventoried, not
runtime-validated. No model training, final dataset construction or
simulated-noise experiments have been conducted in this phase. Passing
unit tests do not establish final predictive accuracy or quantum advantage.
Phase 2 data reconstruction awaits researcher approval.

## Workstation acceptance criteria

Follow README steps in order. Verify package installs and pip check separately in the two environments.
Require the reference GPU preflight and all non-CUDA-Q tests in barbeq_final;
require CUDA-Q GPU preflight and CPU-target parity tests in barbeq_cudaq. Do not change system driver or LAST environments. If a stage fails,
report the error and stop before progressing. Preserve the preflight JSON
and versions for reproducibility.

The current app retains legacy stateful orchestration; headless data
extraction, immutable run manifests/checkpoint scheduling, actual model
optimization, fidelity CUDA-Q migration and all simulated noise channels
remain planned work, not completed functionality. No actual quantum-noise
training or test has been run yet. Phase 2 starts only with researcher approval after environment acceptance;
final experiments require the frozen dataset approval.
