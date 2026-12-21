# BarbeQ Phase 0 — Repository and Reproducibility Audit

**Audit date:** 2026-12-21 (Asia/Taipei)  
**Development branch:** `feature/barbeq-final-development`  
**Pinned starting commit:** `bdaf02ddcf94ddfd9d03a4a2b1ae81d838c71b50` on `feature/barbeq-final-validation`  
**Status:** Audit complete; cleanup and environment reconstruction await Gate 2 approval.

## Scope and evidence

Inventoried all 38 tracked files at the pinned starting commit: 23 Python sources/tests, five research documents, three CI workflows, two dependency files, one ignore file, three CSVs, and one model checkpoint. Inspected the 23 Python files, technical docs, workflow and dependency files, ignore configuration, Danas CSV and headers/sample rows of the two other CSVs. The larger CSVs have not yet received full record-level data validation; the binary checkpoint was not loaded or verified because it belongs to an earlier experiment. No existing files were changed, deleted, or moved. No scientific training runs were performed.

The approved 13-phase roadmap includes dedicated quantum noise simulation and noise-aware training (Phase 8), unseen-storm robustness (Phase 9), CTQW (Phase 10), CPU/GPU quantum benchmarking (Phase 11), and final consolidated evaluation (Phase 12).

## 1. Baseline verification

| Check | Result |
|---|---|
| Branch creation and HEAD verification | PASS, created from exact pinned commit |
| Python source parse/compile | 23/23 files compiled; four invalid-escape warnings in legacy/current Streamlit scripts |
| Manual CPU smoke checks | 8/8 passed using NumPy 2.3.5 and scikit-learn 1.8.0 with Python 3.12.16 |
| Existing test inventory | Seven test modules, 30 test functions before parametrization |
| Full pytest suite | NOT RUN: pytest, PennyLane, PyTorch, PyG, CUDA-Q, NetworkX, Streamlit and other dependencies unavailable in inspection environment |
| Final GPU or quantum tests | NOT RUN; require compatible workstation environment |
| Data integrity/model performance | NOT YET VERIFIED; Phase 2 onward |

Manual checks exercised feature-axis masking, deterministic snapshot sampling, CGWO against exact validation reference, QCP prediction sets, binary confusion-matrix metrics, partition equality checking, conformal quantile and deterministic chaotic sequence. These are direct CPU smoke assertions on the baseline implementation, not a complete pytest execution or a quantum runtime result.

## 2. File-by-file disposition (proposal only)

| Tracked file | Proposed disposition | Reason / eventual use |
|---|---|---|
| `.github/workflows/barbeq-phase-a.yml` | Refactor | Trigger on final-development branch; keep fast validation tests. |
| `.github/workflows/qkn-approaches-comparison.yml` | Consolidate | Include hybrid regression tests, correct model-count naming and explicit exploratory smoke fixture. |
| `.github/workflows/qkn-kernel-tests.yml` | Consolidate | Shared CPU quantum tests; full vs optional backend profiles. |
| `.gitignore` | Refactor | Ignore generated run artifacts and caches; distinguish tracked example inputs from outputs. |
| `main.py` | Refactor/retain entry point | Extract orchestration from Streamlit UI; remove duplicate imports and separate run state. |
| `orig_app.py` | Archive | Superseded 1,484-line legacy UI; preserve history and unique useful features before archiving. |
| `ablation.py` | Replace/refactor | Existing 16-state GUI has random fallback data and hard-coded CGWO/BO results; use actual reproducible runners. |
| `generalization_app.py` | Retain/refactor | Reuse event-aware UI with validated partitions and common evaluator; old default CSV lacks event IDs. |
| `requirements.txt` | Replace | 160 entries including 29 local file URI references, missing core training/test packages. |
| `requirements-cudaq.txt` | Retain/refactor | Optional, platform-specific CUDA-Q profile; verify installed version and targets locally. |
| `data/raw/typhoon_data.csv` | Retain/read-only | Historical storm track source (14 columns; includes Date and seq_id), pending complete schema/chronology audit. |
| `data/raw/typhoon_danas.csv` | Retain/integrate | Independent case-study track; different date, coordinate and wind column schema; explicit adapter needed. |
| `data/processed/final_quantum_dataset.csv` | Archive as legacy fixture / regenerate | Header has 3 radian feature columns and Failure_Label, no storm/snapshot/bus identity; not final unseen-storm benchmark. |
| `data/processed/hybrid_dl_weights.pt` | Archive as historical artifact / regenerate | Checkpoint provenance/config not independently verified; do not load it as a final model. |
| `docs/CUDA_Q_INTEGRATION.md` | Retain/update | Record supported, experimentally verified backends and parity. |
| `docs/HYBRID_QKN_QSTGNN_WORKFLOW.md` | Retain/update | Reconcile stale concatenation and split procedures with current latent-space fusion and four-way split. |
| `docs/PHASE_A_VALIDATION.md` | Retain | Preserve scientific audit baseline; add links to follow-up fixes. |
| `docs/QDF_QKN_APPROACH.md` | Retain/update | Document separate kernel and full-graph experiments, noise estimators, and current commands. |
| `docs/class-imbalance-and-qcp-audit.md` | Retain/update | Clarify configurable label threshold, sampling and actual fusion implementation. |
| `experiments/compare_qkn_approaches.py` | Retain/refactor | Matched row-wise A/B/A+B/classical benchmark; correct weighting after scaling and reuse shared split. |
| `experiments/compare_qkn_kernel.py` | Retain/refactor | Kernel vs RBF reference benchmark; event-aware input and manifest. |
| `src/hybrid_qstgnn.py` | Retain/refactor | Train-only landmark encoder; backend injection, weighted representation contract, caching and diagnostics. |
| `src/mapping.py` | Split/refactor | Grid mapping, topology and CTQW need independently testable components; retain exact classical cross-check. |
| `src/qcp.py` | Retain/refactor | Conformal scores, quantiles, set evaluation; input validation and noise-aware calibration. |
| `src/qkn.py` | Split/refactor | Separate GNN from PennyLane expectation circuits; fix backend interface, feature mapping, seed control. |
| `src/qkn_backend.py` | Retain/refactor | Shared backend factory with lazy optional imports and explicit target/noise capability checks. |
| `src/qkn_cudaq.py` | Retain/refactor | CUDA-Q expectation backend, parity, target control and noise/shot extension. |
| `src/qkn_interface.py` | Retain/extend | Enforce common feature, drawing, seed, shot, device and noise contracts. |
| `src/qkn_kernel.py` | Retain/refactor | Explicit fidelity map and SVC; inject backend, cache states, support defined noisy kernels. |
| `src/utils.py` | Retain/refactor | Haversine distance, wind model, vulnerability curve; add numerical/unit tests. |
| `src/validation_audit.py` | Retain/extend | Deterministic sampling, CGWO, metrics and island comparison baseline. |
| `tests/test_hybrid_qkn.py` | Retain/extend | Row-wise representation benchmark and effective weight regression. |
| `tests/test_hybrid_qstgnn.py` | Retain/extend | Landmark leakage, shape, encoder persistence and projected fusion endpoints. |
| `tests/test_qkn_approaches_comparison.py` | Retain/extend | Matched split, model paths, reproducibility, fixture/schema validation. |
| `tests/test_qkn_cudaq_parity.py` | Retain/refactor | CPU/GPU parity with explicit optional skips; separate mandatory reference-backend contract checks. |
| `tests/test_qkn_kernel.py` | Retain/extend | Kernel mathematical properties, scaling and finite-shot/noise regression. |
| `tests/test_qkn_kernel_experiment.py` | Retain/extend | Split and metric validity; shared immutable partitions. |
| `tests/test_validation_audit.py` | Retain/extend | Eight existing scientific-integrity tests; add chronology, labels, partition and threshold coverage. |

All 38 files have a disposition. No deletion is proposed without approval; historical code/data can be preserved in Git and/or an explicit legacy archive. The two CSVs and historical model artifact remain tracked at this stage.

## 3. Blocking and high-priority findings

| Priority | Finding | Proposed correction |
|---|---|---|
| P0 | Requirements frozen from a Windows installation; 29 `@ file:` references and no Torch, PyG, Optuna or pytest entries. | Portable CPU/core, UI and GPU/optional test profiles; lock verified versions separately. |
| P0 | Legacy ablation silently uses random features/labels when graph tensors are missing, randomly partitions snapshots, and simulates CGWO/BO progress while returning fixed configurations. | Quarantine legacy app; real optimization and shared frozen event splits; never publish legacy dummy outputs. |
| P0 | Checked-in processed CSV has no storm IDs, while current main export includes storm/snapshot/bus identity. | Regenerate event-labeled dataset, use legacy CSV only for explicitly named smoke tests. |
| P0 | Data timestamps in raw storm file are not explicitly parsed/sorted chronologically by Phase 1 (source uses original index ordering). | Parse timestamps and units, validate per-event chronology, distinguish lookback and forecast labels. |
| P0 | `main.py` allows synthetic-label threshold changes (default 0.38) while earlier docs describe 0.45. | Record and validate threshold, proxy derivation and dataset version. Never claim measured utility outages. |
| P0 | Row-wise hybrid scales B before fitting StandardScaler; positive scalar weights are canceled by standardization. | Fit train-only branch scalers, apply weighting after scaling, and regression-test contribution for several positive weights. Small NumPy/sklearn check confirmed identical standardized values within 2.3e-16 for weights 0.1, 0.25, 0.5 and 1.0. This issue is in the row-wise benchmark; the graph model uses latent projection and complementary fusion. |
| P0 | Current PennyLane, CUDA-Q and explicit fidelity preparation can truncate inputs to qubit count; row-wise comparator requires matching dimensions. | Reject silent truncation; use documented feature-to-qubit mapping or train-only dimensionality reduction and audit the retained features. |
| P0 | PennyLane reference class does not provide explicit single-vector and circuit-drawing implementations declared in common backend protocol; optional CUDA-Q test module is skipped wholesale if unavailable. | Verify both backends against mandatory separate contract tests; make explicit unsupported capabilities. |
| P1 | Main Streamlit script is 2,224 lines, repeats its first import block, uses blanket warning suppression and couples computation to session state. | Extract headless experiment functions, keep GUI as a frontend; preserve behavior via regression tests. |
| P1 | The three CI workflows do not automatically trigger on the newly created branch. | Build layered CI for final-development, mandatory fast core tests and optional quantum/GPU validation. |
| P1 | QSTGNN weights and several metrics use fixed output filenames. | Immutable run ID, config, Git SHA, input hash, split IDs, seeds, checkpoints, artifacts, resume records. |
| P1 | Phase 3 BO uses an A-only proxy; direct hybrid optimization not established. | Tune final chosen architecture on validation-only objective with explicit budget and exact feature subset reference. |
| P1 | Phase 5 references temperature state with fallback 1.0; fitted temperature not confirmed. | Fit on validation only if used, otherwise report raw probabilities; calibrate conformal threshold independently. |
| P1 | Explicit fidelity branch uses PennyLane statevectors even when A uses CUDA-Q; repeated pairwise simulation is expensive. | Cache exact states where valid; explicit backend, shots and noise model, validated noisy estimator; controlled timing. |
| P1 | CTQW connectivity inference uses a fixed time/probability cutoff; single-run comparison with classical connected components is not operational grid feasibility. | Multiple contingency tests and exact NetworkX reference; distinguish isolated nodes, topological components and electrical feasibility. |
| P1 | Previous metrics contain reported precision/recall/F1 inconsistency; old protocols differ. | Regenerate all metrics from actual held-out confusion counts; archive old numbers only as history. |

## 4. Proposed cleanup and environment sequence

1. Obtain Gate 2 approval; document exactly what is archived and retain existing Git history.
2. Add reproducible dependency profiles and preflight script for Python, driver/GPU, PyTorch, PennyLane, CUDA-Q target and available memory; no guessed user hardware/software versions.
3. Establish headless core tests and CI on this branch; optional runtime test skips must report the reason.
4. Reorganize code incrementally with compatible import wrappers or updated callers; avoid a single large untested move. Preserve entry points for Streamlit and CLI.
5. Add shared configuration, data schema, run manifest, validators, seed policy, path-safe artifacts, and explicit smoke fixtures.
6. Commit each validated change separately; do not run training until Gate 3 dataset/split approval.

Suggested directory spine: `configs/`, `src/data/`, `src/classical/`, `src/quantum/`, `src/models/`, `src/optimization/`, `src/uncertainty/`, `src/islanding/`, `src/evaluation/`, `experiments/`, `scripts/`, `tests/`, `docs/`, `artifacts/runs/`. Exact moves follow tests, not vice versa.

## 5. Quantum noise readiness (approved scope)

No injectable quantum noise/shot configuration is implemented in the audited expectation or fidelity classes. Phase 8 is a dedicated experiment, not an existing capability.

- Introduce backend-specific noise configuration with one-qubit versus entangling-gate placement, bit/phase flip, one/two-qubit depolarization, amplitude/phase damping, readout errors, and documented composite models; verify backend support before selecting targets.
- Include ideal reference and noise probabilities 0.001, 0.005, 0.01, 0.02, 0.05, 0.10 in screening where appropriate; channel-specific parameter semantics and composition must be explicit. These are synthetic sensitivity settings, not actual-device specifications.
- Compare ideal/ideal, noisy A/ideal B, ideal A/noisy B, and noisy/noisy. Separate clean-trained/noisy-tested robustness from noise-aware training; use matched frozen storm partitions and repeated seeds.
- Define the mixed-state or circuit-overlap estimator used for noisy fidelity explicitly. Do not relabel a pure-state inner product as noisy mixed-state fidelity. Test zero-noise agreement, bounds, symmetry, diagonal behavior and Gram PSD; report any PSD correction and its effect if needed.
- Separate exact analytic simulation from shot-limited estimates; pilot 128–4096 shots. Track measured noise seed, circuit, target, gate counts, timings, memory and accuracy.
- Test noise probability boundaries, injection placement, deterministic seed behavior when supported, numerical parity and individual channels before expensive runs.
- Use a pilot–screening–full-scale design with checkpoint/resume and task budget. Keep QCP coverage and CTQW effects distinct from model classification; evaluate calibration with matched probability stream and disclose distribution shift. GPU simulator acceleration does not prove physical quantum advantage.

## 6. Human-in-the-loop gate

**Gate 1 approved and completed.** Branch exists and was verified.  
**Gate 2 pending:** approve the above archive/refactor dispositions and the portable environment reconstruction before moving or deleting files. The audit recommends keeping the raw data unchanged, quarantining historical processed artifacts and legacy apps from the final experiment path, replacing requirements, introducing headless runners, and updating CI.

After approval, request the workstation preflight information (OS, Python/Conda, NVIDIA GPU, driver and CUDA-Q/PyTorch versions) before locking GPU package versions. No unverified package claims or GPU tests are included in this audit.

