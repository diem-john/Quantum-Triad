# Quantum-Triad / BarbeQ

Bus–Grid Adaptive Resilience Benchmark through Enhanced Quantum Learning.
A research prototype for synthetic bus-level typhoon vulnerability forecasting
on the IEEE 33-bus benchmark, using expectation and fidelity quantum features,
spatiotemporal graph learning, conformal prediction and CTQW analysis.

**Active development:** feature/barbeq-final-development. This is a staged
reproducibility rebuild. Existing performance figures are historical, not
results of the corrected pipeline. Data labels are modeled proxies, not
observed utility outage labels. See [Phase 0 audit](docs/PHASE_0_REPOSITORY_AUDIT.md).

## Phase 1: Ubuntu workstation setup

Validated workstation: Ubuntu 20.04, 3 RTX 2080 Ti inventoried (GPU 2
runtime-validated), driver 550.54.14, CUDA Toolkit 12.4 (reported by
researcher), Python 3.11.18. Keep other
Conda environments, including lastq and quantum_triad, untouched.

From the repository root, after pulling this branch:

```bash
conda create -n barbeq_final python=3.11 pip -y
conda activate barbeq_final
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip check
CUDA_VISIBLE_DEVICES=2 python -m scripts.preflight --profile reference --require-gpu
```

Run the reference tests before proceeding:

```bash
CUDA_VISIBLE_DEVICES=2 python -m pytest tests/ -v -rs --ignore=tests/test_qkn_cudaq_parity.py
```

**CUDA-Q uses a different Conda environment.** The first workstation run
proved that CUDA-Q 0.16.0 requires a cuSPARSE version incompatible with
PyTorch 2.6.0+cu124. Keep the GPU reference environment above intact and
install CPU-only PyTorch (for tensor interoperability) in the quantum worker:

```bash
conda deactivate
conda create -n barbeq_cudaq python=3.11 pip -y
conda activate barbeq_cudaq
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cudaq.txt
python -m pip check
CUDA_VISIBLE_DEVICES=2 python -m scripts.preflight --profile cudaq --require-gpu
CUDA_VISIBLE_DEVICES=2 python -m pytest tests/test_qkn_cudaq_parity.py -v -rs
```

The CUDA-Q profile validates the CUDA-Q NVIDIA GPU target, not PyTorch GPU
arithmetic. GPU model training is kept in barbeq_final. The CPU-only Torch
wheel in barbeq_cudaq still supports all CPU tensor interoperability and
backend parity tests. Inter-process feature-cache integration is a later
development task, not yet a completed GPU training workflow.

If you already installed CUDA-Q into barbeq_final using the previous README,
see the [Phase 1 recovery procedure](docs/PHASE_1_FOUNDATION.md#recovery-procedure).
Run commands sequentially; stop and retain the error if any install, pip
check, runtime probe, or mandatory test fails. Do not upgrade system drivers
or change the existing LAST environment to force compatibility.

The JSON reports are written under artifacts/preflight/ with unique names;
exit status is nonzero for failing probes or timeouts. GPU 2 is a physical
device index from nvidia-smi. In a process restricted to that device, CUDA
usually exposes it as logical index 0. Other independent workers can use
CUDA_VISIBLE_DEVICES=0 or 1 after validation. A CPU-only CUDA-Q parity probe
can use --profile cudaq without --require-gpu.

CPU validation profile:

```bash
python -m pip install -r requirements-core.txt
python -m pytest tests/test_validation_audit.py tests/test_phase1_foundation.py -v
python -m scripts.preflight --profile core
```

## Phase 2: dataset reconstruction (CPU only)

Use the already validated reference environment. Do not train on or tune
against the candidate until Gate 3 approval.

```bash
conda activate barbeq_final
python -m pytest tests/test_phase2_data.py -v -rs
python -m scripts.prepare_phase2 --output-dir artifacts/phase2/candidate-v3
python -m scripts.prepare_phase2 --verify artifacts/phase2/candidate-v3
```

The original CI candidate v1 (threshold 0.45; 1,047 historical and 11 independent
Danas snapshots) passed full checksum verification. Its exact audit is retained in
[Phase 2 CI evidence](docs/validation/phase2/ci-candidate-v1/manifest.json).
Candidate v2 used threshold 0.40; its CI passed with the exact same event
split ([v2 audit](docs/validation/phase2/ci-candidate-v2/manifest.json)).
At researcher request candidate v3 uses threshold 0.43, above Bus 18's
static calm-risk floor of 0.42. Full Phase 2 CI and workstation regeneration passed with identical dataset identity; see
[v3 audit](docs/validation/phase2/ci-candidate-v3/manifest.json).
The workstation candidate-v3 was reproduced and verified. Gate 3 is approved;
see the [frozen dataset identity](configs/approved_dataset.json). The candidate includes four physical and radian features, four consecutive
three-hour observations, a six-hour synthetic vulnerability target, immutable
whole-storm train/validation/calibration/test assignments, and separately
stored Danas case-study data. The raw files are never changed. A candidate
directory is never overwritten; use a fresh path for another run. See the
[Phase 2 methodology and audit](docs/PHASE_2_DATA_PREPARATION.md) for all
assumptions, output formats, and gate criteria. Legacy UI/benchmark
experiments are not the final consumers of the frozen dataset.

## Phase 3: classical baseline development

Gate 3 approved 2026-12-21. Use only the exact approved candidate-v3.
The runner fits on train, selects on validation and does not predict on
calibration, test or Danas.

```bash
python -m pytest tests/test_phase3_classical.py tests/test_phase3_graph.py -v -rs
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase3_classical --profile tabular \
    --device cpu --seed 42 --output-dir artifacts/phase3/tabular-s42
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase3_classical --profile graph \
    --device cuda --seed 42 --output-dir artifacts/phase3/graph-s42
```

See [Phase 3 methodology and multi-seed run instructions](docs/PHASE_3_CLASSICAL_BASELINES.md)
for the eight CPU reference methods, two classical STGNN controls, remaining
seeds 43 and 44, checkpoint provenance, aggregation, and acceptance criteria.

## Repository organization

- src/: maintained data/validation, graph, quantum, QCP and topology modules.
- experiments/: existing headless row-wise kernel benchmarks.
- scripts/: standalone environment/runtime preflight.
- configs/: workstation configuration (GPU 2 validated; not a complete lock).
- data/raw/: preserve historical tracks and Danas case study unchanged.
- data/legacy/: historical processed dataset and checkpoint; never final model.
- legacy/: retired originals and CI files preserved from the audit.
- tests/: core and reference tests; CUDA-Q parity requires optional backend.
- artifacts/: ignored local outputs; share only reviewed run reports.
- main.py: maintained Streamlit entry point, pending Phase 2 validation.
- generalization_app.py: event-aware exploratory UI, pending regenerated data.

The explicit exploratory smoke fixture has no event ID:

```bash
python -m experiments.compare_qkn_kernel --data data/legacy/final_quantum_dataset.csv --output /tmp/qkn-kernel-smoke.json --n-qubits 3 --max-samples 30
```

Do not interpret this as an unseen-typhoon experiment. Phase 2 will regenerate
a versioned candidate under artifacts/phase2/ with complete storm/snapshot/bus
IDs and frozen partitions; data/processed/ remains reserved for later use.

## Research gates

Phase 0 and Phase 1 technical validation completed (48/48 workstation
tests passed, both dependency checks and GPU preflights passed). See
[Phase 1 report](docs/PHASE_1_FOUNDATION.md). Phase 2 implementation approved on 2026-12-21; complete historical CI and workstation build/verification passed with the same
candidate-v3 dataset identity. Gate 3 approved candidate-v3; Phase 3 classical references are in development. No final training before
that approval. Phase 8 is
reserved for noise-channel, shot, noisy-kernel and noise-aware training
experiments. Refer to the audit for the approved study scope.

The former root ablation.py and orig_app.py entries deliberately stop rather
than load unsupported legacy code or create dummy metrics. Their exact
original source remains in legacy/. The app and core code will be further
split into independently testable modules in later phases.

## Phase 5C: fixed ideal graph augmentation (current stage)

Phase 3 (30 model-seed fits) and Phase 4 (15 paired model-seed fits) completed.
[Phase 5B](docs/PHASE_5B_CIRCUIT_SCREEN.md) completed 840 training-fold fits
and nine CUDA-Q GPU parity checks. Gate 5C is approved for 13 fixed graph
conditions × three seeds (39 fits) using the selected interacting A/B maps,
matched classical controls and a common full-training 32-landmark bank.
See [execution and review instructions](docs/PHASE_5C_GRAPH_AUGMENTATION.md).
Use the frozen 0.43 dataset. Calibration, test, Danas, noise, CGWO/BO and
CTQW are not authorized in this stage. Do not claim quantum advantage from
training-only screening or validation model-selection metrics.

## Phase 5D: controlled feature and graph optimization (current stage)

Phase 5C completed 39/39 workstation runs and selected angle+A as the leading
validation candidate, with all matched controls retained. Gate 5D was approved
2026-12-22. Use the [controlled CGWO and Bayesian optimization protocol](docs/PHASE_5D_CONTROLLED_OPTIMIZATION.md).
The fixed original training storm folds are used for exact/CGWO mask audit and
equal 12-trial TPE budgets for four graph architectures. Freeze before validation
refits. No noise, calibration/test/Danas predictions, or final quantum advantage
claim at this stage.

## Phase 10 — frozen held-out evaluation

After Gate 10 approval and accepted Phase 9 calibration, follow
[the Phase 10 independent evaluation protocol](docs/PHASE_10_INDEPENDENT_EVALUATION.md)
for historical-test and Danas inference, cluster-bootstrap comparisons, and
uncertainty diagnostics. Do not rerun model selection or conformal calibration
using held-out observations.

## Phase 11A — Branch B kernel graph attention (development branch)

Following the completed Phase 10 evaluation, the new `feature/barbeq-quantum-kernel-attention` branch studies Branch B fidelity as a prior inside physical-edge graph attention. See [Phase 11A protocol and three-GPU commands](docs/PHASE_11A_KERNEL_ATTENTION.md). Only original training storms are used in grouped development folds; the exposed Phase 10 test and Danas results remain frozen. Compare with matched ordinary, RBF and separable-kernel graph attention and evaluate moderate simulated noise. A subsequent human approval is required for any additional optimization or independent evaluation.

## Phase 11B — discriminative spatial/temporal quantum kernel

Phase 11A completed all 48 fits; the nearly uniform edge kernel did not yield a meaningful advantage. Gate 11B is approved for equal-budget nested storm-grouped TPE, circuit and bandwidth optimization, terminal-query temporal fidelity, and moderate noise replay on frozen outer-fold checkpoints. See [protocol and execution commands](docs/PHASE_11B_DISCRIMINATIVE_KERNEL.md). Original training storms only; no new independent evaluation or 90% performance guarantee.

## Live workstation progress

Phase 11B results were reviewed; see [accepted development evidence](docs/PHASE_11B_REVIEW.md). Progress-only tooling now displays a live aggregate `tqdm` bar and per-fold counts without changing the experimental fitting or results. See [progress monitor instructions](docs/PROGRESS_MONITORING.md). Future phases should report actual completed work units using the shared atomic progress reporter.

## Phase 11C — frozen dual-anchor matched-capacity ablation

Approved after review of Phase 11B. Eight fixed variants at quantum- and separable-selected anchors isolate interaction, kernel family and spatial/temporal priors; train inner OOF thresholds only, then refit three seeds. See [Phase 11C protocol and commands](docs/PHASE_11C_MATCHED_ABLATION.md). All 192 fits are original-training-storm development only. The three-GPU launcher reports live per-fold and aggregate epoch progress; paired bootstrap summaries report score-set progress. No new tuning, noise-aware refit or independent test authorized.

## Phase 11C review

[Accepted matched-capacity ablation results](docs/PHASE_11C_REVIEW.md): the classical RBF reference leads the primary equal-fold and pooled AP comparisons. Both frozen interaction contrasts show no positive AP advantage. Noise replay and exact prior-score reproducibility passed; no independent test or additional development authorized by this review.

## Phase 11D — whole-history trajectory fidelity kernel

Researcher approved one bounded representation experiment after Phase 11C. Four
fixed residual variants pair ordinary STGNN, whole-history RBF, zero-ZZ and
interacting four-step quantum fidelity. Common fit-only 16-landmark Nyström
features, 96 fits, 2,880 epochs, three GPU workers and simulated noise replay.
See [Phase 11D protocol and execution commands](docs/PHASE_11D_TRAJECTORY_KERNEL.md).
Original training storms only; no new held-out evaluation or performance guarantee.

## Phase 11D review

[Accepted trajectory fidelity result review](docs/PHASE_11D_REVIEW.md): all 96 fits,
48 checkpoints and six result tables verified. Quantum trajectory augmentation
improves several point estimates over the ordinary STGNN; RBF leads primary
AP, and the separable control is nearly tied with interacting fidelity.
Paired AP intervals include zero. Conclude the approved development experiment;
no quantum advantage claim, new tuning or independent evaluation authorized.

## Phase 12 — integrated physics-guided dual-branch kernel benchmark

Approved as a single continuous workflow. Trainable Branch B fidelity, fixed Branch A expectations, independent residual fusion, matched classical and separable controls, nested storm sample efficiency, simulated noise and paired whole-storm inference. See [Phase 12 protocol and one-command execution](docs/PHASE_12_INTEGRATED_DUAL_BRANCH.md). The 696-fit development run does not reuse the exposed held-out test; independent confirmation requires genuinely new storms.

## Phase 13 — task-adaptive residual quantum fidelity

Approved targeted follow-up after Phase 12: Branch B learns strictly cross-fitted base prediction residuals and applies a regularized, validation-selected logit correction to the frozen Branch A STGNN. Quantum/classical A, interacting/zero-ZZ/RBF/polynomial residual B, label-aligned controls, zero-correction fallback, four storm availability levels, moderate noise and matched bootstrap inference. [Protocol and one-command launcher](docs/PHASE_13_RESIDUAL_KERNEL.md). 288 shared graph fits, 8,640 epochs. New unseen storms and outage-label validation remain required for independent confirmation.

## Phase 14 — topology-conditioned spatiotemporal fidelity

Approved exploratory follow-up after the inactive Phase 13 residual correction. Keep Branch A and the fixed STGNN backbone; Branch B now encodes impedance-distance-weighted upstream/downstream wind, neighbor gradient and downstream dependency. Compare identical input descriptors against separable/RBF/polynomial/linear controls, and local/scrambled topology controls. [Protocol and one-command launcher](docs/PHASE_14_TOPOLOGY_KERNEL.md). 912 matched fits, 27,360 epochs, moderate simulated quantum noise, grouped learning curves and verified paired whole-storm statistics. No held-out reuse or independent quantum advantage claim.

## Phase 15 — adaptive quantum–polynomial multi-kernel fusion

Approved bounded development after Phase 14's mixed results. Keep Branch A and Phase 14's exact topology kernel banks; mix independently projected interacting fidelity and polynomial features using a local-graph-conditioned gate. Match nominal neural capacity/initialization against duplicate-kernel, fixed-gate, separable and all-classical controls; include exact moderate-noise alternating training and frozen finite-shot replay. [Protocol and one-command launcher](docs/PHASE_15_ADAPTIVE_MULTIKERNEL.md). 984 fits, 29,520 epochs, 267 pooled prediction sets, paired storm bootstrap and per-storm gate evidence. No reused exposed holdout or general quantum advantage claim.
