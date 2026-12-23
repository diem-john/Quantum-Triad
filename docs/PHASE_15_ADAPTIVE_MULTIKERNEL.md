# Phase 15 — adaptive topology quantum–polynomial multi-kernel STGNN

## Purpose, frozen scope and hypothesis

Accepted Phase 14 (commit 15a565b, manifest SHA-256
e5f6a35acf6edaa8302242d8d018bce606d9571fb53c9bb5a86f8b0e6ceba52f)
had equal-fold AP 0.75472 for quantum A + interacting B vs 0.75127 A-only,
0.75176 A+RBF B and 0.76960 A+polynomial B. No registered advantage
criterion passed. Fold 3 was the lowest-AP fold and interacting B was the
point-estimate leader there, but prevalence varied; this is exploratory,
not evidence of a distinct hard-storm subgroup. Do not select or weight
Fold 3, its labels or storms in training.

The hypothesis is that the two kernel representations are complementary
when their projections are mixed adaptively. Approve one bounded
architecture experiment using only the original 82 development storms,
four archived outer folds, their three inner folds and nested storm
availability subsets. The 0.43 label threshold, dataset, temporal history,
fixed synthetic IEEE-33 topology and Phase 11B plain graph anchors are
unchanged. Phase 14 maps are frozen: rebuild its exact fit-group banks
with its original seed, inputs, 24 alignment trials, 16 landmarks, 0.05
ridge and selected parameters; compare **all** bank metadata against the
accepted Phase 14 artifact, excluding timings. No new kernel search budget,
no assessment-label selection, no new feature or calibration, no reuse
of exposed Phase 10 heldout predictions.

## Architecture

Let h be the ordinary local-history STGNN representation (convolution,
spatial graph attention, BiLSTM, time attention). Branch A retains the
16-dimensional quantum expectation features, or the matched classical
sine / zero controls. B1 and B2 each retain a 16-dimensional feature map.
Their projections P1, P2 are independent, bias-free and identical width.

    alpha(h) = sigmoid(w_mix^T h + b_mix)
    g_A(h), g_B(h) = sigmoid(W_g h + b_g)
    h_f = h + g_A P_A(A) + g_B [alpha P1(B1) + (1-alpha) P2(B2)]

Predict with the same classification head. Primary B1 is the interacting
four-qubit topology fidelity feature map, B2 the normalized degree-two
polynomial topology map. Both use Phase 14's common descriptor, landmarks
and per-family fit-only whitening. All models have the same architecture
and matched **nominal** parameter count and initialization checksum
within each outer fold/seed. Duplicate-slot controls use the same single
kernel in both projections, so the proposed model cannot gain arbitrary
extra projection capacity merely by adding a second kernel. Fixed/equal
fusion holds alpha at 0.5, leaving the mixture layer instantiated but
inactive; zero slots similarly cannot contribute. This is an intentional
ablation, not identical effective functional capacity.

The gate depends on the local-history graph representation, not prediction
labels or noisy kernel features at inference. Raw per-row alpha and g_B
are saved in every outer worker. Per-storm means, standard deviations,
10th/90th percentiles, effective scalar coefficients, prevalence and AP
when both classes exist are exported. Scalar weights do not measure
causal contribution; independent projection norms can differ. Assess
contribution by the paired ablations, not gate values alone.

## Frozen roster

| Model | A | B1 | B2 | Gate | Training |
|---|---|---|---|---|---|
| plain | zero | zero | zero | adaptive | ideal |
| q_a | quantum | zero | zero | adaptive | ideal |
| qp_adaptive | quantum | interacting | polynomial | adaptive | ideal (primary) |
| qp_equal | quantum | interacting | polynomial | 0.5 | ideal |
| qq | quantum | interacting | interacting | adaptive | ideal |
| pp | quantum | polynomial | polynomial | adaptive | ideal |
| rp | quantum | RBF | polynomial | adaptive | ideal |
| sp | quantum | separable | polynomial | adaptive | ideal |
| lp | quantum | linear | polynomial | adaptive | ideal |
| c_a_rp | sine | RBF | polynomial | adaptive | ideal |
| c_a_pp | sine | polynomial | polynomial | adaptive | ideal |
| c_a_lp | sine | linear | polynomial | adaptive | ideal |
| qp_noise | quantum | interacting | polynomial | adaptive | alternating noise |
| pp_noise | quantum | polynomial | polynomial | adaptive | alternating noise |

All B families use the same topology descriptor; duplicate slots share
the same map, not independent shots. At 25/50/75% use q_a, qp_adaptive,
qp_equal, qq, pp, rp, sp, lp, c_a_pp. At 100% use all 14 models.
Each model per availability/fold uses 3 inner fits (seed 42) for frozen
inner-OOF F2 threshold and 3 outer refits (42/43/44). Exactly 30 epochs
per fit. 246 fits and 7,380 epochs per outer fold; total 984 fits,
29,520 epochs, 492 outer checkpoints, 64 replicated Phase 14 bank groups.

## Quantum noise-aware training and replay

At 100% only, build exact moderate-channel A probability and B
compute-uncompute survival maps on **fit rows**, separately for each inner
and outer fit group. Store row IDs and probabilities, mix ideal features on
odd one-indexed epochs and exact moderate features on even epochs for
qp_noise (A and quantum B1) and pp_noise (A only). Both variants get 15
ideal + 15 noisy epochs, same minibatch schedule and number of optimizer
steps as their ideal references; no assessment retraining or threshold
selection. B2 polynomial is never quantum-noised. Use the ideal
whitening transform. Exact maps are not finite-shot training. All training
probabilities are regenerated during summary verification.

Evaluate frozen primary, qp_noise and qq with A-only, B-only and joint
moderate noise; q_a, pp and pp_noise with A-only. These twelve conditions
each have exact density replay and three independently seeded 8192-shot
replicas, common across models for each quantum slot and seed. Both
duplicate quantum slots receive the same simulated measurement. Every
model has an ideal replay. Use unchanged Phase 14 channel definitions,
noise state-vector/direct-density parity, no hardware/QPU claims.
CPU NumPy simulation, RTX GPU PyTorch training; no computational speedup
claim. 27 pooled score sets at each reduced fraction and 186 at full
availability; 267 total (1,068 fold prediction sets).

## Statistical endpoints and qualification

Primary endpoint equal-outer-fold AP, averaged across seeds. Report
AUROC, pooled AP, F1/F2, precision, recall, accuracy, Brier and
decisions under frozen default and inner-OOF F2 threshold.
2,000 paired whole-storm bootstrap draws stratified by outer fold,
seed and replicate averages on common draws. Intervals are pointwise,
conditional on observed storms, not multiplicity-adjusted. The full AP
development signal requires >=0.02 gain and positive lower 95% CI against
**all eleven** ideal controls (includes q_a, pp, qq, rp, sp, lp, equal,
plain and all three classical-A controls). Noise-augmented models are
separate comparisons, not alternative primaries. Same criterion averaged
over the three reduced availabilities against all eight reduced controls
tests sample efficiency. Separate joint-noise 8192-shot improvement flag
requires >=0.02 AP gain and positive lower CI for qp_noise vs qp_adaptive
under identical joint noise. Compare qp_noise against pp_noise under the
applicable channels, including ideal and A-only; for B/joint noise, the
nonquantum B is unchanged. The two different noise exposure conditions
are labeled explicitly. Evaluate threshold-based degradation as well.

Export exploratory same-storm/seed/fold AP deltas vs frozen Phase 14
quantum A, quantum A+quantum B, and quantum A+polynomial B for qp_adaptive,
qp_noise and pp. These historical comparisons have different neural
capacity; they are contextual, not evidence of matched quantum advantage.

No threshold or accuracy target licenses changing label definition or
omitting classical results. If the primary fails against the strongest
matched control, report the failure. Freeze the architecture after this
development attempt; independent predictive advantage requires new
storm-disjoint data and, preferably, measured utility outage labels.
Computational quantum advantage also requires separate resource scaling
against competent classical solvers. Do not declare either here.

## Workstation execution

Retain all prior phase artifacts. Run from the clean feature branch.

```bash
cd ~/projects/Quantum-Triad
git switch feature/barbeq-quantum-kernel-attention
git pull --ff-only origin feature/barbeq-quantum-kernel-attention
conda activate barbeq_final
git status --short
python -m pytest tests/test_phase15.py tests/test_phase14.py tests/test_progress.py -v -rs
python -m scripts.launch_phase15 \
    --dataset artifacts/phase2/candidate-v3 \
    --phase10 artifacts/phase10/summary-v1 \
    --phase11a artifacts/phase11a/summary-v1 \
    --phase11b artifacts/phase11b \
    --phase11c artifacts/phase11c \
    --phase11d artifacts/phase11d \
    --phase12 artifacts/phase12/full-v1 \
    --phase13 artifacts/phase13/full-v1 \
    --phase14 artifacts/phase14/full-v1 \
    --gpus 0 1 2 --threads 2 \
    --output-root artifacts/phase15/full-v1
```

The launcher audits prior SHA-256 inventories, schedules the four outer
folds on three GPUs, reports per-fold and aggregate tqdm epoch progress,
stages for CPU simulation and map preparation, and bootstrap score-set
progress. The ETA is for epochs, not all CPU verification and archive
overhead. Resume with --resume to retain completed folds. Preserve any
incomplete published run; use a new root if the launcher refuses it.
The final summary reconstructs original bank evidence and train/assessment
noise, verifies fit rosters, thresholds, gate values and raw OOF scores,
replays tables and hashes checkpoints (without retraining them). Upload:

`artifacts/phase15/full-v1/phase15-review-v1.tar.gz`

The development environment lacks torch/pytest/tqdm. Pure NumPy control
routing and statistical roster tests passed, and a shortened synthetic
four-fold workflow used real circuit maps and noise simulations with
mocked neural fits (2 epochs, 3 alignment trials, 5 bootstrap draws).
These validate orchestration, not benchmark performance. The workstation
pytest includes an actual two-epoch CPU Torch fit for matching initialization,
gate behavior and augmented schedule, then full CUDA runs.
