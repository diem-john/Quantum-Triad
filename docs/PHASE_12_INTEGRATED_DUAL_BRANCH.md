# Phase 12 — integrated dual-branch physics fidelity benchmark

Approved as one continuous development and evaluation run. Phase 11D did not
establish quantum advantage (classical RBF mean equal-fold AP 0.73265,
interacting fidelity 0.72003, zero-ZZ 0.71920). Phase 12 tests whether
supervised kernel alignment, restoration of Branch A and complementary
residual fusion yield useful and attributable gains, particularly with
limited labeled storm data. Neither 90% performance nor quantum advantage
is assumed. The gate configuration and code freeze the experimental design.

## Scientific protocol

Use only original candidate-v3 training storms, with the same four archived
outer assessment folds and three inner grouped folds as Phase 11D. Preserve
the approved risk cutoff 0.43, dataset lineage and previous result archives.
The original validation, calibration, Phase 10 held-out storms and Danas
case are not used for new predictions or tuning. Availability is a nested
25%, 50%, 75%, 100% storm subset within each archived inner assessment
group, balanced for presence of the two classes. Both inner fit and inner
threshold-training partitions are restricted to available storm labels.
Nominal percentages round up by group. The same fixed subset draw is used
for all models; uncertainty is conditional on that draw. Outer assessment
storms are identical at every availability level.

**A:** retain the approved Phase 5C four-qubit expectation circuit and its
fixed seed 42. Four expectation features per observed step, 16 per bus
trajectory. Use the matched SINE classical map as its control.

**B:** genuine quantum state fidelity, K(x,z)=|<phi(x)|phi(z)>|^2.
Four chronological observed steps; RY/RZ uploads plus physics-motivated
wind/delta-wind, wind/distance, wind/coast and delta-wind/distance ZZ
interactions. Repeated delta-wind and coastal-exposure local uploads are
avoided after step one. Four local scales and four coupling scales are
learned by bounded derivative-free centered kernel-target alignment on
fit-only balanced rows (up to 64 per class, inverse storm-frequency
sampling). Equal 24 alignment objective calls for each of interacting,
zero-ZZ separable, RBF and normalized polynomial degree-two families.
The search space dimensions differ; this is equal objective-call budget,
not equal parameter dimension or compute time. The fit-only maximin bank
of 16 trajectory landmarks is common across B families, with ridge 0.05
Nyström whitening. Ideal kernel geometry, effective rank, within/between
class affinities, alignment, RBF similarity and previous fixed-kernel
alignment are archived. The 4/6/8-qubit probe uses the same fit-only rows
and selected 4-qubit parameters with extra observed wind/distance-change
wires; it diagnoses representation geometry and simulator cost, not
independently optimized wider models or scalability of a QPU.

**Fusion:** common bare STGNN (archived plain Phase 11B configuration);
two bias-free residual projections and two learned sigmoid gates:
h_f = h + sigmoid(g_A(h)) W_A A + sigmoid(g_B(h)) W_B B.
No constant-sum constraint; each branch can contribute independently.
Fixed-gate controls use 0.5 for both gates. All models have the same
nominal parameter inventory, initialization hash within seed, optimizer
schedule and 30 epochs. An omitted branch enters as zeros, so inactive
parameters have no predictive effect (nominal counts do not imply equal
effective capacity). A is fixed, not jointly circuit-trained. B alignment
is fitted before training the graph, not trained end to end. The inner
OOF seed 42 maximizes F2 for each model/fold/fraction; threshold frozen
before outer refit for seeds 42,43,44.

| Model | Branch A | Branch B | Gates |
|---|---|---|---|
| plain | none | none | adaptive |
| classical_a | SINE | none | adaptive |
| quantum_a | expectation | none | adaptive |
| rbf_b | none | RBF | adaptive |
| sep_b | none | zero-ZZ fidelity | adaptive |
| quantum_b | none | interacting fidelity | adaptive |
| classical_ab | SINE | RBF | adaptive |
| quantum_a_rbf | expectation | RBF | adaptive |
| classical_a_quantum_b | SINE | interacting fidelity | adaptive |
| quantum_a_sep | expectation | zero-ZZ fidelity | adaptive |
| quantum_ab (primary) | expectation | interacting fidelity | adaptive |
| classical_a_poly | SINE | polynomial | adaptive |
| classical_ab_fixed | SINE | RBF | fixed |
| quantum_ab_fixed | expectation | interacting fidelity | fixed |

All 14 models at full availability; five at each reduced-data level
(plain, classical_ab, quantum_a_rbf, quantum_a_sep, quantum_ab).
Per fold: 174 fits, 5,220 epochs. Total: 696 fits (348 inner,
348 refit), 20,880 epochs, 147 pooled OOF conditions, 588 outer prediction
sets, 348 outer checkpoints. The launcher parallelizes four outer folds
across three GPUs and uses CPU NumPy for the quantum maps.

## Noise, resource accounting and decision

Full availability only: use the approved Phase 8 moderate noise profile
(gate depolarization, amplitude/phase damping and readout as implemented
in Phase 8). Branch A joint bitstring probabilities and Branch B
prepare/inverse survival use density/effect simulation. Verify ideal
expectation/statevector parity and direct noisy compute-uncompute
parity. Replay A-only, B-only and joint degradation for the full dual
model; matching A-only and B-only model noise controls. Exact probabilities
and three 8192-shot replicates per condition; weights, ideal whitening,
and thresholds frozen. Noise survival need not be symmetric or PSD.
No noisy-diagonal correction, noise-aware refit or physical hardware claim.
Record channel rates, pair counts, shot counts, logical gate counts
(B compute-uncompute: 40 single- and 32 two-qubit logical operations),
kernel-build timings, graph training/inference timings and model size.
Classical and quantum timing is simulator-system-specific; it is not
a measurement of quantum computational advantage.

Primary endpoint equal-outer-fold AP; report pooled AP, AUROC,
classification metrics including F1/F2, and related calibration
diagnostics in the result tables. Paired whole-storm bootstrap, stratified
by outer fold, 2,000 shared draws and three seeds; noise replicates
averaged within seed. Full-data development signal requires every
predeclared comparison of quantum_ab against plain, A-only, B-only,
SINE+RBF, SINE+polynomial, quantum A+RBF, quantum A+zero-ZZ and SINE+quantum
B to attain delta AP >= 0.02 and a positive lower 95% paired interval.
Sample-efficiency development signal applies the same criterion to
the mean AP gain across 25/50/75% against all four reduced-data controls;
the four-level curve mean is also reported. Intervals are pointwise and
conditional on the frozen folds/subsets, not multiplicity-adjusted.
Regardless of signals, the same repeatedly investigated dataset cannot
prove independent predictive advantage. New storm-disjoint observations
with the same approved label schema, locked finalists and independent
evaluation are required before a confirmatory claim. New conformal
calibration is also not performed here. Neither new data nor a QPU is
available in this run.

## Single workstation workflow

Ubuntu 20.04, barbeq_final, three RTX 2080 Ti GPUs with PyTorch CUDA
12.4. Do not replace the working environment or install CUDA-Q into it.
All prior artifact roots are required and must remain unchanged.

```bash
cd ~/projects/Quantum-Triad
git switch feature/barbeq-quantum-kernel-attention
git pull --ff-only origin feature/barbeq-quantum-kernel-attention
conda activate barbeq_final
git status --short
python -m pytest tests/test_phase12.py tests/test_phase11d.py tests/test_progress.py -v -rs
python -m scripts.launch_phase12 \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --phase11b artifacts/phase11b \
  --phase11c artifacts/phase11c \
  --phase11d artifacts/phase11d \
  --gpus 0 1 2 --threads 2 \
  --output-root artifacts/phase12/full-v1
```

The launcher performs the lineage audit, fold scheduling, training and
noise replay, aggregation, independent software verification of the
archived scores/statistical tables, and creates one review archive.
It shows per-fold and aggregate tqdm epoch progress and ETA, stage text
for map-building/noise rows, and score-set progress for bootstrap.
Preprocessing and archive times are not part of the epoch ETA.
The first three folds run concurrently and the fourth goes to a free GPU.
Install tqdm==4.67.1 only if missing. Require all four exits zero and
the final verified summary. If interrupted, retain logs and rerun the
same launcher with --resume appended; complete folds remain immutable.
If an incomplete final output directory exists, preserve it and use a
fresh root. No need to manually repeat caching, training or summaries.

Upload `artifacts/phase12/full-v1/phase12-review-v1.tar.gz`. If the
checkpoint-rich archive is too large, send the complete summary directory
and fold manifests first, retaining the complete archive for audit.

## Validation status at implementation

Local core tests were exercised directly and ideal/noisy parity passed.
A synthetic four-fold end-to-end smoke test with deterministic mock
neural fits, one epoch per fit and ten bootstrap draws validated all
696 fit records, 147 OOF conditions, 588 outer prediction sets,
aggregation and summary replay. This is not a trained-model result.
Real Torch training, real production-length bootstrapping and actual
GPU runtime remain to be tested on the workstation.
