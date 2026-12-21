# Phase 5A — Diagnose ideal quantum representations

[Gate 5 approval](../configs/approved_phase5a.json) follows the researcher-reported
[Phase 4 results](validation/phase4/workstation_gate5_evidence.json). All 15
model-seed runs completed, but every matched AP comparison was negative:
A vs angle -24.17 pp; AB vs angle -24.55 pp; AB vs angle+RBF -21.11 pp;
B vs RBF -31.99 pp. Preserve the original runs. No label-threshold,
partition, circuit or model changes are authorized in 5A.

## Purpose and data boundary

Separate implementation mismatch, physical-to-angle clipping and aliasing,
local sensitivity/conditioning, geometry, landmark coverage, and recoverable
predictive information. These are diagnostics, not proof of a causal
mechanism or optimized GNN performance. Only the approved historical
training partition supplies data to *new* metrics and probes. The original
Phase 3/4 validation runs are independently re-aggregated and checksummed
for provenance only; all held-out partitions remain untouched by modeling.
The approved dataset ID and 0.43 vulnerability threshold remain fixed.

### 1. Independent full-cache cross-check

The existing ideal A circuit is represented independently in small,
double-precision NumPy statevectors: RX product state, two fixed
Rot/CNOT layers (same weights and ring ranges), then Pauli-Z expectations.
B is a commuting ring ZZ phase map:
psi_b(x) = exp(-i[sum_i x_i z_i(b) +
sum_i (pi-x_i)(pi-x_(i+1)) z_i(b)z_(i+1)(b)])/4.
Compare the **entire training cache** for A, B and RBF to this independent
evaluation (atol 1e-5). Cross-check unitary and fidelity formulas against
independent matrix fixtures and PennyLane. Require the cache manifest and
feature NPZ checksum to match the original Phase 4 graph run, not merely
a new self-consistent artifact. Stop on any discrepancy. This is an
ideal-simulator verification, not CUDA-Q performance benchmarking.

### 2. Physical encoding and geometry

- Audit raw-feature ranges, clipping and fraction at both angular endpoints.
  With RX, -pi and +pi are the same physical state up to global phase; A
  cannot distinguish the two endpoints with other inputs fixed. B's
  nonlinear coupling can respond differently.
- Per-channel quantiles and standard deviations on all training rows.
  Sample up to 2048 distinct angle rows, fixed across all seeds, using the
  first occurrence for each exact unique value; geometry is not a
  sample-frequency-weighted statistic.
- 8192 sampled nonidentical index pairs. Spearman correlation of
  standardized Euclidean distances relative to angle input; five-nearest
  neighbor overlap; participation effective rank from squared singular
  values; exact duplicate feature rows and sampled near-collision proxy
  (representation distance <= 0.001 of sampled median, while angle
  distance >= its median). Ties and duplicate behavior can affect kNN.
- Local central finite differences in radians (step 1e-4, up to 512
  sampled rows), per-input RMS sensitivities and smallest/largest
  singular-value ratios; endpoints are synthetic perturbations, not
  simulated typhoon scenarios.
- Landmark nearest standardized distance, largest quantum fidelity and
  feature ranges, for the exact original eight train-only landmarks.

All distances are diagnostic Euclidean distances in representation space,
not measured physical outage probability. Effective rank is a continuous
description of feature redundancy, not Hilbert-space dimension.

### 3. Recoverable predictive and physical information

Four fixed stratified whole-storm folds inside the training partition
(shared across all seeds); bus and time rows from the same storm cannot
cross folds. Fold-landmarks and all data-dependent scalers refitted only
on that fold's training storms. Fixed class-balanced logistic probe
(C=1, 1000 max iterations) on flattened chronological observed windows,
no tuning. Compare raw, angle, A, B, A+B, RBF, angle plus A/B/A+B/RBF,
angle+A+RBF, cosine periodic representation and angle+cosine(+RBF).
Cosine is a simple 4-channel nonquantum nonlinear width control, not an
exhaustive classical model family. Mixed A+RBF is a control for swapping B.
Report AP and AUROC by fold/seed and paired AP deltas; 14 representations
x 4 folds x 3 seeds = 168 classification fits. Fixed Ridge(alpha=1)
reconstruction of each input angle from A/B/RBF assesses *linear*
decodability (MAE radians and R2), not invertibility. No external validation
selection, CGWO, BO or noise yet. These tabular probes do not contain the
graph model, and are not evidence of end-to-end quantum advantage.

### Workstation

Use existing environments and artifacts; no CUDA kernels executed here,
no GPU or CUDA-Q environment change required. Never delete Phase 4 caches
or checkpoints. The CPU diagnostic script is immutable-output and validates
all original run/caches, then evaluates all three seeds. It uses the
independent simulator ONLY for numerical cross-checks and fold-local
features, not to substitute for the original CUDA-Q training runs.

```bash
cd ~/projects/Quantum-Triad
git pull --ff-only
conda activate barbeq_final

python -m pytest tests/test_phase5_diagnostics.py -v -rs

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase5a_diagnostics \
    --dataset artifacts/phase2/candidate-v3 \
    --phase3-runs artifacts/phase3 \
    --phase4-runs artifacts/phase4/runs \
    --cache-root artifacts/phase4/cache \
    --threads 4 \
    --output-dir artifacts/phase5a/diagnostics-v1
```

Expected: exact candidate identity, 15 original runs independently verified,
3/3 cache comparisons, 168 grouped classification fits, compact diagnostics
and checksum manifest. If parity or fold integrity fails, stop and provide
the full error. CI can generate a training-only geometry preview using
the regenerated approved candidate; it is **not** a completed Phase 5A
run because the original CUDA-Q caches and GNN artifacts are not in CI.

Send these files:
- summary.json and run_manifest.json
- angle_endpoint_audit.csv, geometry.csv, sensitivity.csv,
  endpoint_alias.csv, jacobian_conditioning.csv, landmark_coverage.csv
- probe_summary.csv, paired_probe_AP_deltas.csv, angle_reconstruction.csv
- phase4_verified_summary.json

Keep the per-fold reports and feature distributions locally; they are
generated and checksummed for audit. Do not upload binary checkpoints or
caches. Review findings before prescribing Phase 5B circuit search, 5C
information-preserving hybrid or 5D CGWO/BO. Preserve held-out calibration,
test and Danas; simulated-noise characterization remains pending.

## Recorded CI training preview (2026-12-21)

[BarbeQ Validation workflow 50804600366](https://github.com/diem-john/Quantum-Triad/actions/runs/50804600366), implementation commit `bc5b94cbe4e2c2d74e74442f36015009daa5b6b6`, regenerated the exact approved dataset. The Phase 2 job passed and produced the [training geometry preview](validation/phase5a/ci-training-preview.json), extracted from the original CI JSON log; CI also uploaded the preview artifact. It evaluated physical/angle endpoint counts on all 87,780 training node/time rows (87,582 distinct angle vectors) and geometry using 2,048 sampled distinct rows and 8,192 sampled pairs per seed. It used the independent ideal maps, not the original CUDA-Q caches, and did not fit classifiers or make outer predictions.

| Feature | Fraction at -pi | Fraction at +pi |
|---|---:|---:|
| Wind_Speed | 0.00000 | 0.00000 |
| Delta_Wind | 0.00173 | 0.00128 |
| Distance_to_Eye | 0.00000 | 0.00661 |
| Coastal_Exposure | 0.03030 | 0.03030 |

| Representation | Three-seed mean distance Spearman | Mean five-neighbor overlap | Mean participation effective rank |
|---|---:|---:|---:|
| angle | 1.0000 | 1.0000 | 3.2891 |
| rbf | 0.5829 | 0.4759 | 2.9069 |
| a | 0.2554 | 0.2431 | 3.1480 |
| b | -0.0381 | 0.0234 | 7.5353 |

Coastal exposure reaches both RX endpoints; this demonstrates the structural alias risk occurs on the actual input domain, not that it causes the full AP gap. Branch B has weak standardized geometric agreement with the original angle representation across the three seeds. Neither geometry nor rank establishes predictive causality. Full independent cache verification, grouped probes and review remain required on the workstation before circuit optimization.

## Workstation completion and Gate 5B review (2026-12-21)

The researcher supplied the complete Phase 5A diagnostic archive. The [original
manifest](validation/phase5a/workstation-diagnostics-v1/run_manifest.json),
[summary](validation/phase5a/workstation-diagnostics-v1/summary.json),
and all 15 original text reports are preserved byte-for-byte in that directory.
Source tar.gz SHA-256: `e395617841104a6e336776617748e4e805e7706b6b8e8660ad1ebb0c8f6a0cdd`.
Original run-manifest SHA-256: `4adf54ad56a291dc3e84beacf37732e428c8b0b632e37f52e6d7fda58f29af7d`.
All 15 file checksums, all six configuration hashes, the exact candidate ID,
15/15 original Phase 4 runs as reported by the workstation verification,
168 unique probe records and 144 reconstruction records passed review.
The four assessment-fold storm inventories are disjoint, cover 82 distinct
training storms and match across seeds. AP/AUROC means and paired AP
differences were independently recomputed from the supplied probe CSV.
No new outer-validation, calibration, test or Danas predictions are reported.
The original binary caches/checkpoints were not uploaded to this review;
the workstation run verified their hashes and reported full training-cache
comparisons, which we reviewed in the supplied manifest.

| Seed | A max absolute error | B max absolute error | RBF max absolute error |
|---:|---:|---:|---:|
| 42 | 5.1332e-7 | 1.6414e-6 | 2.9802e-8 |
| 43 | 2.9265e-7 | 1.7978e-6 | 2.9802e-8 |
| 44 | 6.0462e-7 | 1.6456e-6 | 2.9802e-8 |

All checks pass the predeclared tolerance 1e-5 (zero fraction above tolerance).
The actual cache geometry reproduces the training-preview geometry to the
reported precision. B's mean distance Spearman is -0.0381, five-neighbor
overlap 0.0234, effective rank 7.5353; A's corresponding values 0.2554,
0.2431 and 3.1480. No sampled near-collision pairs met the defined criterion,
so the structural RX alias finding must not be interpreted as observed
widespread sample collisions. Counterfactual endpoint substitution on each
input gives A differences at numerical roundoff; B is not endpoint invariant.
B's median maximum fidelity to the original 8 landmarks is approximately
0.1636 across seeds, indicating weak closeness under this map/landmark
combination. Its higher local sensitivity does not translate to task-relevant
geometry. Linear decodability of original angle inputs is poor for A and B.

### Grouped diagnostic probe findings

| Representation | Mean fold AP | Mean fold AUROC |
|---|---:|---:|
| angle_cos_rbf | 0.7650 | 0.9461 |
| angle_cos | 0.7460 | 0.9414 |
| angle_a_rbf | 0.7437 | 0.9430 |
| angle_rbf | 0.7410 | 0.9436 |
| raw | 0.7280 | 0.9386 |
| angle | 0.7278 | 0.9381 |
| angle_a | 0.7240 | 0.9376 |
| angle_b | 0.7239 | 0.9363 |
| angle_a_b | 0.7203 | 0.9358 |
| rbf | 0.7108 | 0.9352 |
| cos | 0.6776 | 0.9176 |
| a | 0.2314 | 0.6716 |
| a_b | 0.2304 | 0.6683 |
| b | 0.1655 | 0.5143 |

Mean fold positive prevalence 0.15865. The width-matched classical
angle+cosine+RBF control exceeds angle+A+B by 4.47 pp, and angle+A+RBF
exceeds the full quantum augmented probe by 2.34 pp. These are fixed linear
probes on training storm folds; geometry and reconstruction do not establish
causal information loss/invertibility, and probe scores cannot be compared
directly to outer-validation GNN scores. The original Phase 4 graph means
remain A 0.51585, B 0.32911, AB 0.51202, angle+RBF 0.72314, RBF 0.64902,
angle 0.75755. No predictive quantum advantage established. Do not discard
the negative experiments.

### Recommended next stage (awaiting researcher authorization)

Gate 5B: retain the approved dataset, unchanged threshold 0.43, storm-fold
assignments, three seeds and original reports. First screen a fixed bounded
candidate family on training folds only:
1. RX/RY angle spans strictly shorter than 2*pi; monotonic nonentangling
   expectation/cosine controls, then low-depth entangling/re-uploading variants.
2. A separable local-angle fidelity baseline and centered/rescaled ZZ
   interactions with a small fixed coupling-scale sweep; include zero
   interaction. Compare 8/16/32 train-fold-selected landmarks; compare
   existing random distinct rows with coverage-oriented actual training rows.
3. Matched classical RBF and cosine/angle+RBF controls with the same fold-only
   preprocessing, landmark counts and comparable configuration budget.
4. Use train-fold AP and reconstruction/geometry as diagnostics, AP as the
   selection objective; rank before any new outer-validation graph run.
   Require independent numerical/backend parity and keep all failed trials.
   Residual features and wider CGWO/BO search follow only after the bounded
   screen is reviewed; no noise or held-out evaluation yet.

The exact candidate grid and screening budget are to be fixed in the next
implementation record, not chosen from outer-validation results.
