# BarbeQ — frozen evidence and claims register

Source: researcher-provided experiment archives, audited summary tables,
and the accepted source/configs. Phase 16 source commit `1637f77`.
See [freeze_manifest.json](freeze_manifest.json) for hashes, parity and
checkpoint lineage. The manuscript must distinguish the following cohorts:
original **validation** (Phases 3–8), Phase 9 calibration, Phase 10
original frozen held-out test/Danas, Phase 11–15 **nested development OOF**
on training storms, and Phase 16 **previously exposed historical assessment**
with one snapshot per storm. Never combine their metrics into a single
unqualified performance progression.

## 1. Benchmark (T1)

Candidate-v3, fixed risk-score threshold 0.43 (not classifier decision 0.5).
Four observed samples at 3-hour cadence (9 hours from first to last),
six-hour forecast horizon, 33 buses, four input channels (Rankine wind,
window wind change, distance to eye, coastal exposure).

| Partition | Storms | Snapshots | Bus labels | Positive labels | Positive % |
|---|---:|---:|---:|---:|---:|
| Train | 82 | 665 | 21,945 | 3,450 | 15.72 |
| Validation | 21 | 143 | 4,719 | 673 | 14.26 |
| Calibration | 14 | 83 | 2,739 | 207 | 7.56 |
| Historical test | 20 | 156 | 5,148 | 732 | 14.22 |
| Danas (separate) | 1 | 11 | 363 | 144 | 39.67 |

Historical total: 137 storms, 1,047 snapshots, 34,551 bus labels.
Source: `configs/approved_dataset.json`, `configs/phase2.dataset.json`,
Phase 2 partition audit. The older Phase 2 plan discusses a **candidate**
0.45 cutoff; the approved data and final implementation use 0.43.
Future target risk = vulnerability_curve(perturbed local wind at t+6h)
+ 0.40 × coastal exposure + capped fatigue penalty (0.05 per step,
cap 0.30, wind threshold 17 m/s). Seeded Gaussian wind perturbation
sigma 3 m/s is synthetic label generation, not quantum noise.
Labels are vulnerability proxies, not observed outages; additive
risk score can exceed one. Historical UTC timestamp and wind-knots
interpretation remain working source assumptions. Synthetic 32-branch
radial tree, 64 directed physical edges; 33 model self-loops give
97 attention edges, absent from the CTQW physical Hamiltonian.

## 2. What changed across experiments

| Phase | Purpose / observed decision |
|---|---|
| 0–2 | Clean source, runtime/parity gates, freeze candidate-v3 at cutoff 0.43 |
| 3 | 30/30 classical model×seed runs; graph validation reference |
| 4 | 15/15 ideal quantum/control runs, replacement features underperformed |
| 5A–D | Diagnose representation limits; screen circuits, add angle/kernel residual augmentation and matched optimization |
| 8A–C | 465 frozen validation noise evaluations (312 A, 153 fidelity); select A-focused candidates and matched classical controls for held-out gate |
| 9 | Calibrate frozen candidates on separate 14 storms (2,739 labels), 96 calibrators, no historical test |
| 10 | 20 previously held-out storms plus Danas; original weights and thresholds frozen; not the Phase 15 architecture |
| 11A–D | Branch B pairwise/trajectory fidelity attention, fit-only discrimination, matched capacity, negative controls; no independent test |
| 12 | Integrated dual branch; 696 fits, 20,880 epochs; beneficial comparisons but strongest controls not beaten |
| 13 | Residual kernel correction; 288 graph fits; active quantum correction in only one full-data fold; negligible benefit vs same A-only base |
| 14 | Physically motivated topology descriptor; 912 fits, 27,360 epochs; B-only fidelity improved over B-only RBF; stronger hybrid polynomial control not beaten |
| 15 | Adaptive quantum–polynomial fusion; 984 fits, 29,520 epochs; positive conditional, matched negative/null results retained |
| 16 | CUDA-Q replay; measured head + CP and CTQW; 3 seeds, 60 QCP rows, 48 CTQW scenario evaluations |

Phase 4 paired validation AP deltas: A vs angle −24.17 pp; A+B vs angle
−24.55 pp; A+B vs angle RBF −21.11 pp; B vs RBF landmarks −31.99 pp.
Source `docs/validation/phase4/workstation_gate5_evidence.json` (researcher terminal
evidence, not raw archive). Keep these in development ablation/supplement.

Phase 10 original holdout, default threshold and ideal point forecasts:
fixed quantum A + angle AP 0.69268, AUROC 0.92251, F2 0.70701; fixed angle-only
AP 0.71145, AUROC 0.92165, F2 0.69488; optimized quantum+angle AP 0.67917,
AUROC 0.91767, F2 0.70281. Source Phase 10 `point_summary.csv`.
The fixed quantum A improves F2 point estimate but not AP; paired AP delta
−0.01876 (95% CI −0.05028 to +0.01075). This is the original held-out
assessment, not evidence on the later adaptive model.

## 3. Primary developmental kernel findings (T3)

Primary metric: equal-outer-fold AP, not pooled AP; four outer storm-grouped
folds and three inner folds, three outer seeds. Full-data means refer to
100% of available outer fit storms, not all 137 storms. Confidence intervals
are 2,000-draw paired whole-storm exploratory bootstrap intervals,
conditional on the fitted models, not multiplicity-adjusted.

| Phase / contrast | AP delta (pp) | 95% CI (pp) | Interpretation |
|---|---:|---:|---|
| 12 quantum A+B vs plain | +3.12 | [+0.69,+4.64] | Hybrid representation benefit |
| 12 quantum A+B vs same A-only | −0.67 | [−1.74,+0.13] | No established incremental B benefit |
| 12 quantum A vs matched sine A | +2.34 | [+0.33,+3.87] | Conditional expectation-feature benefit, not kernel-only |
| 12 quantum B vs RBF B | −2.29 | [−4.23,−0.17] | Classical advantage in this setting |
| 13 residual quantum B vs same A-only | ~0.00 | [−0.25,+0.06] | Incremental correction unsupported |
| 14 topo quantum B-only vs topo RBF B-only | +1.59 | [+0.23,+2.55] | Direct matched isolated B comparison; below 2 pp practical target |
| 14 quantum A + topo quantum B vs plain | +4.14 | [+2.06,+5.09] | Hybrid advantage against plain |
| 14 same A + topo quantum B vs A-only | +0.35 | [−1.01,+1.72] | Incremental effect uncertain |
| 14 same A + topo quantum B vs A+topo polynomial B | −1.49 | [−3.32,+0.37] | Strong polynomial control competitive |
| 15 adaptive Q+P vs plain | +5.29 | [+1.74,+7.67] | Hybrid improvement |
| 15 adaptive Q+P vs equal Q+P | +0.76 | [+0.04,+1.37] | Adaptive mixture benefit in development |
| 15 adaptive Q+P vs same A-only | +1.55 | [−1.25,+4.44] | Incremental Branch B not established broadly |
| 15 adaptive Q+P vs P+P | −0.01 | [−0.67,+0.80] | Near-identical point estimates; not equivalence |
| 15 adaptive Q+P vs RBF+P | −0.55 | [−1.27,+0.25] | Strong matched control competitive |
| 15 adaptive Q+P vs linear+P | −0.47 | [−2.45,+1.02] | Strong matched control competitive |
| 15 adaptive Q+P vs Q+Q, B moderate noise, 8192 shots | +3.43 | [+0.84,+5.52] | Conditional simulated noisy hybrid benefit |
| 15 adaptive Q+P vs Q+Q, joint moderate noise, 8192 shots | +3.80 | [+0.64,+6.21] | Conditional simulated noisy hybrid benefit |

Source: all equal-fold AP comparisons, including non-significant and
negative results, in `paired_equal_fold_AP.csv` (268 rows) reproduced
from Phase 12–15 archived `paired_storm_bootstrap.csv`.
All phase 12–15 registered full-data and sample-efficiency advantage
signals failed. None establishes computational quantum advantage or
independent predictive confirmation. At 25% and 50% data some AP
contrasts improve, but not consistently against the complete matched
control roster; do not claim general sample efficiency.

Phase 15 primary (ideal, default threshold, 100% availability) AP 0.76620,
AUROC 0.94456, F1 approximately 0.6407, F2 0.63081, accuracy 0.89619.
Plain AP 0.71331; A-only 0.7507; equal Q+P 0.7586; Q+Q 0.7556;
P+P 0.7663; RBF+P 0.7717; separable+P 0.7654; linear+P 0.7709.
Source Phase 15 `fold_summary.csv`. Quantum A is retained in these
kernel-slot controls; the sine-A controls are separate. Do not describe
RBF+P with quantum A as an entirely classical architecture.
B-only moderate 8192-shot simulation AP 0.79403, joint 0.78865.
B-noisy improvement vs ideal +2.78 pp [0.18,5.47]; joint improvement
+2.25 pp [−0.34,+4.44]. Not evidence that noise generally improves
performance. Joint noise augmentation signal failed; no best-case
cross-condition comparison as primary claim.

### Exact final architecture / notation

Backbone hidden vector h = temporal convolution, graph attention, BiLSTM,
temporal attention. A is 16 expectation features over four times, not
itself a pairwise fidelity kernel. B uses a 4×4 topology-conditioned
history: inverse path-impedance weighted ancestor and descendant wind,
half parent-minus-children wind, static descendant fraction.
The feature state uses RY/RZ reuploading and RZZ interactions (0,1),
(0,2),(0,3),(1,3); four qubits, eight bounded circuit parameters.
K_Q(z,z') = |<psi(z')|psi(z)>|². Separable control removes RZZ.
Landmark features: k(z,L)(K_LL + 0.05 I)^(-1/2), using 16 fit-only
landmarks and 24 fixed-budget centered-label-alignment trials.
Phase 15 freezes Phase 14 banks. Normalized degree-two polynomial B is
the second slot. h_f = h + g_A P_A(A) + g_B[alpha P_1(B_Q) +
(1-alpha) P_2(B_poly)], alpha = sigmoid(w_mix^T h + b_mix),
(g_A,g_B)=sigmoid(W_g h + b_g). Same nominal capacity; duplicate-slot,
equal, zero, classical/separable controls. No CGWO or new BO in this
final architecture. Earlier A+B weighted concatenations/attention models
are ablations only. Simulated state-vector and mixed-state computations
in Phases 12–15 use NumPy/reference noise methods; neural training on
GPU; do not describe all phases as executed on CUDA-Q.

## 4. Phase 16 measured QCP (T5)

Actual CUDA-Q 0.16 NVIDIA target simulation for ideal A/B state generation,
quantum readout and CTQW. PyTorch 2.6 CPU backbone. No PennyLane fallback.
One chronological middle snapshot per storm (61 original fold-0 fit storms,
14 separate calibration storms, 20 historical assessment storms, one Danas
snapshot). Only fold 0 / 100% / qp_adaptive checkpoint for each seed.
Frozen graph replay maximum error 7.31e−7. New quantum readout fitted
using PCA and class density difference solely on fit rows. Rank-eight
projective measurement basis on four qubits, measured bit q0,
s(x,y)=1−N_y/M, finite sample rank ceil((n+1)(1−alpha)), alpha=0.10.
Quantum measurements, classical conformal sorting and set formation.
Calibration and test use matched conditions. 2% readout bit-flip,
not a complete gate-noise model and not hardware calibration.

### Table — historical selected snapshots, pooled calibration, seed means (%)

| Condition | AP | AUROC | F1 | F2 | Accuracy | Overall coverage | Positive coverage | Empty sets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen graph CP | 49.51 | 90.04 | 57.41 | 59.12 | 88.38 | 80.61 | 44.96 | 11.92 |
| Exact quantum readout | 51.08 | 90.83 | 61.25 | 68.11 | 87.83 | 82.32 | 67.44 | 8.59 |
| Measured 256 shots | 50.35 | 90.72 | 60.87 | 68.49 | 87.42 | 83.08 | 68.60 | 7.42 |
| Measured 1024 shots | 51.33 | 90.88 | 60.81 | 67.89 | 87.58 | 83.13 | 67.83 | 7.83 |
| 1024 shots, 2% noise | 51.87 | 90.66 | 60.94 | 67.95 | 87.68 | 82.47 | 67.83 | 8.28 |

All four quantum conditions improve F1, F2 and positive coverage in
3/3 seeds, but AP improves in only 1/3 seeds (mean positive).
256-shot recall improves 60.47%→74.81%; precision drops 55.31%→51.48%.
F2 +9.37 pp; positive coverage +23.64 pp, **not** 23.64% relative.
Pooled coverage below nominal 90% in every condition; calibration
positive 29/462 (6.28%) vs assessment positive 86/660 (13.03%).
Within-storm dependence means pooled per-bus nominal coverage cannot
be asserted as storm-level guaranteed coverage. Storm-max rule, 14
calibration storms, rank 14: baseline 99.85% marginal / 96.67%
simultaneous / 38.08% singleton / size 1.619; measured 1024 shots
100% / 100% / 6.77% / size 1.932. This is a coverage-efficiency tradeoff,
not proof of universal statistical calibration or useful certainty.
Danas selected snapshot all 33 positive proxies; AP/AUROC undefined,
no independent generalization estimate. No Phase 16 confidence intervals
were prespecified or computed; report descriptive seed means/std and
per-seed consistency, not significance.

## 5. Phase 16 CTQW (T6)

Six qubits, bus labels basis 1–33, padding state 0 and 34–63. Unweighted
active adjacency Hamiltonian H; first-order 8-step Trotter product at
dimensionless t=1; 2048 shots per starting bus, transition threshold
0.002. Candidate components from symmetrized maximum measured
transition probabilities, reference from classical graph connectivity.
48/48 exact simulated-state and shot component partition agreement.
18 seed-specific unique graph evaluations, duplicates cached; not 48
independent physical graphs. Zero invalid shots; maximum transition-
probability error vs matrix exponential 0.060651 (not exact continuous
evolution). The exact label refers to state-vector simulation of the
Trotter circuit. No CTQW gate/readout noise in this bounded phase.
7,983,360 QCP evaluation shots and 1,216,512 CTQW evaluation shots
(excluding preflight and pilots). No speedup benchmark.

| Contingency | Active branches | Components including failed singletons | Root component buses |
|---|---:|---:|---:|
| Intact | 32 | 1 | 33 |
| Bus 6 isolated | 29 | 4 | 12 |
| Bus 6,18,25 isolated | 27 | 6 | 11 |
| All buses isolated | 0 | 33 | 1 (failed singleton; not energized) |

Bus 6: root component [1,2,3,4,5,19,20,21,22,23,24,25];
candidate A buses 7–18; candidate B buses 26–33; singleton failed
bus 6. Root-component membership does not imply energized supply.
Danas descriptive mean scenario counts (three seeds, source raw CSV;
corrects rounded flagged-bus counts in the earlier chat summary):

| Scenario policy | Flagged buses | Root component buses |
|---|---:|---:|
| Point decision | 19.33 | 13.67 |
| Singleton hazardous set | 15.33 | 17.67 |
| Conservative containing 1 or empty set | 23.67 | 9.33 |

CTQW exposes topological partitions after predicted disconnections;
no switch-selection optimization, load/generation balance, voltage,
thermal or power-flow feasibility. Do not equate component agreement
with island energization, actual restoration, or a quantum speedup.

## 6. Claim-to-evidence policy

| Claim | Decision |
|---|---|
| Quantum-kernel integration meaningfully enhances graph learning under selected conditions | Support with matched Phase 14 B-only comparison and Phase 15 hybrid/noise contrasts; disclose strongest controls, uncertainty and repeated development |
| Quantum branch enhances all settings or reaches 90+ on every metric | Reject |
| All four named quantum mechanisms implemented | Supported, with Branch A accurately called expectation features; Branch B actual fidelity kernel |
| QCP improves risk-sensitive uncertainty | Supported descriptively: positive coverage and F2; pooled target missed and storm-max ambiguity disclosed |
| CTQW matches topology across tested cases | Supported; simulation, finite shots, cached duplicate graphs, thresholds, no electrical feasibility |
| End-to-end physical QPU or all historical phases CUDA-Q | Reject; actual Phase 16 simulator target NVIDIA, earlier references differ |
| General, independent or computational quantum advantage | Reject; study scopes/flags explicitly false |
| Previously reported legacy 96–98% accuracy applies to final benchmark | Reject; not comparable; use only frozen candidate-v3 metrics |

For manuscript writing, cite the corresponding archive and method source,
not this handoff alone. `freeze_manifest.json` identifies immutable inputs;
`paired_equal_fold_AP.csv` preserves all phase 12–15 primary AP contrasts;
`phase16_qcp_summary.csv` and `phase16_ctqw_summary.csv` provide source-
derived seed-level summaries for plotting. Full archived raw predictions,
counts, fit evidence, manifests and logs remain on the workstation.
