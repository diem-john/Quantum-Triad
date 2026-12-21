# Phase 5B — Bounded ideal quantum circuit screen

[Gate 5B approval](../configs/approved_phase5b.json) follows the verified
[Phase 5A report](validation/phase5a/workstation-diagnostics-v1/summary.json).
All original caches agreed within 1e-5 and the fixed linear probes showed
weak quantum feature discrimination. Keep all negative Phase 4/5A evidence.
No outer-validation, calibration, test or Danas prediction, no change to the
approved 0.43 synthetic vulnerability threshold, no graph fitting, CGWO,
Bayesian optimization or noise in this phase.

## Fixed design

The existing physical-to-angle transform is unchanged. Let t=(x+pi)/(2*pi)
for the original clipped input x in [-pi,pi]. Remap directly to theta=t*s,
where s=pi/2 or pi. This avoids the full-period endpoint alias of the original
RX embedding; it does not undo earlier physical clipping or guarantee
information preservation.

**A circuit:** four local RX or RY gates, then 0, 1 or 2 seeded Rot/CNOT
ring layers; the two-layer data-reuploading version applies the same data
angles before layer 2. Ring range 1 then 2. A measures Z on all four wires.
Weights are fixed, legacy RandomState(seed), same (2,4,3) tensor across
candidate circuits. No variational training. For depth 0, RX and RY yield
the identical analytic cos(theta); only RY is included to avoid duplicate
candidates. Seven four-channel classical controls per span: cosine, sine,
shifted cosine (pi/4), centered tanh, fixed random-mix cosine, sine and
tanh. Random-mix weights W ~ N(0,1)/2 and biases uniform [-pi,pi] use the
same declared seeds; no tuning beyond the fixed grid.

**B circuit:** RY product state with each theta, followed by a commuting
four-edge ring ZZ interaction. u=2*t-1, so -1 <= u_i <= 1. Each pair applies
exp(-i lambda*u_i*u_(i+1)*Z_i*Z_(i+1)) for lambda in {0,0.1,0.25,0.5}.
The previously proposed coupling scale is implemented with centered
unit-domain features, NOT the previous (pi-x_i)(pi-x_j) phase.
The output comprises fidelities to train-fold landmarks. Lambda=0 is
exactly the separable classical product kernel
K(x,l)=product_i cos^2((theta_i(x)-theta_i(l))/2). It is an explicit
noninteracting reference, not evidence of an entangling quantum advantage.
Both zero-layer and zero-coupling closed forms are numerically tested.

**Landmarks:** initial 8. Draw actual distinct fold-fit rows either by
a seeded permutation or deterministic coverage (nearest to fold-fit
standardized centroid, then farthest-point selection). A bank of 32 nested
actual rows is constructed so increasing the landmark count preserves the
prefix. Coverage may favor outliers; keep both policies. Standardization
and landmarks use ONLY fold-fit rows, never assessment storms. RBF controls
use the same bank, same fold-fit standardized original angle input, and
eight fixed gamma values from 1/32 to 4.

| Family | Initial configs | Extra refinement |
|---|---:|---:|
| A quantum | 14 | 0 |
| A classical | 14 | 0 |
| B quantum | 16 | 4 |
| B classical RBF | 16 | 4 |
| Raw and angle references | 2 | 0 |

The top two completed B configurations within each respective family
are refined with 16 and 32 landmarks (four extra each). 62 + 8 = 70 unique
configuration trials; 3 seeds × 4 original storm folds = 840 total
logistic fits. The original saved Phase 5A report is checked against the
Gate 5B manifest digest and all file hashes, and all fold assessments are
reconstructed and compared exactly. Mean fold AP is the primary screen,
mean fold AUROC the tie-break, then ID. Class-balanced logistic C=1,
train-only flattened-window StandardScaler, 1000 max iterations.
Candidate and fold failures (including convergence warnings) stay in the
trial ledger, and incomplete candidates are not eligible. A complete run
requires every planned fit and no recorded errors. Select top overall A/B
and retain best interacting A/B even when a separable exact classical
control ranks first. Shortlist reconstruction and geometry are diagnostic
only. Equal configuration counts do not mean identical computational cost.

This is adaptive screening within the training folds, not an unbiased
estimate of generalization of the selected candidates. Do not claim
predictive quantum advantage, hardware speedup, or entanglement causality
from these numbers. The exact small-state NumPy simulator is used for
screening speed; it is not a CUDA-Q GPU benchmark.

## Workstation execution

Use the existing reference environment (no new package installations).
First run the fixed screen.

```bash
cd ~/projects/Quantum-Triad
git pull --ff-only
conda activate barbeq_final
python -m pytest tests/test_phase5b_screen.py -v -rs

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase5b_screen \
    --dataset artifacts/phase2/candidate-v3 \
    --threads 4 --output-dir artifacts/phase5b/screen-v1
```

Default Phase 5A source is the archived, verified workstation report in
docs/validation/phase5a/workstation-diagnostics-v1. No need to re-upload
binary features/checkpoints. The output is immutable and contains all
trial records, configuration inventory, ranked list, selected candidates,
matched family AP deltas, fold/landmark evidence, and shortlist diagnostics.
Expected: 840 fits, zero failed fits, screen_complete=true. If failures
occur, the output ledger is retained and the command returns nonzero;
send the error/summary, do not discard or silently repeat.

### Backend parity for screening shortlist

Before graph training, compare shortlist against PennyLane and CUDA-Q
on real fold-0 training rows and, for B, that exact fold's selected
landmarks. The new A and B kernels are evaluated independently; ideal
expectation/fidelity matrix errors must be <=1e-5. The CUDA-Q parity script
includes PennyLane reference calculations and rejects any incomplete
screen, changed manifest or altered bank. It executes the best overall
and best interacting A/B, deduplicated, for seeds 42/43/44. No sampling,
density matrices, training or artificial noise.

```bash
conda activate barbeq_cudaq
CUDA_VISIBLE_DEVICES=2 python -m scripts.preflight --profile cudaq --require-gpu

CUDA_VISIBLE_DEVICES=2 BARBEQ_PHASE5B_CUDAQ_TARGET=nvidia \
    python -m pytest tests/test_phase5b_cudaq_parity.py -v -rs

CUDA_VISIBLE_DEVICES=2 python -m scripts.check_phase5b_parity \
    --screen-root artifacts/phase5b/screen-v1 \
    --backend cudaq --target nvidia \
    --output-dir artifacts/phase5b/parity-v1
```

If the chosen A circuit does not entangle, label it nonentangling, and if
a B map has zero interaction, label its fidelity classically equivalent.
Neither requires GPU computation in a deployed classical pipeline.

Submit the two compact directories (no binary models):
```bash
tar -czf artifacts/phase5b/screen-parity-v1.tar.gz \
    -C artifacts/phase5b screen-v1 parity-v1
```

Stop for review after 5B. 5C graph residual architecture, CGWO, BO,
uncertainty calibration, CTQW and simulated noise remain separate stages.

## Recorded approved-training CI screen (2026-12-21)

[CI workflow 50809361282](https://github.com/diem-john/Quantum-Triad/actions/runs/50809361282)
on implementation commit `39b8911ce47d723ecf02102531affff9ae15e947` passed all three jobs.
Core: 35 passed, 3 expected dependency-related skips; reference: 83
passed including PennyLane parity for 22 distinct circuits.
The Phase 2 job independently regenerated the exact approved dataset
and completed the Phase 5B screen (840/840 fits, zero failures), with the
original 5A fold/report hashes verified. The [entire CI artifact](validation/phase5b/ci-screen/run_manifest.json)
is archived byte-for-byte in that directory. Source artifact ID 17440158862,
ZIP SHA-256 `a3603897a9ca0a61ebca94b36bb745a284111b5dc6f373f3675e28ce284d6363`.
All original manifest hashes match; 840 unique trial keys and ranking AP/AUROC
were independently recomputed.

| Candidate | Mean fold AP | Mean fold AUROC |
|---|---:|---:|
| aq_full_ry_d0 (classically equivalent cosine) | 0.691630 | 0.934154 |
| aq_half_rx_d2_reupload (best entangling A) | 0.647842 | 0.903923 |
| ac_half_sin (best A control) | 0.726551 | 0.937083 |
| bq_half_zz0.25_coverage_l32 (best B) | 0.783922 | 0.949084 |
| bc_gamma0.03125_coverage_l16 (best RBF control) | 0.789472 | 0.946589 |
| bc_gamma0.03125_coverage_l32 (same-width RBF control) | 0.784462 | 0.945252 |

Original Phase 5A B mean AP 0.165539; redesigned B improves by 0.618384
on the same training folds (adaptive search, different landmark count).
Best B remains 0.005549 below best RBF in AP; at 32 coverage landmarks
it is 0.000540 below matched RBF in AP and 0.003832 above in AUROC.
The same 8-landmark coverage B variant has AP 0.756940 at lambda=.25
versus 0.745438 at lambda=0; this is a descriptive matched comparison,
not an entanglement-causality test, and zero interaction was not
among the two B parents refined to 32 landmarks. The 32-landmark B
improvement cannot be attributed solely to interactions.

Shortlisted B's mean training-assessment geometry distance Spearman 0.792608,
five-neighbor overlap 0.435327, linear angle reconstruction mean R2
by input 0.996824, 0.998298, 0.998833, 0.997900. The matched RBF winner
has Spearman 0.928539 and overlap 0.722998. These geometry measurements
use *inner assessment folds* and are not exactly the same sampling
protocol as the Phase 5A full-training geometry. The screen is promising,
but still requires original workstation repetition and actual CUDA-Q
NVIDIA shortlist parity before graph evaluation. Equal scores across
seeds for deterministic coverage banks reflect the fixed circuit and
deterministic selection; they are not evidence of zero uncertainty.
No Phase 5B outer validation/test predictions, GPU simulator speedup,
noise robustness, or quantum predictive advantage established.
The workflow also ran its inherited fixed Phase 3 regression integration
before this independent screen; its validation outputs did not enter
the 5B selection. That redundant outer-validation regression is removed
from subsequent CI to keep the new screening stage clean.

## Accepted workstation screen and CUDA-Q parity (2026-12-21)

The submitted workstation archive `screen-parity-v1.tar.gz` has SHA-256
`cfbcf60d5b805203a05ef2b43b918102de8564870d1e185e2a99d802f3084321`.
All 13 original files are preserved without modification in
[workstation-screen-parity-v1](validation/phase5b/workstation-screen-parity-v1/screen-v1/run_manifest.json).
Both manifests report clean tracked worktrees at commit
`fe266b45483b2a24ba987c9389dd2917a0610ba7`. The dataset and approval identity
are identical in both manifests; all 11 referenced file hashes match.
Screen manifest SHA-256:
`7edda0fa03bb1097f4462971493078324878579ca46e23f4d882ddb6098cd764`.
Parity manifest SHA-256:
`9f9100884d00208e41f83b0bdc7cc11df68fdbef6b29cacf6e9bcc5f6e864455`.
The parity summary links to this exact screen manifest.

The 840 distinct candidate/seed/fold fits are all successful. Ranking
AP/AUROC were independently recomputed to floating-point precision.
Shortlisted configurations and full fold-local landmark evidence are
identical to CI. The workstation scores reproduce the CI result closely
(e.g., best B AP differs by -0.00038023); scores need not agree bitwise
across software and hardware environments.

| Candidate | Workstation mean fold AP | Mean fold AUROC |
|---|---:|---:|
| aq_full_ry_d0 (classically equivalent cosine) | 0.691630 | 0.934154 |
| aq_half_rx_d2_reupload (interacting A) | 0.647842 | 0.903923 |
| ac_half_sin (A control) | 0.726551 | 0.937083 |
| bq_half_zz0.25_coverage_l32 (interacting B) | 0.783542 | 0.949039 |
| bc_gamma0.03125_coverage_l16 (best RBF) | 0.789414 | 0.946651 |
| bc_gamma0.03125_coverage_l32 (matched-width RBF) | 0.784285 | 0.945175 |

Redesigned B improves over original 5A B (AP 0.165539) by 0.618003,
but this is adaptive within-training screening and also changes
landmark count. Best B trails best RBF by 0.005872 AP; relative to
matched-width RBF it trails by approximately 0.000743 AP and leads by
0.003864 AUROC. These are descriptive differences, not significant
advantages. A's best circuit is analytically equivalent to classical cosine
and its screened entangling alternative trails the classical sine control.
At eight coverage landmarks, B coupling 0.25 scores 0.757149 versus
0.745457 for coupling zero; a matched 32-landmark zero-interaction
ablation is still needed.

GPU 2 (CUDA_VISIBLE_DEVICES=2, CUDA-Q 0.16.0, nvidia target) independently
passed all 9 sampled shortlist parity checks at tolerance 1e-5:
12 training rows per A candidate/seed; 12 sampled rows plus 32 fold-0
training landmarks for B. Maximum CUDA-Q versus analytic errors across
the three seeds were 2.081e-7, 3.435e-7 and 1.299e-7, respectively.
Maximum analytic versus PennyLane error was 1.111e-15.
See [parity evidence](validation/phase5b/workstation-screen-parity-v1/parity-v1/parity_summary.json).
The screen elapsed about 140 seconds; that is not a GPU speedup
measurement. Parity on sampled ideal circuits is not proof of full-cache
agreement, actual quantum hardware performance, or noisy robustness.

**Decision: Phase 5B evidence accepted; Phase 5C awaits human approval.**
No held-out test/calibration/Danas predictions have been generated in 5B.
The threshold remains 0.43 and labels are synthetic vulnerability proxies.

## Proposed Gate 5C — fixed graph feature augmentation (not yet approved)

Carry the selected interacting A and B into graph experiments, retaining
the original angle inputs through direct concatenation rather than forcing
a lossy replacement. Build the full-training coverage bank once on the
approved training partition only, store exact row indices, ordering and
hashes; standardize RBF inputs with training data only. Use the identical
32-landmark bank for interacting B, the zero-interaction product kernel,
and matched RBF, with the 16-landmark RBF using its prefix. No new circuit
screen, risk label change, CGWO or Bayesian optimization at this gate.

Proposed 13 fixed graph conditions (seeds 42, 43, 44; 39 fits):
angle-only, B32, RBF32, product32, RBF16, angle+B32, angle+RBF32,
angle+product32, angle+RBF16, angle+interacting A, angle+sine-A-control,
angle+interacting A+B32, angle+sine-A-control+RBF32.
Keep the same graph backbone and training/early-stopping policy,
with equal feature widths and parameter counts for matched comparisons;
report count changes relative to angle-only. Audit features and manifests,
including numerical parity/cache checks, before training and use the
approved validation partition for checkpoint/threshold selection as in
Phase 3. Report mean/SD AP, AUROC, F1/F2 and recall, paired seed deltas,
per-storm performance and separately timed feature generation and model
training. Do not treat the already-used validation partition as an
independent final test. Retain all positive and negative results and
stop for review. Calibration and held-out predictions, noise/shot
robustness, CGWO/BO and CTQW are later separately approved work.

### Gate 5C authorization recorded

The researcher subsequently approved the recommendations. See [Gate 5C approval](../configs/approved_phase5c.json) and the [Phase 5C implementation and workstation procedure](PHASE_5C_GRAPH_AUGMENTATION.md). The original 5B report and selection evidence remain unchanged.
