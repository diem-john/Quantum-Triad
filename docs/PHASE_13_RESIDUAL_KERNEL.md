# Phase 13 — cross-fitted task-adaptive residual quantum fidelity

## Motivation and accepted predecessor

Phase 12 (7920315, summary manifest
d36bdb79dcade98156d2744f5b6a3a1f81a0249b444e3cd857ff3aa5415a8609)
completed 696 fits, 20,880 epochs and 588 outer prediction sets. Review
checked five inventories, 348 checkpoints, 64 bank memberships, 256
landmark Gram matrices, all raw scores, inner thresholds, and full
2,000-draw paired bootstrap table replay (completed after the initial
chat review). Raw full training feature tensors and model retraining
were not part of the archive review.

Primary equal-outer-fold AP: plain .71331; classical A .72789; quantum
A .75127; B-only RBF .74280; B-only quantum .71986; quantum A+B .74453;
classical A+polynomial .75843. Quantum A minus classical A +.02338,
pointwise storm bootstrap CI [.00329,.03868]. B-only quantum minus
RBF -.02294 [-.04232,-.00172]. Both development-signal flags were false.
The interacting circuit had modest positive contrasts over zero-ZZ
with quantum A at 50% and 75% data, but not overall superiority.
A+B under simultaneous moderate noise and 8192 shots AP .72740,
compared with .74453 ideal. No independent predictive or computational
quantum advantage. The researcher approved the next targeted step.

## Intended change

Make B an incremental predictor of residual risk rather than another
representation of the original label. Preserve the actual fidelity
K_theta(x,z)=|<phi_theta(x)|phi_theta(z)>|^2 and the four-qubit Phase 12
physics circuit. Branch A is the existing fixed expectation map plus
STGNN, or its matched classical SINE control plus the identical STGNN.
The second branch is now a Nyström logit correction to a *frozen* A
predictor, not the previous joint residual-gate network.

For each fit group, obtain predictions p_i from models that did not
observe the storm containing i. Optimize centered alignment of the
kernel against r r^T where r_i=y_i-p_i. The original label alignment
variants use the same correction head and budget; they isolate the
objective change. The base neural probabilities are weighted-BCE
scores and may be uncalibrated; the residual is a learning signal,
not a calibrated estimate of error probability.

Same bank of 16 fit-only maximin landmarks and same class-balanced
storm-weighted alignment sample (up to 64 rows per class), same
24 objective calls/family, same Phase 12 bounds, ideal Gram ridge .05.
Residual targets depend on the base family, so quantum/classical A
use their own cross-fitted probabilities but the same sample and bank.
Different kernel families have different parameter dimensions; equal
objective-call count is not equal compute budget.

Fit a 16-term ridge-penalized logistic correction with the cross-fitted
base logit as fixed offset:
    p_AB = sigmoid(logit(p_A) + alpha (phi_B - mu)^T beta).
The mean mu is fit-only whole-storm weighted; the loss and regularizer
use storm-balanced fit weights, no free intercept. The base logits for
nonzero corrections are clipped at 1e-5 and 1-1e-5. The kernel head is
fitted on all fit labels and out-of-fold base scores, not assessment
labels. Select ridge in {.001,.01,.1} and shrinkage in {.25,.5,1} or
the exact no-correction option using mean inner-fold AP, tied in favor
of zero and then smaller shrinkage/stronger ridge. Zero is an important
negative outcome, not a quantum gain. The decision threshold is max
F2 on the selected inner OOF scores, never the outer assessment.
The final correction is built from seed-42 cross-fitted scores and
shared across final base refits at 42,43,44; resulting intervals are
conditional on the selected folds, subset, and fit protocol.

## Strict group nesting

Keep candidate-v3 (.43 risk cutoff), four archived outer folds,
three archived inner folds and four nested label-availability levels
25%,50%,75%,100%. No new data, original validation or exposed Phase 10
holdout/Danas predictions. For one outer training subset, let G0,G1,G2
be its three disjoint inner assessment storm groups.
- Train three deeper base models, one per G_j, each predicting the
  other two groups. Train three ordinary inner base models, each
  on two groups and predicting the third. Each A family shares its
  own predictions across all associated B correction controls.
- When G_k is inner assessment, only the two other groups supply
  residual training labels and cross-fitted predictions: predict
  each using the base trained on the other. G_k is never used by
  those residual generators or the inner kernel/head.
- Use the ordinary inner assessment predictions for the inner
  thresholds/shrinkage selection. Once frozen, the outer correction
  fits all available training storms using the stitched ordinary
  inner base OOF scores; neural base refits on all available training
  storms before predicting the untouched outer assessment group.
- Both classes present in every actual archived deep group at every
  fraction; some small groups contain very few positives. This is a
  deliberate stress test, not an excuse to resample or use excluded
  labels. Identical groups across all methods. Subset uncertainty is
  conditional on one nested draw.

## Comparators and workload

All 12 models at all four fractions:
q_a and c_a (quantum and classical A baseline);
q_a_res_quantum, q_a_res_sep, q_a_res_rbf, q_a_res_poly;
c_a_res_quantum, c_a_res_sep, c_a_res_rbf, c_a_res_poly;
q_a_label_quantum, q_a_label_rbf.
Primary q_a_res_quantum. A-only graph network inherits archived
Phase 11B plain anchor and zero B input, 30 epochs, matched
initialization and parameter inventory. Correction heads have the
same nominal rank and regularization; baseline has zero correction.
All model predictions share identical base scores for a given A,
seed, fold, availability, and noise condition. Graph fit workload
2 A families × (3 deep + 3 inner + 3 refit) × 4 fractions × 4 folds
= 288 graph fits, 8640 epochs (72 / 2160 per fold).
Soft head fitting separately: 10 B variants × 3 ridge fits ×
4 fit groups × 4 fractions × 4 folds = 1920 small CPU fits. There
are 36 ideal OOF scores each fraction, 48 additional noise OOF
scores at full availability, 192 pooled OOF arrays and 768 outer
prediction sets. Save 96 outer base checkpoints, train membership,
crossfit scores, candidate grid scores, bank/target/trace, correction
coefficients, elapsed time, initial weights hash, final choices and
noise raw probabilities. This is NOT end-to-end joint quantum
circuit training, neither a claim that the corrected model is
universally superior nor a guarantee of 90% metrics.

## Noise and resources

At full availability, freeze the selected quantum correction
parameters, ideal Gram whitening, coefficients and thresholds.
Replay A-only, B-only and joint moderate Phase 8 noise on the
primary model, and A-only on quantum-A base. Exact and three
8192-shot replicates. The quantum B channel is sequential
compute-uncompute survival, not a PSD noisy kernel; use ideal
whitening without diagonal correction. A uses exact joint-bitstring
probabilities and joint-shot expectations. If zero selected on a
fold, B noise is ineffective there; report the active fold count.
Noise uses CPU NumPy (not CUDA-Q hardware); all graph training can
run on the 3 RTX 2080 Ti GPUs. Record parity, paired counts, shots,
logical gates and wall times. No speedup or QPU claim.

Primary endpoint equal-outer-fold AP; pooled AP, AUROC, F1/F2,
precision, recall and other metrics reported separately. Bootstrap
2000 whole-storm paired draws with outer-fold strata and shared
seeds/replicates; pointwise conditional intervals, not multiplicity
adjusted. Full-data development signal requires a nonzero selected
correction in all four folds plus AP difference >=.02 and positive
lower CI against all eleven registered alternative models. Reduced-data signal uses the
mean of 25/50/75% paired contrasts against all these controls.
A positive signal still cannot establish independent predictive
advantage on repeatedly investigated original training storms.
New storm-disjoint observations and, preferably, observed utility
outage labels are needed; fresh independent data and new calibration
remain blocked. No change to prior label cutoff, external holdout,
or QCP/islanding procedure.

## Workstation: single integrated workflow

Existing approved prior artifacts must remain unchanged. Phase 12
root is artifacts/phase12/full-v1 (contains summary and runs).

```bash
cd ~/projects/Quantum-Triad
git switch feature/barbeq-quantum-kernel-attention
git pull --ff-only origin feature/barbeq-quantum-kernel-attention
conda activate barbeq_final
git status --short
python -m pytest tests/test_phase13.py tests/test_phase12.py tests/test_progress.py -v -rs
python -m scripts.launch_phase13 \
    --dataset artifacts/phase2/candidate-v3 \
    --phase10 artifacts/phase10/summary-v1 \
    --phase11a artifacts/phase11a/summary-v1 \
    --phase11b artifacts/phase11b \
    --phase11c artifacts/phase11c \
    --phase11d artifacts/phase11d \
    --phase12 artifacts/phase12/full-v1 \
    --gpus 0 1 2 --threads 2 \
    --output-root artifacts/phase13/full-v1
```

Require clean tree, all tests passing, three distinct GPUs and all
prior inventories. The launcher audits, schedules four folds, shows
real aggregate/per-fold tqdm epoch counts and ETA, noise stage, and
bootstrap score-set progress. Epoch ETA excludes kernel alignment,
CPU correction, archive and verification overhead. The first three
folds run concurrently, fourth on first free successful GPU.
If interrupted, rerun with --resume; complete fold outputs are
retained and verified. If incomplete published output directories
exist, preserve them and use a fresh root.

Summarization rebuilds kernel banks, residual targets, correction
heads, grid scores and final corrected predictions from the stored
base scores and raw approved dataset, checks noise simulation and
fits; summary verification replays score-based statistical tables
and checks inventories/choices/thresholds without retraining GPU
models. The complete archive is
artifacts/phase13/full-v1/phase13-review-v1.tar.gz.
Upload for review. No intermediate approval gates.

## Validation at development time

Actual archived fold/subset IDs and labels checked for all 16
outer-fraction combinations; core tests covering residual target,
strict cross-fit, zero fallback and statistical tables passed.
Local environment lacks PyTorch/pytest/tqdm: actual neural training
and workstation progress bars must be tested there. Shortened synthetic four-fold workflow completed all 288 mock graph
fit records, circuit maps/heads/noise, 192 pooled score sets, aggregate
statistics and seven-table verification. One epoch, three alignment
trials and five bootstrap draws for smoke only; mock base scores are
not scientific evidence.
