# Gate 9 — frozen quantum-assisted split conformal calibration

Researcher approved following Phase 8C (465 consolidated noise runs,
180 equal-storm and 120 pooled comparisons). Preserve both quantum Branch A
variants and six classical controls, each at seeds 42,43,44. Archive binds
the accepted original Phase 8C report; no model/feature fitting on calibration,
hyperparameter changes, decision threshold changes, or held-out scoring.

## Dataset and frozen model guard

The original approved candidate-v3 has 14 calibration storms, 83 snapshots,
2,739 bus labels (207 positive). Calibration storms must be disjoint from
train, validation, and test. Inherited dataset verification checks the full
artifact's hashes and structural integrity (including held-out metadata and
labels), but exposes no held-out model inputs or predictions. Only train and
validation provenance, original validation replay, and calibration tensors
are supplied to the Phase 9 model workflow. Independently verify the
original Phase 5D run manifests and checkpoint hashes from Phase 8C.
Reconstruct training-only feature provenance, apply the **saved** feature
metadata and saved training graph scaler, no new fitting in calibration.
Replay all 24 original validation score arrays and frozen decisions first.
A validation replay is a reproduction check, not calibration or new selection.

## Conformal methods

For failure probability p, binary label y, nonconformity is p for y=0
and 1-p for y=1. Reuse src/qcp.py's finite-sample quantile with
k=ceil((n+1)(1-alpha)), alpha=0.10; q=1 if k>n. Prediction set
includes class c exactly when its nonconformity <= q, including ties.
Report empty, singleton, and both-label sets without forcing them to
be single decisions. Classical and quantum methods use the same conformal
algorithm; "quantum-assisted" refers to the feature/model scores, not
a quantum quantile calculation. See Angelopoulos & Bates (2021),
https://arxiv.org/abs/2107.07511, for split conformal rank conventions.

- pooled_bus: n=2739, k=2466; conventional row-level reference,
  descriptive for correlated bus observations (not a formal
  independent-bus finite-sample coverage claim).
- storm_max: compute maximum true-class nonconformity over all bus-labels
  within each storm; n=14, k=14, q is largest of 14 maxima. If calibration
  and future storm scores are exchangeable conditional on the frozen
  model and noise protocol, the rank argument implies simultaneous
  coverage for all bus labels in that next storm with probability at
  least 14/15. This may be excessively conservative. Not conditional
  coverage for a particular storm, future climate, class, or intensity,
  and not evidence of achieved coverage on the independent test data.
  At a different sample size recompute k; never use interpolation.

Report in-sample calibration diagnostics and leave-one-calibration-storm-out
diagnostics separately; both are descriptive, not independent test coverage.
The latter fits each temporary diagnostic q on the remaining 13 storms
and never replaces the frozen final q. Include marginal and positive/
negative coverage, all-bus simultaneous storm coverage, mean set size,
singleton, both, empty and failure-only rates, singleton accuracy. Report
raw AP, F2, Brier and other point metrics on the calibration partition
with original validation-selected thresholds, not as final performance.

## Conditions and frozen evidence

All six classical controls have one ideal profile per seed, no quantum
noise imposed (18 score runs). Both quantum models use ideal exact,
moderate exact, and moderate 8192 shots with 3 independent replicate
streams (30 score runs). The same joint measurement feature draws are
shared by the two quantum variants within seed/condition. Feature seeds
are unchanged; random finite-shot stream is domain-separated by partition
(calibration=9001; future test=9002 and Danas=9003 reserved, not executed).
Each shot replicate has its own q, no averaging score tensors or q
thresholds. Total 48 score runs, 96 frozen calibrators; 192 diagnostic
rows and 1344 left-storm-out rows. Scenario-specific calibration is an
assumption of the protocol; no extrapolation from ideal calibration to
unseen noise regimes. Test-stage evaluation must use the corresponding
frozen q and frozen feature/scaler/model parameters, with independent
noise draws. No tuning to calibration labels.

## Workstation

```bash
conda activate barbeq_final
python -m pytest tests/test_phase9_conformal.py -v -rs
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase9 audit \
    --dataset artifacts/phase2/candidate-v3 \
    --phase8c artifacts/phase8c/summary-v1
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase9 calibrate \
    --dataset artifacts/phase2/candidate-v3 --phase8c artifacts/phase8c/summary-v1 \
    --phase5d artifacts/phase5d --device cuda --threads 2 \
    --output-dir artifacts/phase9/calibration-v1
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase9 verify \
    --dataset artifacts/phase2/candidate-v3 --phase8c artifacts/phase8c/summary-v1 \
    --run artifacts/phase9/calibration-v1
tar -czf artifacts/phase9/phase9-review-v1.tar.gz -C artifacts/phase9 calibration-v1
```

Audit has no model predictions. Calibration uses GPU frozen inference
and CPU exact/noisy simulation (no CUDA-Q noisy GPU claim). No new model
training, no calibrator selection based on test outcomes. Preserve the
full artifact including calibration-only score tensor for independent
quantile regeneration. Do not overwrite any runs; if a failed step
leaves an existing run, diagnose and use a new suffix. Gate 10 requires
explicit approval before any test or Danas inference.
