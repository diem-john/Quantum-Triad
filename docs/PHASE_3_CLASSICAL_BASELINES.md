# Phase 3 — Classical baseline development and validation

**Gate 3 approved on 2026-12-21.** The researcher explicitly authorized
Phase 3 after acceptance of the verified v3 candidate. The fixed dataset
identity is recorded in [approved_dataset.json](../configs/approved_dataset.json).
The original dataset files and manifest are not modified; approval is a
separate record. Candidate identity:
`16aafa918e8446cbf501dfddddf3b6942253a3982a6123de6e2b1d5bd40ac33f`.

Source timestamp and wind-unit conventions remain working assumptions;
the threshold 0.43 defines a synthetic future vulnerability proxy, not
measured utility failures. The six-hour forecast, 4 × 3-hour observations,
and normally closed radial graph are fixed.

## Experimental protocol

Train uses 82 storms / 665 snapshots / 21,945 bus labels (3,450 positive).
Validation uses 21 storms / 143 snapshots / 4,719 labels (673 positive).
The 14 calibration storms, 20 test storms, and separate Danas event
remain reserved. Dataset integrity verification checks the complete
candidate and hashes, but **only train and validation** arrays are passed
to any model. No model predictions, estimates or performance metrics are
computed for the reserved partitions. Scaling, class weights and fitting
are train-only. Validation controls epoch selection, model comparison
and operating threshold. The same fixed split is shared by every later
quantum experiment.

The primary validation model-comparison metric is average precision
(AP; the area under the precision-recall step curve), appropriate for
the positive-class imbalance. Also record accuracy, precision, recall,
F1, F2, specificity, balanced accuracy, AUROC, confusion counts and
Brier score for probability-valued outputs only. Report both the default
decision threshold (0.5 probability, 0 SVC margin, 0.43 persistence
risk score) and the threshold maximizing validation F2, breaking ties by
precision and then higher threshold. Optimized validation decision
metrics are in-sample selection diagnostics, not final generalization.
No labels are resampled. Within-storm bus/window observations are
correlated; per-storm validation support/metrics are stored, and seed
standard deviation is not a confidence interval across storms.

## Fixed initial reference models

| ID | Input | Method and purpose |
|---|---|---|
| majority | Train class prior | Nonlearned prevalence/negative-label reference |
| coastal_logistic | Exposure only | Diagnostic static-feature classifier |
| risk_persistence | Four observed physical features | Current modeled risk with observed-window fatigue only, no future data or synthetic target scores; fixed risk cutoff |
| logistic_raw | Full raw temporal window | StandardScaler + class-balanced logistic regression |
| random_forest_raw | Full raw temporal window | 200 trees, min leaf 5, balanced training bootstrap weights |
| hist_gb_raw | Full raw temporal window | Fixed 150-iteration histogram gradient boosting, balanced train weights; no internal row-level early stopping |
| rbf_svc_raw | Full raw temporal window | Train-standardized RBF-SVC, C=1, gamma=scale |
| rbf_svc_angle | Full angle temporal window | Same RBF-SVC on fixed physical-to-radian features; matched representation control |
| stgnn_raw | Raw graph tensor | Classical shared temporal-conv/GAT/BiLSTM/temporal-attention classifier |
| stgnn_angle | Angle graph tensor | Identical classical backbone on angle input, no quantum execution |

The tabular learned models use each bus's chronological 4 × 4 feature
window (16 values); IDs, future timestamps, risk scores, split and label
metadata are never included in model inputs. SVC uses decision margins,
not probabilities: avoid internal row-level probability fitting or fake
Brier scores. The persistence score is also not a probability. Class-weighted
classifier probabilities remain uncalibrated until the later calibration
phase.

The graph model is the same classical backbone that subsequently consumes
quantum features. It was moved into `src/stgnn.py` with backwards-compatible
imports in `src/qkn.py`. The independent per-snapshot/per-time GAT calls
are batched into disjoint graphs (offset edges): no cross-event/time edges.
Evaluation-mode equivalence and graph independence are regression-tested.
BiLSTM only processes the observed lookback, not future data. Both graph
controls use train-only channel standardization, same architecture/settings
and paired seeds; positive BCE weight = train negatives / train positives
(18,495/3,450 ≈ 5.36). Adam, max 50 epochs, batch size 32, early stopping
after 8 non-improving validation AP epochs, best validation AP checkpoint,
all specified in [phase3.baselines.json](../configs/phase3.baselines.json).
No quantum circuit or quantum noise is used here. GPU determinism
is best effort (deterministic-algorithm warnings enabled); hardware timing
is descriptive, not a speedup claim.

## Workstation instructions

Use the stable `barbeq_final` environment. Do not regenerate the labels
or reassign the dataset. The runner checks Gate 3, source/config identity,
frozen split/tensor checksums, clean Git state and declared seeds. Existing
run directories will never be overwritten.

### CPU baselines (3 independent seeds)

```bash
git pull --ff-only
conda activate barbeq_final

python -m pytest tests/test_phase3_classical.py tests/test_phase3_graph.py -v -rs

for seed in 42 43 44; do
  CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase3_classical \
    --dataset artifacts/phase2/candidate-v3 \
    --profile tabular --device cpu --threads 4 --seed "$seed" \
    --output-dir "artifacts/phase3/tabular-s${seed}" || break
done
```

Each run fits the eight fixed references; deterministic references repeat
only as consistency controls. Do not start a duplicate model/seed run
under the same aggregation root.

### GPU graph baselines

GPU 2 has been verified; physical GPUs 0 and 1 must be preflighted before
parallel use. Start with seed 42 on GPU 2; independent seeds can be run
concurrently after validation, not pooled GPU memory. CPU mode is available
for debugging (not GPU timing). If GPU 0/1 fail, run the other seeds
sequentially on GPU 2 or diagnose; no system driver modifications.

```bash
for gpu in 0 1 2; do
  CUDA_VISIBLE_DEVICES="$gpu" python -m scripts.preflight --profile reference --require-gpu || break
done

CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase3_classical \
  --dataset artifacts/phase2/candidate-v3 --profile graph --device cuda \
  --threads 2 --seed 42 --output-dir artifacts/phase3/graph-s42

# Only after successful reference GPU preflights and first graph run:
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_phase3_classical \
  --dataset artifacts/phase2/candidate-v3 --profile graph --device cuda \
  --threads 2 --seed 43 --output-dir artifacts/phase3/graph-s43

CUDA_VISIBLE_DEVICES=1 python -m scripts.run_phase3_classical \
  --dataset artifacts/phase2/candidate-v3 --profile graph --device cuda \
  --threads 2 --seed 44 --output-dir artifacts/phase3/graph-s44
```

Run the last two commands in separate terminals for concurrent seeds if
GPU memory/activity allows. Each process runs raw and angle controls
sequentially on one visible logical GPU. Interrupted seed runs can be
rerun from scratch; completed directories are immutable (no mid-epoch
resume in Phase 3). Retain all checkpoint artifacts locally for later
calibration and final evaluation; only load trusted checkpoints.

### Summarize all 30 model-seed combinations

```bash
python -m scripts.summarize_phase3 \
  --runs-root artifacts/phase3 \
  --output-dir artifacts/phase3/summary-v1 --require-complete
```

Summary verifies run/file hashes, exact approval/config identity, unique
model-seed coverage and validation-only scope. It reports mean/sample SD
of the 3 seeds, missing combinations and runtime provenance. Request
`summary.json`, `validation_summary.csv`, `per_seed_validation_metrics.csv`
plus the six `run_manifest.json` files. No model tensors/checkpoints need
to be uploaded now. Comparison of different hardware runtimes is descriptive.

## Validation and gate

Local dependency-light Phase 3 tests: 6/6 passed on synthetic fixture
data (all 8 CPU baselines, approval guard, split isolation, train-only
scaler, threshold metrics, immutable runs, checksummed aggregation/tamper).
The fixture model results are not real candidate metrics. The local
inspection environment lacks Torch/PyG; the full reference CI tests cover
graph batching/loop parity, independence, CPU fit/checkpoint round-trip,
and existing hybrid model tests. The CI Phase 2 job may run a seed-42
CPU reference integration only if its regenerated candidate exactly
matches the approved identity; otherwise it logs a warning and does
not train. The real GPU runs must occur on the workstation.

Phase 3 technical acceptance requires verified approved-dataset runs,
all 30 model-seed validation outputs, correct retained checkpoints,
all model metrics computed from actual validation predictions, and
explicit researcher approval before quantum-method development.
Do not evaluate held-out test/calibration/Danas or claim quantum
advantage in Phase 3. Phase 8 noise experiments remain future work.
