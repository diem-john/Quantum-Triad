# Phase 5C — Fixed graph augmentation benchmark

[Gate 5C is approved](../configs/approved_phase5c.json) on 2026-12-21,
following the [accepted Phase 5B workstation report](PHASE_5B_CIRCUIT_SCREEN.md).
This stage measures the incremental predictive contribution of ideal
quantum features under controlled graph comparisons. It does not imply
quantum predictive, hardware or speed advantage. The already-used validation
partition is model-selection evidence, not an independent held-out test.
The 0.43 synthetic vulnerability labels are not observed utility outages.
No new circuit search, CGWO, BO, noise or calibration/test/Danas predictions.

## Fixed representations and architecture

The four original angle features are retained as the first channels of
each augmented model, with no learned weighted A/B bottleneck. The
entangling A candidate is the screened half-span RX with two seeded
Rot/CNOT layers and data reuploading; control A is the screened
half-span sine. B is the screened four-qubit half-span RY with centered
ring ZZ coupling 0.25. For each angle row, B returns 32 pure-state fidelities
to actual training landmarks. The zero-interaction reference has coupling
0 and is computed with the exact classical separable product formula.
The RBF references use the same training-only standardized angle
coordinates and gamma=1/32. The 16-landmark reference uses the first
16 columns of RBF32, not an independently selected bank.

A single deterministic coverage bank over **all approved training rows**
(in chronological tensor flatten order: snapshot, bus, time) is created
before feature extraction. Its row indices, actual angles, snapshot/bus/time
IDs, scaler mean/scale and content hashes are saved. The bank is shared
across models and seeds; B, product and RBF maps are seed-independent.
A alone has distinct fixed circuit weights per seed.
Both train and validation receive those same frozen maps. No validation
rows enter the bank or the RBF scaler. The graph channel scaler is fit
on training only by the existing Phase 3 training routine.

| Model ID | Input channels |
|---|---:|
| stgnn_angle | 4 |
| qstgnn_b32 | 32 |
| stgnn_rbf32 | 32 |
| stgnn_product32 | 32 |
| stgnn_rbf16 | 16 |
| qstgnn_angle_b32 | 36 |
| stgnn_angle_rbf32 | 36 |
| stgnn_angle_product32 | 36 |
| stgnn_angle_rbf16 | 20 |
| qstgnn_angle_a | 8 |
| stgnn_angle_sine | 8 |
| qstgnn_angle_ab32 | 40 |
| stgnn_angle_sine_rbf32 | 40 |

All 13 conditions use the unmodified Phase 3 temporal convolution,
graph attention, BiLSTM and temporal attention backbone. The same
class-weighted BCE, optimizer, batch size, 50 maximum epochs,
validation AP early stopping (patience 8), default 0.5 probability
threshold and validation maximum-F2 threshold policy are used.
Same input widths imply identical trainable parameter counts; report
unequal-width comparisons separately. No Phase 4 result is discarded.
Compare paired seeds 42/43/44, AP primary; AUROC, F1, F2, recall, specificity,
balanced accuracy, Brier, per-storm metrics and model runtime are retained.
Three seeds measure optimizer variability, not independent storm uncertainty.
The model with best validation AP is not yet the final selected model.

## Feature cache and parity

The full cache is generated efficiently by the **independent exact NumPy
four-qubit simulator** validated in 5B, not by CUDA-Q full-batch execution.
Before GPU graph training, rerun independent PennyLane and CUDA-Q NVIDIA
parity on the new full-training bank: three A checks (12 training rows
per seed) and B/zero-interaction checks (all 32 training landmarks
plus up to 12 sampled training rows). B only needs one check because
its circuit and bank are seed-independent. Tolerance 1e-5. Then reconstruct
every cached array against the frozen source, including snapshot order,
weights and bank coordinates, and reject numerical disagreement above 1e-6.
Every training worker checks the cache manifest, complete file SHA-256
inventory, approval lineage and full reconstruction before fitting.
This is sampled independent numerical circuit agreement plus full
same-engine reconstruction, not full independent CUDA-Q cache parity.
Shared CPU feature timing, parity time, reconstruction time, graph fit
and graph inference are separated. These are simulator timings, not
QPU speedup evidence. CI uses PennyLane CPU parity and does not fit the
actual graph benchmark on the approved validation partition.

## Ubuntu workstation execution

Keep previous artifacts. No dependency upgrades are needed. Use
`barbeq_cudaq` for final-bank parity (GPU 2), then `barbeq_final` for
graph training (three RTX 2080 Ti GPUs). These commands assume the
existing feature/barbeq-final-development checkout and candidate-v3.

### 1. Sync and CPU tests

```bash
cd ~/projects/Quantum-Triad
git switch feature/barbeq-final-development
git pull --ff-only
git status --short
conda activate barbeq_final
python -m scripts.prepare_phase2 --verify artifacts/phase2/candidate-v3
python -m pytest tests/test_phase5c_graph.py -v -rs
```

Require a clean tracked worktree and successful tests. Test-only fixtures
are synthetic and do not create new actual held-out predictions.

### 2. Prepare immutable cache and check CUDA-Q parity

```bash
conda activate barbeq_cudaq
CUDA_VISIBLE_DEVICES=2 python -m scripts.preflight --profile cudaq --require-gpu
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase5c_graph prepare \
    --backend cudaq --target nvidia --threads 4 \
    --dataset artifacts/phase2/candidate-v3 \
    --output-dir artifacts/phase5c/cache-v1
```

Expect 32 landmarks, 5/5 parity checks, full cache checked. The actual
feature tensors and checkpoint files stay local. Do not start fitting
unless this command succeeds.

### 3. Run the three independent seeds (parallel)

```bash
conda activate barbeq_final
for gpu in 0 1 2; do
    CUDA_VISIBLE_DEVICES="$gpu" python -m scripts.preflight \
        --profile reference --require-gpu || break
done
```

Proceed only if all three report PASS. In one Bash shell:

```bash
mkdir -p artifacts/phase5c/logs
pids=()
for gpu in 0 1 2; do
    seed=$((42 + gpu))
    CUDA_VISIBLE_DEVICES="$gpu" python -m scripts.run_phase5c_graph train \
        --dataset artifacts/phase2/candidate-v3 \
        --cache artifacts/phase5c/cache-v1 \
        --device cuda --threads 2 --seed "$seed" \
        --output-dir "artifacts/phase5c/runs/s$seed" \
        > "artifacts/phase5c/logs/s$seed.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
echo "Worker failure flag: $failed (0 = all succeeded)"
```

In another terminal, follow any log with
`tail -f artifacts/phase5c/logs/s42.log` or monitor `nvidia-smi`.
CUDA processes see logical GPU 0; the physical GPU assignment is
recorded with CUDA_VISIBLE_DEVICES. Ensure all three workers return
success and show 13/13 fits. If a worker records failures, preserve
its ledger. Do not silently overwrite or discard a run. Request
review before rerunning with a new output path.

### 4. Aggregate only after all workers finish

```bash
python -m scripts.summarize_phase5c \
    --dataset artifacts/phase2/candidate-v3 \
    --cache artifacts/phase5c/cache-v1 \
    --runs-root artifacts/phase5c/runs \
    --require-complete \
    --output-dir artifacts/phase5c/summary-v1
```

The summary verifies all run files and re-evaluates validation predictions
against original aligned storm/snapshot/bus labels, reports mean and sample
SD and paired deltas including parameter-count differences, and requires
39 unique successful model/seed fits. Inspect the validation summary and
paired summary CSVs. To share compact evidence (do not upload the feature
NPZ or checkpoints):

```bash
tar -czf artifacts/phase5c/graph-results-v1.tar.gz \
    -C artifacts/phase5c summary-v1 \
    cache-v1/cache_manifest.json cache-v1/landmarks.csv cache-v1/parity.json \
    runs/s42/run_manifest.json runs/s43/run_manifest.json runs/s44/run_manifest.json \
    logs/s42.log logs/s43.log logs/s44.log
```

Submit this archive and stop for review. Next decisions about circuit
selection, CGWO/BO, noise including finite shots, conformal calibration
and CTQW remain separately gated.

## Workstation acceptance — 2026-12-21

The researcher submitted `graph-results-v1.tar.gz` (SHA-256
`7e963195c4e92684571b60b5246a59768252b55afdd3882f15511e2b1b9066dc`).
All 14 source report files are preserved unchanged in
[workstation-graph-results-v1](validation/phase5c/workstation-graph-results-v1/summary-v1/summary.json).
The original code commit is `4041128784a6e10e391ce9a733eaa776a364227b`
with clean tracked state. The dataset ID is
`16aafa918e8446cbf501dfddddf3b6942253a3982a6123de6e2b1d5bd40ac33f`.
Cache manifest sha256:
`56c34597fa6b4d23bbb51665c5fbe1d0ae426720ac5a7f6e07985ef5bc3f0aa5`.
All seven summary inventory hashes, both included cache payload hashes,
and all three linked run-manifest hashes match. The archive does not
contain the binary feature cache, checkpoints or individual predictions;
those were verified by the workstation summarizer and remain local.
The summaries were independently reconciled against 39 successful model
records (78 decision-policy rows), all 26 aggregate rows, 72 paired
per-seed policy comparisons and 819 distinct model/seed/storm rows,
including exact confusion-matrix totals and label support. No held-out
predictions, noise, label changes, CGWO or BO. Seeds 42/43/44 ran on
physical GPUs 0/1/2, respectively, with PyTorch 2.6.0+cu124 and RTX 2080 Ti.
Maximum cache reconstruction error was zero; CUDA-Q 0.16.0 NVIDIA parity
passed 5/5, worst backend/analytic absolute error 2.7523e-7. The full bank
indices and RBF scaling exactly match the independent CI feature integration.

[CI workflow 50820685283](https://github.com/diem-john/Quantum-Triad/actions/runs/50820685283)
passed core (40 passed, 5 expected skips), reference (90 passed), and
approved-data build/parity (5/5 checks, zero reconstruction error).
The [CI compact artifact](validation/phase5c/ci-cache-audit/cache_manifest.json)
is archived unchanged (ID 17446346641; ZIP SHA-256
`22aa8837a05c5a5d70cd13ed158952f7eee6c05b37a3fb84ced82745c3d9f9b3`).
All three included cache payload hashes match. This did not execute actual
graph fits; the graph regression tests trained small synthetic fixtures.
Original workstation terminal logs were overwritten by an accidental
repeat invocation; the existing immutable run outputs were protected,
so no rerun was necessary.

### Validation results and scientific decision

Mean AP over three seeds, with sample SD; AUROC and F1/F2 with the original
validation-selected decision policy (AP/AUROC do not depend on threshold).

| Model | AP | AP SD | AUROC | F1 | F2 |
|---|---:|---:|---:|---:|---:|
| qstgnn_angle_a | 0.765496 | 0.004119 | 0.935494 | 0.649751 | 0.767368 |
| stgnn_rbf32 | 0.75775 | 0.00615 | 0.93248 | 0.63645 | 0.75591 |
| stgnn_angle | 0.75755 | 0.01350 | 0.93433 | 0.64094 | 0.76725 |
| stgnn_angle_rbf32 | 0.75676 | 0.00552 | 0.93350 | 0.64061 | 0.75173 |
| stgnn_angle_sine | 0.75602 | 0.00672 | 0.93258 | 0.63449 | 0.76582 |
| stgnn_angle_rbf16 | 0.75126 | 0.00453 | 0.93209 | 0.63919 | 0.75760 |
| stgnn_angle_sine_rbf32 | 0.75082 | 0.00781 | 0.93166 | 0.63074 | 0.75322 |
| qstgnn_angle_b32 | 0.75027 | 0.01129 | 0.93089 | 0.61911 | 0.75196 |
| qstgnn_angle_ab32 | 0.74984 | 0.00702 | 0.93268 | 0.62928 | 0.76258 |
| stgnn_angle_product32 | 0.74935 | 0.01318 | 0.93130 | 0.63477 | 0.75710 |
| qstgnn_b32 | 0.74735 | 0.01653 | 0.93343 | 0.63334 | 0.75956 |
| stgnn_rbf16 | 0.74397 | 0.00547 | 0.93165 | 0.64202 | 0.75983 |
| stgnn_product32 | 0.74366 | 0.01414 | 0.93240 | 0.63026 | 0.75716 |

The angle+A model leads the 13 graph configurations by mean validation AP,
and improves on the matched angle+sine control by +0.009478 AP
(seed SD about 0.00336), with a positive delta on all three seeds:
+0.012857/+0.009434/+0.006143. Both have 8 input channels and 22,162
trainable parameters. Versus angle-only (+192 parameters), delta AP is
+0.00794 on average but is slightly negative for seed 44. Compared with
the best matched-width RBF32, the B-only AP is -0.01040; the B-only
zero-interaction product-kernel ablation has +0.00369 mean AP delta
in favor of coupling (all three seeds positive). Angle+B32 trails
angle+RBF32 by 0.00650 AP; AB32 trails its matched classical 40-channel hybrid
by 0.00099 AP but leads by 0.00936 F2 and 0.02229 recall after threshold
selection. B-only has highest default F1 (0.55669) and F2 (0.73154).
Keep all controls and negative results. This is modest validation evidence,
not proof of generalization, causal entanglement advantage, efficiency,
or quantum computational advantage. The A-only augmented model is the
leading quantum candidate, not a frozen final model; B and AB remain
secondary ablations for later noise analysis. Cache build 1.286 s (CPU
exact NumPy); parity 2.289 s; concurrent per-seed elapsed 74.56/79.07/80.14 s.
No QPU timing claim. No new performance estimates on calibration/test/Danas.

**Decision: Phase 5C technical evidence accepted. Phase 5D awaits approval.**

## Proposed Gate 5D — controlled CGWO and Bayesian optimization

The four input variables permit exactly 11 subsets with at least two
features. Retain the existing chaotic binary Grey Wolf strategy but compare
it with exhaustive enumeration under a common training-fold objective
(AP-primary, balanced accuracy secondary; no outer validation or hidden
data for mask selection). Use the fixed original four storm-grouped training
folds and a class-balanced proxy, record the full mask and optimizer ledger,
objective evaluations, wall time and gap to the exact best mask. Select a
common mask by the predeclared exact-scored rule, not by choosing whichever
variant improves the quantum candidate. Retain the all-feature baseline;
if the full mask wins, do not claim feature reduction or CGWO advantage.
For a reduced mask, impute excluded angle channels with their fit-fold
training means before encoding and control construction, preserving the
four-wire contract; never recompute the data labels or threshold.

Advance four graph architectures with equal Bayesian search budgets:
angle+A, matched angle+sine, angle-only and the strongest Phase 5C RBF32
reference. Refit all fold-specific channel scalers and, for RBF, coverage
landmarks/scalers on fit storms alone. Same four training-fold assessments,
fixed tuning seed, fixed circuit A, fixed 12 Optuna TPE trials per
architecture per distinct mask regime (all features plus selected subset
if different; includes untuned settings as the first trial).
Up to 4 architectures x 2 regimes x 12 trials x 4 folds = 384 inner fits.
Use identical graph hyperparameter search spaces, AP objective, stopping
and trial-budget rules; compare unoptimized, mask-only, BO-only and
mask+BO variants with 3 paired seeds on the existing validation partition.
At most 48 final validation fits (12 all-feature fixed results already
available in Phase 5C can serve as a baseline if exactly comparable).
Report all trial failures and results, no selective optimization for the
quantum variant. Do not change label threshold, reserve calibration/test
and Danas, and stop for approval before simulated quantum noise (including
depolarization, relaxation, dephasing, readout and finite shots), conformal
calibration, and CTQW. The repeated validation partition remains
model-selection evidence, not an independent test. Exact noise parameter
grid and readout protocol remain a later preregistered gate.

### Gate 5D authorization recorded

The researcher approved Phase 5D on 2026-12-22. See the [fixed gate](../configs/approved_phase5d.json) and [development protocol](PHASE_5D_CONTROLLED_OPTIMIZATION.md). This approval does not unlock held-out partitions or the noise stage.
