# Phase 11C — Frozen dual-anchor, capacity-matched quantum ablation

Researcher approved Phase 11C following the archived Phase 11B review.
This is an exploratory attribution study, not another hyperparameter
optimization or confirmatory evaluation. Retain prior artifacts, dataset
identity, synthetic risk-label cutoff .43, the original 82 training
storms, 665 snapshots, 33 buses, outer folds and Phase 11B archived inner
folds. No model inference on original validation, calibration, test or
Danas. The Phase 11B summary manifest checksum pins the accepted result;
all four Phase 11B worker manifests, selected configs, inner OOF
thresholds and archived membership are independently verified.

## Design

Each outer fold has two anchors, frozen from the accepted inner-selected
Phase 11B configurations. The quantum-selected anchor uses the exact
interacting B selected graph width, dropout, learning rate, class weight
power, encoding span/scale, depth, coupling and spatial/temporal kernel
strengths. The separable-selected anchor uses the exact zero-coupling
B selected graph and encoding settings. Its interacting counterpart
uses the coupling from that fold's quantum-selected config (only the
interaction parameter changes). The second anchor mitigates, but cannot
eliminate, conditional selection bias. No new optimization; all variants
share architecture, optimizer, data, epoch budget, seed and initial
parameter SHA256 within each anchor and corresponding fit group.

| Condition | Anchor | Spatial affinity | Temporal affinity |
|---|---|---|---|
| q_anchor_q_full | Quantum | Interacting fidelity | Interacting fidelity |
| q_anchor_sep_full | Quantum | Zero-ZZ fidelity | Zero-ZZ fidelity |
| q_anchor_rbf_full | Quantum | Fit-only RBF | Fit-only RBF |
| q_anchor_plain | Quantum | Disabled | Disabled |
| q_anchor_q_spatial | Quantum | Interacting fidelity | Disabled |
| q_anchor_q_temporal | Quantum | Disabled | Interacting fidelity |
| s_anchor_sep_full | Separable | Zero-ZZ fidelity | Zero-ZZ fidelity |
| s_anchor_q_full | Separable | Interacting fidelity | Interacting fidelity |

All graph connections, data and operator definitions are unchanged.
Disabled prior means strength zero, not deletion of learned attention.
RBF gamma fixed 1/32 and scaler fit on the relevant inner/outer fit
subset. Same graph dimensions within each anchor; different anchor
widths are expected and no results across anchor are attributed to
quantum interaction alone. The paired interacting-vs-separable
comparison at each anchor changes only coupling (both depth and angle
map fixed). The RBF comparator uses the same spatial/temporal strengths
but does not separately optimize its bandwidth in this conditional
ablation; it complements rather than replaces 11B's equal-budget tuned
RBF baseline.

For each condition and outer fold train 3 inner-fold models at seed 42
(30 epochs each), extract inner OOF scores, select maximum F2 decision
threshold with highest-threshold tie break. Freeze all thresholds before
outer prediction. Then refit the fixed config at seeds 42,43,44 on the
full outer fit storms; score the outer assessment storms only.
Report both default .5 and inner-OOF F2 thresholds separately.
The .43 target definition is not a prediction decision threshold.

Total: 8 conditions x 4 folds x 3 inner fits = 96 threshold fits.
8 x 4 x 3 seed refits = 96 refits, **192 fits / 5,760 epochs**.
Within each fold: 48 fits, 1,440 epochs. No trainable quantum parameters.

## Statistical and noise evaluation

Primary outcome equal-outer-fold AP (avoids confounding fold probabilities
with fold-specific calibration); pooled AP is secondary. F2 at .5 and
inner-selected thresholds, AUROC, precision, recall, accuracy, F1,
balanced accuracy, specificity and Brier are included. Report per-fold
deltas, three-seed means/SD. Use 2,000 paired whole-storm bootstrap draws
stratified by original outer fold (same storm count drawn per fold,
same draws across models/seeds), including pooled and equal-fold metrics.
Intervals are exploratory and conditional on archived configurations and
fits; not multiple-comparison-adjusted or independent test evidence.
Two primary interaction contrasts (matched interacting vs separable at
both anchors) and additional plain/RBF/spatial/temporal comparisons are
predeclared. A difference compatible with zero or contradictory across
anchors is not evidence of quantum advantage. No target-based retries.
Prior identical q_anchor_q_full and s_anchor_sep_full ideal scores are
compared with Phase 11B scores (replay differences transparently reported;
GPU determinism warn-only as before). No old scores enter training.

Moderate simulated noise is replayed only on the full interacting model
at each anchor: selected circuit, exact density/effect survival, plus
three independent 8192-shot replicates, measured diagonal survival.
Separate shot seed domains across anchors, folds, seeds, replicates and
spatial/temporal maps. Full-circuit numerical parity for each selected
map before replay. No noisy refit, no noise-aware training, no actual
hardware QPU. The ablation variants receive ideal evaluation only.
16 conditions per seed including both anchors' noise replay: 48 pooled OOF
arrays, 192 outer-fold prediction runs. Noise logical pair counts and
8192-shot budgets recorded; not GPU/QPU wall-time estimates.

## Workstation commands

Existing artifacts required: phase2/candidate-v3, phase10/summary-v1,
phase11a/summary-v1, phase11b/summary-v1 and phase11b/runs-v1.
Do not restore old stash or delete prior output. No separate new cache
stage; all needed affinities are calculated within fold workers.

```bash
cd ~/projects/Quantum-Triad
git switch feature/barbeq-quantum-kernel-attention
git pull --ff-only origin feature/barbeq-quantum-kernel-attention
conda activate barbeq_final
git status --short
python -c "import tqdm; print(tqdm.__version__)"
python -m pytest tests/test_phase11c.py tests/test_progress.py -v -rs

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11c audit \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --phase11b artifacts/phase11b

python -m scripts.launch_phase11c \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --phase11b artifacts/phase11b \
  --gpus 0 1 2 --threads 2 --output-root artifacts/phase11c/runs-v1
```

Install `tqdm==4.67.1` if missing. By default the launcher shows one
overall bar (5,760 epoch completions), and four separate fold bars
(1,440 epochs each) with per-fold current model, stage and approximate
ETA/rate; queued folds initially have no ETA. Noise parity, cache
creation, chunk progress and saving are labelled stages, not fake
training epochs. Epoch timings include negligible progress-write
overhead. The 100% epoch bar does not guarantee the final artifact
is written: require all worker exit codes zero. Launcher assigns fold 3
to the first successful GPU; all logs and atomic progress states retained.
Use `--no-progress` to disable display only. Optional separate terminal
monitor (does not disturb the launcher):
```bash
python -m scripts.monitor_progress \
    --state-dir artifacts/phase11c/runs-v1/progress \
    --workers f0:1440 f1:1440 f2:1440 f3:1440 --unit epoch
```

No overwrite. If a fold failed, inspect logs and retry ONLY a missing
fold using a fresh progress-file path (example fold 3; existing completed
fold output must not be removed). Save the original failed log/progress.
The progress snapshot below uses a new path to avoid overwriting history.

```bash
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase11c fold \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --phase11b artifacts/phase11b \
  --fold 3 --device cuda --threads 2 \
  --progress-file artifacts/phase11c/runs-v1/progress/f3-retry.json \
  --output-dir artifacts/phase11c/runs-v1/fold3
```

After all worker outputs complete, consolidate and verify.
Both summary commands display paired-bootstrap progress by actual
score-set computation (48 total). Do not rerun the training for summary.

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11c summarize \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --phase11b artifacts/phase11b \
  --runs-root artifacts/phase11c/runs-v1 \
  --output-dir artifacts/phase11c/summary-v1

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11c verify \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --phase11b artifacts/phase11b \
  --run artifacts/phase11c/summary-v1

tar -czf artifacts/phase11c/phase11c-review-v1.tar.gz \
  -C artifacts/phase11c summary-v1 runs-v1
```

Upload the archive for review. The approved gate is limited to these
development ablations; no new independent test or noise-aware training
until human review.
