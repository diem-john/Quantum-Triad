# Phase 11B — Discriminative quantum kernel and nested development

Gate 11B was approved after Phase 11A review. This phase is exploratory
development, not a fresh held-out study. The original 0.43 synthetic risk
label threshold and dataset identity stay unchanged. No original validation,
calibration, test or Danas model predictions, model selection or calibration.
Do not delete the Phase 10 or 11A artifacts; do not reuse the exposed Phase 10
test or Danas as new independent evidence.

## Accepted Phase 11A evidence

The supplied archive passed five file inventories, seed/cache lineage,
48 checkpoints, 1,440 training epochs, raw OOF alignment and recomputation
of all five metric/summary tables with 2,000 paired whole-storm draws.
The accepted summary manifest SHA256 is pinned in approved_phase11b.json;
all four model families had 21,970 trainable parameters.

| Model | AP | AUROC | F2 |
|---|---:|---:|---:|
| Plain attention | .70962 | .92942 | .76571 |
| RBF | .70943 | .92940 | .76561 |
| Separable B | .70937 | .92938 | .76574 |
| Interacting B | .70951 | .92941 | .76558 |

The ideal quantum physical-edge kernel had mean .990813 and SD .013559,
correlation .993342 with its separable map; quantum/plain predictions
correlated .999998. The prior was nearly constant, leaving little influence
on attention. The small AP gain over separable B (+.000138) was accompanied
by a slight F2 loss; the quantum model did not outperform ordinary attention.
The moderate noise replay changed scores only slightly. This is not proof
of quantum advantage or meaningful noise robustness.

## Intervention

Maintain four original angles, physical graph with self loops, same
backbone family and same search/training budgets. Branch B is still an
explicit pure-state fidelity kernel. Each layer prepares four RY feature
rotations then four centered ring IsingZZ interactions as in Phase 11A.
Choose one or two repeated data-encoding layers, half or full angle
span, three deterministic channel-scale patterns, and ring coupling.
Feature scale multiplies RY angles, not centered ZZ angles. Phase 11A
is recovered at depth 1, half span, unit scales, coupling .25,
spatial strength 1 and temporal strength 0. Coupling zero gives
an exact separable product-state control, including repeated rotations.

Spatial prior: add lambda_S log(.001 + .999 K_Q(x_j,t,x_i,t))
to additive graph-attention logits for existing directed edges.
Temporal prior: add lambda_T log(.001 + .999 K_Q(x_i,t,x_i,T))
to learned temporal pooling logits (last OBSERVED history step T is
the query; not the forecast target). No new graph connections, cross-storm
edges, future observations, or landmark concatenation. Strength 0 disables
a temporal prior; values 1,5,20,50 allow increased contrast. This is the
log-affinity bandwidth; do not apply a second redundant exponent.

Four families: ordinary attention, RBF, separable B, interacting B.
Ordinary uses uniform priors; RBF uses exactly the fit-fold scaler and
fixed gamma 1/32 with strength search; separable uses the same span,
scale, depth and strength search as interacting B but coupling=0.
All use the same graph, temporal architecture and search space for hidden
width (32/64/128), dropout (.1-.4), lr (3e-4 to 3e-3), and class-weight
exponent (0,.5,1). Fit-fold imbalance ratio raised to selected exponent
is the positive BCE weight. All use 30 epochs, batch 32, Adam weight
decay 1e-4, conv 16, two attention heads, no early stopping on assessment
labels. Final parameter counts MAY differ between selected configurations,
so tuned-family comparison alone does not isolate interaction from capacity.
If a positive signal emerges, require same-configuration ablations before
an interaction-specific claim. Kernel strengths are not trainable parameters.

## Nested design

Four outer storm folds are the unchanged original training folds; inside
each outer fit set only, construct three stratified grouped inner folds.
Per family per outer fold: 12 TPE trials, trial zero is the historical
fixed config, startup trials 4, tuning seed 42, no pruning, select largest
mean of 3 inner-fold APs (earliest trial breaks ties). Freeze chosen
hyperparameters and one F2-maximizing probability threshold from its inner
OOF predictions (ties choose higher threshold). All final seeds 42/43/44
use that same selected config and inner-selected threshold. No outer
labels used for fitting, scaler, choice or threshold. Exact pointwise
kernel values may be calculated on the original training tensor, but only
inner-fit/assessment slices enter inner training and scoring. RBF scaler
is always fit-subset-only. Outer test predictions remain development OOF,
not independent confirmatory evidence. Report AP primary, F2 secondary,
default threshold .5 and inner-selected threshold as separate policies.
Paired 2,000 storm-bootstrap intervals for the default threshold only;
conditional exploratory uncertainty, not inference on newly collected data.

4 families x 4 outer folds x 12 trials x 3 inner folds = **576 tuning fits**.
4 families x 4 folds x 3 seeds = **48 refits**. 624 fits total. 96 outer
fold prediction runs, 24 pooled OOF runs. Fixed budget and all trials
reported, including unsuccessful performance; no target-chasing repeats.
Higher hidden width can increase runtime/memory substantially. Plan
roughly tens of minutes to hours depending on GPU/hardware and selected
configurations, not a promised finish time. One fold worker per GPU,
fourth fold on first successful available GPU.

## Noise replay (not noise-aware training)

On each selected interacting B outer checkpoint only, simulate moderate
logical gate noise (same one-/two-qubit depolarization, amplitude damping,
phase flip, readout channels as Phase 8B) for its selected circuit depth
and angles, exact density/effect contraction and three independent
8,192-shot replicates per seed/fold. Validate against explicit paired
full noisy circuit for chosen config. Evaluate self pairs too (unlike
11A, noisy diagonal survival is measured so that common attenuation
largely cancels in softmax, avoiding a spurious penalty for neighbors
at high strength). Noisy survival is directed and not necessarily PSD.
Report logical shot counts including measured self pairs, not QPU time.
No claims of hardware execution or computational speedup. Noise-aware
training would be a separate gate.

## Execute on Ubuntu workstation

Preserve the existing Phase 11A and Phase 10 directories unchanged.
If a prior local stash exists, leave it stashed. Use barbeq_final.

```bash
cd ~/projects/Quantum-Triad
git switch feature/barbeq-quantum-kernel-attention
git pull --ff-only origin feature/barbeq-quantum-kernel-attention
conda activate barbeq_final
git status --short
python -m pytest tests/test_phase11b.py -v -rs

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11b audit \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1

python -m scripts.launch_phase11b \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --gpus 0 1 2 --threads 2 \
  --output-root artifacts/phase11b/runs-v1
```

Monitor from another terminal:
```bash
tail -f artifacts/phase11b/runs-v1/logs/f0.log
nvidia-smi
```

Require all four fold workers exit 0. No overwrites. If a worker fails
inspect its log; completed folds are kept. Do not relaunch an existing
root. Retry a missing fold individually (assuming fold 3 was missing):
```bash
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase11b fold \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --fold 3 --device cuda --threads 2 \
  --output-dir artifacts/phase11b/runs-v1/fold3
```

After all folds complete:
```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11b summarize \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --runs-root artifacts/phase11b/runs-v1 \
  --output-dir artifacts/phase11b/summary-v1

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11b verify \
  --dataset artifacts/phase2/candidate-v3 \
  --phase10 artifacts/phase10/summary-v1 \
  --phase11a artifacts/phase11a/summary-v1 \
  --run artifacts/phase11b/summary-v1

tar -czf artifacts/phase11b/phase11b-review-v1.tar.gz \
  -C artifacts/phase11b summary-v1 runs-v1
```

Return the archive for review before any later gate. Keep all
selected configurations, trials, inner-fold evidence, checkpoints,
noisy affinities, scores and manifests. 90% is an aspiration, not a
selection criterion or guarantee. No new independent evaluation before
human approval and fresh storm-disjoint data.
