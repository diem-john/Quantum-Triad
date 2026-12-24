# RESQ — literature-based SOTA benchmark adaptations

Implementation branch: `feature/resq-sota-benchmarks`, based on
`feature/barbeq-final-development` at
`79fc2beb3db47055a39a54ef695b3d25775a7cb2` (approved Phase 10 implementation).
This is a new validation-only experiment, not a modification of accepted
Phase 5D/9/10 artifacts. The three models are the top three recommended
comparators in the literature shortlist.

## Bibliographic records and implementation scope

| ID | Source | Retained architecture | Dataset-specific differences |
|---|---|---|---|
| `zhang_gcn_cgan_gat` | L. Zhang et al., "Weather-Aware Feeder Fault Prediction Based on Graph Learning With Synthetic Rare Event Generation," IEEE Transactions on Smart Grid, 17(6), 6691–6705, 2026. DOI [10.1109/TSG.2026.3705483](https://doi.org/10.1109/TSG.2026.3705483) | GCN-conditioned GAN plus graph-attention classifier | Independent abstract-level adaptation; condition generator/discriminator on training bus-label maps and generate four observed feature channels. Real and generated train windows fit a two-layer dot-product GAT. Rare-event conditions are sampled from train windows containing positives. The original feeder dataset, detailed GAN architecture, and hyperparameters were not available for verification. |
| `hu_ep_chebnet_adapted` | Z. Hu et al., "Meteorological-Electrical Integrated Real-Time Resilience Assessment for Power Systems Based on Deep Learning Methods," IEEE Transactions on Smart Grid, 16(5), 3700–3713, 2025. DOI [10.1109/TSG.2025.3585277](https://doi.org/10.1109/TSG.2025.3585277) | Two Chebyshev spectral graph layers, edge-aware propagation | Original model is a resilience/AC-OPF surrogate with variable topology and power-balance, line-limit and generator-limit penalties. The approved data have no time-varying bus injections, voltage, AC-OPF labels, Monte Carlo contingency states or weather rasters. Use the fixed electrical graph with symmetric learned wind-conditioned weights, and a bus-probability head. **No original power-flow constraints, physical consistency guarantee, downscaling, or loss-of-load estimation are implemented.** |
| `xu_r2g_stgeonet_adapted` | R. Xu et al., "County-Level Hurricane Power Outage Risk Prediction Based on Spatial Support Transformation and a Dual-Relation Spatiotemporal Graph Network," ISPRS International Journal of Geo-Information, 15(11), 501, 2026. DOI [10.3390/ijgi15110501](https://doi.org/10.3390/ijgi15110501) | Dual geographic/electrical relation, exposure-biased spatial attention, temporal attention, binary prediction | Replace county adjacency by a symmetrized 3-nearest-bus geographic graph using existing synthetic coordinates; corridor relations become the fixed normally closed electrical graph. Endpoint wind averages and wind differences are proxies for corridor exposure, with explicit corridor mask. No SAR/GPM/land-cover rasters, outage-rate targets, or observed past outage states; no invented inputs or outage-rate regression head. |

Zhang's abstract is available through scholarly indexes; verify its full
paper prior to any claim of faithful reproduction. Hu's author-uploaded
accepted manuscript (DOI above; Section IV) confirms that its physics-informed
loss concerns electrical quantities unavailable here. Xu's open full text
(Sections 3.5–3.6) describes the relation and exposure biases, masked spatial
attention, positional temporal aggregation and binary/rate heads. We
implement only the components supported by the common inputs and target.

All three are **literature-inspired, dataset-adapted baselines**, not published
authors' code, exact reproductions, or claims of matching reported metrics.
The Hu model must not be called a complete physics-informed resilience model.

## Fixed comparison contract

- Approved Phase 2 candidate-v3 identity:
  `16aafa918e8446cbf501dfddddf3b6942253a3982a6123de6e2b1d5bd40ac33f`.
- 33 buses, 32 normally closed branches, four observations at three-hour intervals,
  six-hour prediction horizon, threshold 0.43 defining synthetic future
  vulnerability labels. The labels are **not** observed utility failures.
- Use identical raw inputs `X_raw[snapshot,bus,time,feature]`: local wind speed,
  wind change, eye distance, coastal exposure. No future observations, audit
  target scores, metadata, storm IDs, or labels as classifier inputs; no
  quantum encoding or noise. StandardScaler fits real training observations only.
- The Xu comparator uses existing static bus coordinates as graph structure,
  not additional forecast features. No normally-open ties become electrical edges.
- Reuse Phase 3 approved-dataset guard, training/validation split, per-storm
  metrics, uncalibrated probability semantics, validation AP checkpoint selection,
  default 0.5 and max-F2 validation-selected thresholds.
- Fixed seeds 42/43/44; Adam, batch size 32, max 50 classification epochs, patience 8,
  32 hidden channels, dropout 0.2; real train class weighting. These are
  initial adaptation settings, not claimed author hyperparameters or equal
  parameter counts. GAN trains for 40 epochs and augments 50% of real train
  snapshot count; GAN compute is included in fit time. No other model sees
  synthetic windows. Generated samples preserve static coastal exposure and
  training dynamic channel ranges, but are not guaranteed physically coherent.
  Synthetic labels are train-only conditioning maps, not newly observed events.
- All training and checkpoint selection remain confined to the train/validation
  partitions. No use of calibration, historical test, or Danas for model fitting,
  tuning or prediction. Do not compare the new validation metrics to frozen
  Phase 10 test metrics. The independent-test evaluation requires a separate
  documented gate after model/hyperparameter decisions are frozen; the prior
  Phase 10 evaluation is already known and is not a pristine new holdout.
- If tuning is approved, predeclare a comparable train-storm-fold budget to
  Phase 5D; do not report fixed-setting models as tuned. Preserve all seeds.
  Parameter counts, fit/inference time, GAN diagnostics, model checkpoint,
  training history, per-storm and aligned validation scores are archived.
  Checkpoints must only be loaded from trusted artifacts.

## Workstation execution (existing barbeq_final environment)

Use the clean dedicated branch; no dataset regeneration or existing artifact
overwrite. GPU numbers are physical indices from CUDA_VISIBLE_DEVICES.
Preflight GPU availability before starting separate seeds.

```bash
cd ~/projects/Quantum-Triad
git fetch origin feature/resq-sota-benchmarks
git switch --track origin/feature/resq-sota-benchmarks
conda activate barbeq_final

python -m unittest discover -s tests -p test_resq_sota.py -v
python -m scripts.preflight --profile reference --require-gpu

# Seed 42 first. Run each subsequent seed only after the smoke tests pass.
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_resq_sota \
  --dataset artifacts/phase2/candidate-v3 --seed 42 --threads 2 \
  --device cuda --output-dir artifacts/resq-sota/runs/s42

# After preflight for GPUs 0 and 1, use separate terminals if appropriate:
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_resq_sota \
  --dataset artifacts/phase2/candidate-v3 --seed 43 --threads 2 \
  --device cuda --output-dir artifacts/resq-sota/runs/s43

CUDA_VISIBLE_DEVICES=1 python -m scripts.run_resq_sota \
  --dataset artifacts/phase2/candidate-v3 --seed 44 --threads 2 \
  --device cuda --output-dir artifacts/resq-sota/runs/s44

python -m scripts.summarize_resq_sota \
  --runs-root artifacts/resq-sota/runs \
  --output-dir artifacts/resq-sota/summary-v1
```

For an existing local branch, use `git switch feature/resq-sota-benchmarks`
and `git pull --ff-only`. A CPU run can use `--device cpu` for diagnostic
purposes; `--models` accepts one or more exact model IDs for a selective
run. Use separate immutable output folders for partial model/seed runs.
The summarizer rejects duplicate or missing combinations by default and
checks every file's checksum, protocol, dataset approval, config and commit.
The optional `--allow-incomplete` is for diagnostics only.

## Acceptance criteria and next phase

1. All synthetic Torch smoke tests pass (forward/backprop, graph/snapshot
   isolation, train-only scaler and GAN, checkpoint replay, leakage rejection).
2. All nine validation-only model/seed combinations complete on the exact
   approved dataset. Compare AP first, then AUROC, F1/F2, balanced accuracy,
   specificity, Brier and per-storm outcomes with equivalent validation runs.
3. Review generative diagnostics and architectural limitations, confirm
   the full Zhang paper and obtain explicit approval for any revisions/tuning.
4. Freeze the selected comparison protocol, run calibration/test inference
   under a newly reviewed gate, and assess the same storm-level paired
   statistical comparisons as RESQ. No performance or quantum-advantage claim
   is justified by this implementation alone.
