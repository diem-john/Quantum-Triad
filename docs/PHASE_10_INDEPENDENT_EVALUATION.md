# Gate 10 — Independent historical evaluation and Typhoon Danas

Approved after independent regeneration of all 96 Phase 9 calibration quantiles
from the exported 48 score tensors. Gate 10 pins the exact accepted Phase 9
manifest SHA-256 and Phase 9 commit; the full export remains on the workstation.
No changes to the original Phase 2 risk threshold (0.43), split, Phase 5D
checkpoints, architecture, features, graph training scaler, point thresholds,
noise rates, shot counts or conformal quantiles. All eight candidates are
retained; no recalibration, retraining or post-test model selection. The
historical risk labels are synthetic vulnerability proxies, not observed outages.

## Protocol

| Partition | Storms | Snapshots | Bus labels | Positives |
|---|---:|---:|---:|---:|
| Historical test | 20 | 156 | 5148 | 732 |
| Danas case study | 1 | 11 | 363 | 144 |

The original 24 Phase 5D validation replays must pass the established numerical
parity bounds (eight per seed) before the corresponding frozen models score
held-out inputs. Original checkpoint hashes and full run inventories must
match Phase 8C. Training/validation metadata provide provenance only.
Phase 9 verification regenerates q on calibration **only**; actual held-out
inference applies that exact stored q. Each model/seed/condition uses its own
unchanged q, including each finite-shot replicate. Test sampling uses domain
9002 and Danas 9003, separated from calibration 9001. The original circuit
weights remain tied to seeds 42, 43, 44; joint measurement streams are shared
between fixed/BO variants for matched comparisons, independent by partition
and shot replicate. All six classical controls run without imposed quantum
noise. There are 16 score runs per partition per seed, 48 in total, plus 96
conformal evaluations (both methods). Both original decision policies (default
0.5 and validation-selected) are reported. Primary comparisons use the
validation-selected threshold. The model never receives held-out labels or
audit risk scores as inputs.

No GPU quantum-noise simulation speedup is assumed: exact/noisy Branch A
joint probabilities and finite-shot sampling use the validated CPU NumPy
simulation; frozen graph inference uses the requested GPU. Report actual
shared probability computation, feature construction, graph inference,
reuse, and logical shot budgets separately; no double counting or simulator
timing extrapolation to physical QPU wall time. Logical shots are per model
evaluation, not additional independently executed shots if cached/shared.

## Analysis

- Raw aligned scores, labels, bus/storm/snapshot IDs and origin UTC times
  for both partitions, complete run/roster hashes, original validation replay.
- Point scores, pooled and per-storm metrics AP, AUROC, F1/F2, specificity,
  Brier, etc.; undefined ranking metrics for one-class storms are missing,
  not silently zero. Default and frozen validation-selected thresholds.
- Per-condition frozen conformal marginal and class coverage, simultaneous
  whole-storm coverage, singleton rate, mean size, both/empty rates,
  singleton accuracy and failure-only rate; report both methods separately.
- Group averages are computed over metric values per shot replicate within
  seed and then over the three seeds (sample SD across seed averages).
  No averaging of q or score tensors to manufacture a new prediction set.
- Historical paired bootstrap: 2,000 whole-storm cluster draws, seed 10003,
  same 20-storm multiplicities across all models/seeds/replicates. Both
  quantum variants vs all six classical controls, three quantum conditions
  vs unchanged ideal controls, AP/F2 and the two methods' coverage,
  positive coverage, simultaneous coverage, mean size, singleton rate.
  432 descriptive contrasts. Report point quantum-minus-classical delta,
  percentile 95% interval and number of defined draws. Intervals are
  conditional on fixed seeds and calibration, unadjusted for multiplicity;
  no cherry-picking or blanket quantum-advantage claims. Negative set-size
  delta favors the quantum model only at comparable coverage.
- Danas is one descriptive independent case, not multi-storm inference or
  a bootstrap confidence interval. Export complete per-bus score/set CSV;
  set code 0=empty, 1={0}, 2={1}, 3={0,1}. Figures predeclare seed 42,
  each ideal/moderate exact and first 8192-shot replicate of quantum models
  and ideal controls, all snapshots in heatmaps and chronological middle
  snapshot in synthetic IEEE 33-bus topology maps. No best-seed selection.
- Storm-max coverage requires exchangeable storms conditional on the model
  and noise regime. Pooled bus coverage is descriptive under within-storm
  dependence; Danas can exhibit domain shift. No guarantee of realized
  test coverage, measured outage prediction, or physical quantum advantage.

## Workstation commands

From the clean `feature/barbeq-final-development` branch, use the environment
that produced Phase 9. Leave all existing artifacts untouched.

```bash
cd ~/projects/Quantum-Triad
git pull --ff-only origin feature/barbeq-final-development
conda activate barbeq_final
python -m pytest tests/test_phase9_conformal.py tests/test_phase10_evaluation.py -v -rs

# Parallel execution includes full audit of the 24 checkpoints and Phase 9.
python -m scripts.launch_phase10 \
    --dataset artifacts/phase2/candidate-v3 \
    --phase8c artifacts/phase8c/summary-v1 \
    --phase9 artifacts/phase9/calibration-v1 \
    --phase5d artifacts/phase5d \
    --gpus 0 1 2 --threads 2 \
    --output-root artifacts/phase10/runs-v1
```

Wait for `Workers: {42: 0, 43: 0, 44: 0}` before continuing. For a failure,
inspect `artifacts/phase10/runs-v1/logs/s42.log` (and 43, 44).
Do not reuse an existing output directory. Preserve successful/failed
artifacts and diagnose before attempting any retry. The individual
`run_phase10 infer --seed ...` command uses the same scope and can recover
a missing seed only if its target directory does not exist.

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase10 summarize \
    --dataset artifacts/phase2/candidate-v3 \
    --phase8c artifacts/phase8c/summary-v1 \
    --phase9 artifacts/phase9/calibration-v1 \
    --runs-root artifacts/phase10/runs-v1 \
    --output-dir artifacts/phase10/summary-v1

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase10 verify \
    --dataset artifacts/phase2/candidate-v3 \
    --phase8c artifacts/phase8c/summary-v1 \
    --phase9 artifacts/phase9/calibration-v1 \
    --run artifacts/phase10/summary-v1

tar -czf artifacts/phase10/phase10-review-v1.tar.gz \
    -C artifacts/phase10 summary-v1 runs-v1
```

Verification reconstructs the point and conformal metrics, whole-storm
bootstrap and aggregates from the raw score arrays; it is not an independent
rerun of graph inference. A verification report does not establish
scientific superiority. Review the complete artifact before deciding the
paper's final claims.
