# Gate 8C — consolidated validation and statistical review

Approved after the Phase 8B review. Preserve all accepted Phase 8A (312)
and Phase 8B (153) evaluations. No refit, feature/landmark selection, noise
rerun, threshold tuning, conformal fitting, calibration/test/Danas inference,
or claim of quantum computational advantage.

Use the original 5C, 5D, 8A and 8B source runs and full summaries. The
compact Phase 8B archive includes the original manifests, pilot, logs and
key tables; the original full archive hash is recorded. Large storm and
paired tables and raw score tensors are retained on the workstation.
Original SHA-256 manifests are required; no rerunning older workflows
with a new source commit. Check all raw score and checkpoint inventories,
including aligned validation snapshot/storm/bus/label IDs. Recompute
the metrics for every bootstrap score column. Use original thresholds.

## Distinct endpoints

* Pooled AP ranks all 4,719 bus-snapshot labels across the 21 validation
  storms, and pooled F2 uses the original selected threshold. Pooled AP
  gives larger storms more observations, including cross-storm ranking.
* Equal-storm AP computes within-storm AP, then averages those storm
  values with equal weight. Only 16 storms have both classes; undefined
  AP from the five all-negative storms is excluded, not set to zero.
  The pooled analysis retains all 21 storms.
* The same storm resample is shared by quantum and classical, by all
  seeds and by shot replicates. Within each model seed average metrics
  across shot replicates, then average across three model seeds; do not
  treat seeds or replicates as independent storms. 2,000 percentile
  bootstrap draws, seed 8603, descriptive 95% paired intervals; no
  multiple-comparison correction or confirmatory significance claim.
  Conditional on these trained seeds and the reused validation set.
* Equal-storm analysis covers nine common exact/shot conditions across
  five quantum architectures; pooled raw-score bootstrap covers ideal,
  moderate exact, and moderate 8192 shots, AP and F2. Primary comparisons
  against parameter-matched controls, strongest fixed RBF32 and fixed
  angle control; additional A BO vs angle BO, B vs A BO and A BO vs A
  fixed. Both decision policies are consolidated, bootstrap uses frozen
  validation-selected thresholds.

Preliminary independently recalculated from uploaded storm tables:
A BO minus matched BO sine: pooled AP +0.017060 (ideal), equal-storm AP
-0.008493 (descriptive 95% interval -0.016810 to -0.000853). Moderate
equal-storm AP -0.017690 (-0.031736 to -0.008823). Fixed A minus matched
fixed sine: ideal equal-storm AP +0.005549 (-0.003026 to +0.015055).
These contradict a universal improvement claim; retain both A variants
and all six Phase 5D classical controls for the independent calibration
and test gates, rather than cherry-pick the favorable metric. Phase 8C
selection locks the candidate roster, checkpoint checksums and original
thresholds, not an unconditional declaration of a winner.

Record observed 5D training/feature/inference times and 8A/8B feature
and inference times separately (not combined as if measured back to
back); circuit-level accounting: four qubits, A uses 16 logical one-wire
gates (Rot treated as one logical gate) and eight CNOTs, one shared Z
measurement setting per occurrence; B uses eight RY and eight IsingZZ
gates per compute-uncompute pair, 32 landmark settings. Shot count times
settings times occurrence count is hypothetical execution count, not
hardware timing, no transpilation/device claim. CPU simulator runtime and
GPU model inference are not QPU speedup evidence.

## Workstation

Use barbeq_final; no new GPU simulation or model training is necessary.

```bash
python -m pytest tests/test_phase8c_analysis.py -v
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase8c \
    --dataset artifacts/phase2/candidate-v3 \
    --phase8a artifacts/phase8a --phase8b artifacts/phase8b \
    --phase5c artifacts/phase5c --phase5d artifacts/phase5d \
    --output-dir artifacts/phase8c/summary-v1
tar -czf artifacts/phase8c/phase8c-review-v1.tar.gz \
    -C artifacts/phase8c summary-v1
```

Run directories are immutable. Send the resulting archive for review,
keep all previous artifacts. Any checksum or alignment failure requires
diagnosis, not a relaxed test or overwritten run. Gate 9 calibration
requires separate approval and a previously untouched calibration split.
