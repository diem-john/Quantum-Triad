# Gate 8A — Frozen A-circuit noise sensitivity

Approved scope: use the exact accepted Phase 5D fixed and equal-budget-BO A
checkpoints at seeds 42, 43, 44, with the all-feature mask and original
validation set. Risk labels remain at 0.43. No retraining, threshold selection,
recalibration, B/AB noise, held-out inference, or islanding. The original
model binaries, predictions, and selection must remain in the workstation
Phase 5D artifact tree. Their hashes are bound to the accepted archive.

## Circuit and channel model

Four RX half-span input rotations, two layers of four seeded Rot operations
and four ring CNOTs each, with RX data reupload before the second layer.
The rates are illustrative logical-gate error probabilities, not calibrated
hardware parameters. A Rot is one logical operation, not a transpiled gate
sequence. Depolarization is uniform over nonidentity Pauli operators: three
for a single wire and 15 for a pair. For k wires the channel is
(D_p(\rho)=(1-p)\rho + p/(4^k-1)\sum_{P\ne I}P\rho P^\dagger).
Single-wire depolarization follows RX and Rot; two-wire depolarization follows
CNOT. Amplitude damping and phase flip follow each logical operation on all
participating wires. In combined cases the order is depolarization, amplitude
damping, then phase flip. Symmetric independent bit flips act on the final
joint distribution as a readout error. This is not a physical-device model.

* 28 exact profiles: ideal, five rates (0.001, 0.005, 0.01, 0.02, 0.05) for
  each of five isolated channels, plus mild and moderate combined.
* Combined mild rates (depol1, depol2, amplitude, phase, readout):
  (0.001, 0.005, 0.001, 0.001, 0.005); moderate:
  (0.005, 0.02, 0.005, 0.005, 0.02).
* 24 shot conditions: ideal and moderate, 128/512/2048/8192 joint bitstring
  shots, three independent replicates. Sample separately per repeated row
  occurrence, and share the sampled features across the two models.
* 52 conditions × 3 seeds × 2 checkpoints = 312 validation evaluations.
  Both original default and validation-selected thresholds are immutable.
  Compute per-storm metrics under both policies. Replicates are averaged
  within seeds before calculating between-seed standard deviations.

NumPy complex128 CPU density simulation is the production noise engine;
PennyLane default.mixed independently checks all channel profiles on
training rows. Exact zero-error features are compared to the original ideal
implementation. Three RTX 2080 Ti GPUs accelerate frozen graph inference,
not NumPy density simulation. CUDA-Q target smoke probes are separately
reported and cannot be interpreted as noisy hardware or performance evidence.

## Workstation workflow

Run from the clean, updated final-development branch. Retain original files.
Use a fresh output suffix if a run directory already exists; do not erase it.

```bash
conda activate barbeq_cudaq
CUDA_VISIBLE_DEVICES=2 python -m scripts.check_phase8a_cudaq --target density-matrix-cpu \
  --output artifacts/phase8a/cudaq-cpu-v2.json
CUDA_VISIBLE_DEVICES=2 python -m scripts.check_phase8a_cudaq --target nvidia \
  --output artifacts/phase8a/cudaq-gpu-v2.json
conda activate barbeq_final
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase8a pilot \
  --dataset artifacts/phase2/candidate-v3 --threads 2 \
  --output-dir artifacts/phase8a/pilot-v1
```

The CUDA-Q 0.16 CNOT probe registers two-qubit depolarization on the base X
operation with one control via `add_all_qubit_channel`. The first workstation
probe rejected `cx`; retain that v1 report and use v2 for the corrected probe.
CUDA-Q target probes are optional capability evidence, and failures must
be reported rather than silently substituted. Primary sweep requires a
successful 84-profile/seed PennyLane parity pilot and a conservative
projected serial runtime below one hour. Pilot uses only training feature
rows; validation access is limited to counting distinct rows/occurrences
for cost estimation. A failed budget pilot requires further approval.

```bash
python -m scripts.launch_phase8a \
  --dataset artifacts/phase2/candidate-v3 --pilot artifacts/phase8a/pilot-v1 \
  --phase5d artifacts/phase5d --output-root artifacts/phase8a/runs-v1
python -m scripts.summarize_phase8a \
  --dataset artifacts/phase2/candidate-v3 --pilot artifacts/phase8a/pilot-v1 \
  --runs-root artifacts/phase8a/runs-v1 --output-dir artifacts/phase8a/summary-v1
```

If any worker fails, inspect its log. Preserve the failed sweep root; use
a new suffix only after diagnosing. Summary verifies all 312 evaluations,
all scores/labels/alignment and every metric and per-storm metric, and
checks original thresholds from the accepted archive. Comparisons include
all six frozen Phase 5D classical controls, including matched sine fixed/BO
and strongest fixed RBF32. Store the original model files and full noise
scores locally; share the pilot, manifests, compact metrics, and summary
for the next human approval gate. No quantum advantage is assumed.

## Independent references

CUDA-Q 0.16 Python API: https://nvidia.github.io/cuda-quantum/0.16.0/api/languages/python_api.html
