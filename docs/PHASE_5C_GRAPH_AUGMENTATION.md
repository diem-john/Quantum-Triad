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
