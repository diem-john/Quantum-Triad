# Phase 4 — Ideal Quantum Kernel Network and matched graph controls

Gate 4 approved 2026-12-21. [Approval](../configs/approved_phase4.json) and
[researcher-reported Phase 3 evidence](validation/phase3/workstation_gate4_evidence.json)
record 30/30 complete classical model-seed runs on candidate-v3. All three
RTX 2080 Ti GPUs have passed reference preflight. Graph/AP results reported
in chat (mean ± sample SD): raw 0.75638 ± 0.01490; angle 0.75755 ± 0.01350.
Full Phase 3 summary/manifests were not uploaded; cache preparation rechecks
all original file hashes and coverage directly on the workstation. Paired
comparisons are computed from original local manifests, not rounded logs.

## Design and fixed initial settings

Same four observed features, chronological 4 × 3-hour lookback, six-hour
horizon, risk label threshold 0.43, and normally closed 33-bus graph as
Phases 2–3. Calibration/test/Danas remain inaccessible to model fitting or
prediction. Labels remain synthetic vulnerability proxies, not measured outages.

- Four qubits (one per angle feature), two StronglyEntangling layers, legacy
  seeded RandomState weights, not variationally trained or optimized.
- A: four Pauli-Z expectation features from the existing QKN circuit (RX
  angle embedding then two seeded Rot/CNOT layers).
- B: eight fidelity similarities to distinct randomly chosen train-only
  angle vectors, K(x,l)=|<phi(l)|phi(x)>|². Existing H/RZ + ring ZZ
  feature map, distinct from A. Cache statevectors and calculate overlaps
  rather than reevaluate both circuits for every landmark pair. No full
  21,945 × 21,945 Gram matrix and no claim of an SVC Gram-kernel experiment.
- A+B: concatenate before train-only channel scaling; independently project
  to four latent channels, then H=(1-w)H_A+wH_B, w=0.5. This is the existing
  shared trainable projection mechanism. It adds parameters, so compare to
  the classical angle+RBF hybrid using identical projections and weights.
- Classical RBF-landmark control: exactly the same eight train-only landmark
  rows, standardized using only training angles; exp(-||z(x)-z(l)||²/4).
- Five variants, all three paired seeds 42/43/44 (15 total model-seed runs).
  Fixed Phase 3 optimizer, train-only weighted BCE, standardization, early
  stopping, AP metric, validation threshold F2 selection. No CGWO/BO in this
  first fixed experiment. Report parameter counts, separate extraction and
  graph times, and paired AP deltas (descriptive, not a confidence interval).

| ID | Representation | Key comparator |
|---|---|---|
| qstgnn_a | 4 expectation channels | Phase 3 angle STGNN |
| qstgnn_b | 8 quantum fidelity channels | stgnn_rbf_landmarks |
| qstgnn_ab | 4 + 8, projected and weighted | stgnn_angle_rbf and Phase 3 angle STGNN |
| stgnn_rbf_landmarks | 8 classical RBF similarities | qstgnn_b |
| stgnn_angle_rbf | 4 angle + 8 RBF, identical fusion | qstgnn_ab |

Each exact simulator run extracts from train/validation separately,
deduplicating identical rows without rounding and preserving temporal/bus/
snapshot ordering. Persist branch caches, train-only landmark indices and
values, A weights, RBF scaler, backend/target/provenance and hashes. The
cache is prepared in `barbeq_cudaq`, GNN training in `barbeq_final`; no
mixed CUDA dependencies. CUDA-Q A uses the existing observe-based QKN;
B uses CUDA-Q statevector amplitudes and matrix overlaps. PennyLane is an
independent reference and explicit alternative backend, not silent fallback.
Before preparing a full CUDA-Q cache, compare both A and B on real training
rows and landmark rows to the PennyLane reference (absolute tolerance 1e-5),
including direct fidelity and ideal symmetric PSD unit-diagonal Gram tests.
No shots or simulated noise in this phase; noisy circuits require a separate
scientific protocol (depolarization, relaxation, readout and shot noise to be
defined and verified after the ideal baseline). Statevector access is a
simulation capability, not a hardware method or evidence of quantum speedup.

## Workstation execution

```bash
cd ~/projects/Quantum-Triad
git pull --ff-only
conda activate barbeq_final
python -m pytest tests/test_phase4_features.py tests/test_phase3_graph.py -v -rs

conda activate barbeq_cudaq
CUDA_VISIBLE_DEVICES=2 python -m scripts.preflight --profile cudaq --require-gpu
CUDA_VISIBLE_DEVICES=2 BARBEQ_PHASE4_CUDAQ_TARGET=nvidia python -m pytest tests/test_phase4_cudaq_parity.py -v -rs
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase4_quantum prepare \
  --seed 42 --backend cudaq --target nvidia --check-only
```

The new four-qubit CUDA-Q tests are workstation requirements; do not assume
prior two/three-qubit A tests establish fidelity-state GPU parity. Stop on
any failures. If successful, start seed 42 (immutable directory; progress
reported by unique row count). Avoid concurrent CUDA-Q and Torch on the same
physical GPU. Circuit runtime may dominate graph training. A cache may be
large; retain it on the workstation and never commit large NPZ/checkpoints.

```bash
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase4_quantum prepare \
  --seed 42 --backend cudaq --target nvidia \
  --output-dir artifacts/phase4/cache/s42

conda activate barbeq_final
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase4_quantum train \
  --seed 42 --device cuda --cache artifacts/phase4/cache/s42 \
  --output-dir artifacts/phase4/runs/s42
```

Once seed 42 succeeds, verify CUDA-Q target parity on GPUs 0 and 1 using
`barbeq_cudaq` (reference Torch preflights already passed). In two independent
terminals, GPU 0/seed43 and GPU 1/seed44:

```bash
# Change to GPU=1 SEED=44 in the second terminal.
GPU=0
SEED=43
conda activate barbeq_cudaq
CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.preflight --profile cudaq --require-gpu
CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.run_phase4_quantum prepare \
  --seed "$SEED" --backend cudaq --target nvidia \
  --output-dir "artifacts/phase4/cache/s${SEED}"
# Switch only after successful preparation.
conda activate barbeq_final
CUDA_VISIBLE_DEVICES="$GPU" python -m scripts.run_phase4_quantum train \
  --seed "$SEED" --device cuda --cache "artifacts/phase4/cache/s${SEED}" \
  --output-dir "artifacts/phase4/runs/s${SEED}"
```

Run each command only after the preceding command succeeds. If CUDA-Q
parity fails, report exact output and stop rather than mix backends. A
separate complete PennyLane run is allowed with `--backend pennylane` and
no `--target`, under separate directories after explicit decision. Outputs
are atomic and immutable; do not overwrite runs or cache. Summarize:

```bash
conda activate barbeq_final
python -m scripts.summarize_phase4 --require-complete \
  --output-dir artifacts/phase4/summary-v1
```

Send summary.json, validation_summary.csv, paired_AP_deltas.csv,
paired_AP_summary.csv, phase3_validation_summary.csv, three run manifests
and three cache manifests (no binary features/checkpoints). Accept only if
all 15 runs verified and no held-out predictions; evaluate whether matched
controls are exceeded before choosing any subsequent optimization. Proceed
to next phase only after researcher review. No performance claim from fixture tests.
