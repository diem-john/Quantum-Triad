# Phase 16 — CUDA-Q quantum-output conformal prediction and CTQW

Approved request: one bounded final phase, both quantum algorithms executed on
CUDA-Q 0.16 NVIDIA target, no PennyLane fallback. This is a **new downstream
experiment**, not a change to the accepted Phase 15 weights or risk labels.
Source Phase15 manifest, dataset and fold 0/100%/qp_adaptive/seed42,43,44
checkpoints are pinned. Phase15 final architecture was development-only;
previously exposed historical test and Danas are descriptive assessment,
not independent confirmation. No actual utility outage labels.

## Quantum-output conformal prediction (QCP)

Earlier QCP calibrated classical scores using quantum feature inputs. Here
the original STGNN backbone and fusion remain frozen, including kernel
parameters, whitening, training-only landmarks, and graph scaler. Reproduce
its ideal Branch A and topology fidelity states via CUDA-Q get_state;
simulator statevector overlaps give the ideal fidelity map. Classical
polynomial kernel, preprocessing and PyTorch frozen graph forward are classical.
Replay one accepted Phase15 assessment snapshot per model against stored scores.
One chronological middle snapshot per storm (upper middle for even counts)
keeps the new stage bounded. Fit head on only the original outer fold's fit
storm snapshots. Use 14 original calibration storms and 20 historical test
storms plus one Danas case, one timestamp each.

Extract the actual fused vector before the original classifier. Fit standard
scaling/PCA on fit rows only; four PCA scores clipped to [-3,3] and encoded
as four angles. Prepare a four-qubit data-reuploading entangling circuit.
Estimate class density ensembles using ideal CUDA-Q states on fit rows:
rho_c = mean |psi(x)><psi(x)| for y=c. Equal class weights; construct a
rank-eight projective classifier using top eight eigenvectors of rho_1-rho_0.
The learned measurement basis maps those eigenvectors to q0=1 and remaining
eigenvectors to q0=0. A custom four-qubit unitary followed by CUDA-Q sampling
returns **native binary measurement outcomes**, not software Bernoulli draws
from the old graph probability. Custom-operation ordering verified by
Born/observable parity before assessment; fail closed on mismatches.
This is a small quantum measurement head attached to frozen graph embeddings,
not an already validated Phase15 predictor or a learned full QNN retraining.

Actual shot counts at 256 and 1024, plus 1024 shots with 0.02 explicit
output bitflip channel. Same protocol on calibration and assessment; separate
quantile per condition/seed/method. Count-based discrete nonconformity
s(x,c)=1-N_c/M, finite-sample rank ceil((n+1)(1-alpha)), alpha=.10.
Prediction sets are formed using held-out **quantum measurements**; quantile
ranking is classical, as in conformal prediction literature (no claim of a
quantum sorting advantage). The approach is inspired by Park and Simeone,
*Quantum Conformal Prediction for Reliable Uncertainty Quantification in
Quantum Machine Learning*, IEEE TQE, DOI 10.1109/TQE.2023.3333224. This
empirical-mass binary score is our specified variant, not a verbatim
reproduction of every method in the paper.

Compare native shot-based QCP against conventional CP applied to the original
frozen graph score and exact new quantum readout. Pooled bus reference and
storm-max over the 33 **selected snapshot** labels (not all storm snapshots).
With 14 calibration storms, storm-max rank is 14; its exchangeability-based
coverage pertains to the selected snapshot of a future exchangeable storm.
Pooled observations are correlated; empirical coverage is descriptive.
Export AP/AUROC, threshold metrics, marginal and positive coverage,
simultaneous snapshot coverage, singleton, ambiguous, empty and set size.
No model/head/threshold selection on calibration or historical test.

## CUDA-Q CTQW

Encode bus numbers 1..33 into six qubits (state 0 and 34..63 are padding).
Use active radial edges only. Contingency isolates incident edges of flagged
buses while retaining them as singleton component nodes. This is a modeled
fracture, not a switch optimization or observed failure. H is the unweighted
adjacency Hamiltonian. For each edge (u,v), compute a reversible computational
basis mapping to two states separated by one bit. A five-controlled RX of
angle 2*t/steps implements exp[-i*(t/steps)(|u><v|+|v><u|)] exactly for that edge;
undo mapping. First-order Lie–Trotter product, eight steps, t=1 (dimensionless).
All 33 starts, exact CUDA-Q state and genuine 2048-shot CUDA-Q measurements.
Symmetrize max transition probability and connect pairs above 0.002; compute
candidate partition from these transitions (not the input adjacency).
Exact connected components of the input graph are reference; exact SciPy
matrix exponential used only as numerical evolution reference. Report
exact/shot partition matches, pair agreement, components and membership,
main-grid component size, probability error, padding leakage, shared-case cost.
Time column includes quantum + reference computation; duplicated graphs are
cached and flagged. No comparative speedup claim.

Structural cases: intact, Bus 6, Buses 6/18/25, all buses. In each seed,
three historical test storms selected by fixed SHA-256 storm-ID ordering
and Danas middle snapshot. Compare point quantum-head score >=0.5,
singleton failure sets {1}, and conservative sets containing 1 or empty
(uncertain or empty used as stress scenario, not operational certainty).
Use shot1024 pooled-bus conformal sets; storm-max remains a reported
alternative, not silently substituted. Deduplicate identical post-contingency
graphs. No noise in CTQW in this bounded phase; finite shots are studied.
No electrical feasibility, energized island or restoration claim: no power
flow, dispatch, load-source balancing, or switch optimization in this phase.

## Run (Ubuntu workstation, three 2080 Ti GPUs)

Use the separate existing **barbeq_cudaq** environment (CUDA-Q 0.16, PyTorch
2.6 CPU wheel; graph forward is classical CPU to avoid mixed CUDA libraries).
The quantum runtime requires the NVIDIA target; no fallback to CPU quantum
simulation or PennyLane. Circuit parity and actual native readout/noise and
CTQW sampling must pass before the full campaign.

```bash
cd ~/projects/Quantum-Triad
git switch feature/barbeq-quantum-kernel-attention
git pull --ff-only origin feature/barbeq-quantum-kernel-attention
conda activate barbeq_cudaq
git status --short
python -c "import cudaq,torch,tqdm; print(cudaq.__version__); print(torch.__version__); print(cudaq.num_available_gpus())"
CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase16 preflight
CUDA_VISIBLE_DEVICES=2 python -m pytest tests/test_phase16.py -v -rs
python -m scripts.launch_phase16 \
    --dataset artifacts/phase2/candidate-v3 \
    --phase15 artifacts/phase15/full-v1 \
    --gpus 0 1 2 --threads 2 \
    --output-root artifacts/phase16/full-v1
```

The launcher distributes seed42/43/44 across GPUs, shows status plus latest
tqdm worker stage and has full per-circuit and CTQW-case bars in logs. Runs
are bounded to one snapshot/storm but actual runtime depends on CUDA-Q device
compilation and sampling. Do not overwrite results. If a worker exits,
inspect logs and use --resume after diagnosing (completed seed outputs kept).
Do not change the pinned backend/noise silently if a target fails. Upload:
`artifacts/phase16/full-v1/phase16-review-v1.tar.gz`. It includes raw native
counts, fitted head, prediction sets and score IDs, exact and shot CTQW
transitions, matched metrics, manifests and logs.

Local validation in inspection workspace: pure analysis assertions (five
tests, including all 2016 padded edge basis mappings); compileall. CUDA-Q,
pytest, PyTorch and GPU were not available locally, so CUDA-Q compilation
and hardware-specific behavior need the workstation preflight.
