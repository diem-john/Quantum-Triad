# Phase 11D — Whole-history quantum trajectory fidelity kernel

Researcher approved Phase 11D after review of Phase 11C. This is one bounded,
conditional development experiment, not another search or independent test.
The accepted Phase 11C manifest is pinned, including its original source
commit and exact inventory. Phase 11A/B/C provenance, original dataset,
82 training storms, 665 snapshots, 33 buses, 4 outer/3 inner storm-disjoint
folds are retained. Risk-label cutoff remains .43. Original validation,
calibration, test and Danas must not be used for model selection or new
predictions. Actual bus outage labels are not available in this dataset.

## Hypothesis and design

Previous Branch B used local edge/time-to-last similarities as attention
priors. Test whether a **single explicit fidelity kernel over the complete
ordered four-observation trajectory**, with a separate residual path, adds
discriminative value beyond a classical STGNN that already receives the
same four observations and physical graph.

Four qubits (one per hazard feature), four chronological data uploads.
For observation t, let u = x / pi (original frozen angles in [-pi,pi]),
theta = pi*(u+1)/2. Apply RY(theta) and RZ(pi*u/2) to each qubit, then
four ring IsingZZ(2*c*u_i*u_(i+1)) gates. c=.75 is fixed for interacting;
c=0 is the separable comparison. RY and RZ do not commute, so even the
separable control encodes order. No trainable circuit parameters or
post-assessment tuning. The fixed circuit uses 32 single-qubit and 16
two-qubit logical gates per interacting forward preparation.

K(x,l) = |<psi(l)|psi(x)>|^2 is evaluated exactly in ideal simulation.
A single deterministic shared 16-landmark bank is chosen **only from
fit-fold trajectories**: fit a standard scaler on the 16 unrolled
coordinates, select closest standardized point to the center, then
greedily maximize distance to nearest selected landmark, stable tie
break. Inner banks never include the inner assessment or outer assessment
rows; outer banks never include the outer assessment rows. No labels used.
Fit-only standardization also supplies a whole-history classical RBF
K(x,l)=exp(-||z_x-z_l||^2/16). All models have the same history, labels,
graph, epochs, optimizer, initialization and nominal trainable parameter
count. We predeclare the bandwidth and regularizer, not select them
using outer scores. This is not an exhaustive optimal-kernel comparison.

For each kernel family, form the ideal landmark Gram W and freeze
phi(x)=K(x,L)(W+0.05 I)^(-1/2). All Nyström outputs have 16 coordinates.
A bias-free linear projection of phi is added to the STGNN's temporally
pooled representation before the same classifier. No spatial or
temporal kernel-attention prior is used. The plain control gets
all-zero features, hence its residual is inactive (nominal matched
parameter count but fewer effective parameters). RBF, separable,
interacting controls all have identical active capacity. A fit-derived
native-channel scaler is shared in the backbone. Graph hyperparameters
are frozen from the accepted 11B **plain-selected** config per outer
fold, selected on that fold's inner training-only evidence; there is
no new search. All four models share this anchor; the comparison is
conditional and exploratory, not a proof of universal optimality.

| Variant | Residual |
|---|---|
| trajectory_plain | Zero vector |
| trajectory_rbf | Whole-history RBF Nyström |
| trajectory_separable | RY/RZ trajectory fidelity Nyström, c=0 |
| trajectory_quantum | Interacting trajectory fidelity Nyström, c=.75 |

## Workload and statistics

3 inner fits per outer fold/model, seed 42, 30 epochs, threshold selected
by maximum inner-OOF F2 (highest-threshold tie break). Freeze all 4
thresholds before outer assessment. 3 refits at seeds 42/43/44, same
30 epochs each. Totals: 48 inner fits + 48 refits = **96 fits,
2,880 epochs**; 24 fits / 720 epochs per outer fold. No early stopping
or target chasing. Report default .5 and frozen inner-selected
decision thresholds; neither changes the .43 label cutoff.

Primary equal-fold mean AP; pooled AP secondary; AUROC, accuracy,
precision, recall, F1, F2, balanced accuracy, specificity, Brier.
Compare quantum against all three controls with paired 2,000-draw
whole-storm bootstrap stratified by outer fold (same draws across
models/seeds), equal-fold and pooled AP/F2 intervals and per-fold
differences. Noise replicates averaged within seeds.
A defensible positive development signal requires quantum to improve
primary AP over RBF and separable with positive paired intervals, not
just exceeding plain or the 90% threshold on a single metric.
Intervals conditional on frozen models and existing development folds,
not multiplicity-adjusted nor independent test confirmation.

Noise simulation is frozen ideal-model inference, not noisy retraining.
Use the same moderate Phase 8B channel profile, sequential noisy
prepare/inverse plus readout on all assessment-trajectory/landmark pairs
for trajectory_quantum only. Density/effect contraction must match a
direct full compute-uncompute probability and ideal statevector parity.
Exact survival is generally asymmetric and not a PSD fidelity kernel;
apply the frozen *ideal* Gram whitening unchanged to survival and to
three independently sampled 8192-shot versions per seed/fold. No
normalizing away loss or replacing noisy diagonals. Archive all raw
noise survival values, pair/shot counts, channel rates, measured runtime,
Gram eigenvalues, fit-affinity diagnostics and checkpoint preprocessing.
A directly sampled interacting compute-uncompute pair has 64 logical
single-qubit and 32 two-qubit gates before decomposition. These are
simulation/logical counts, not real hardware or QPU wall time. The
conditional noise study tests only inference with ideal fit landmarks
and weights; physical-device noise robustness remains unvalidated.

Total 8 conditions (four ideal + quantum moderate exact and 3 shot
replicates) per seed: 24 pooled OOF arrays, 96 outer prediction runs.
Quantum simulation is four-qubit CPU NumPy; all STGNN training can use
the 3 RTX 2080 Ti GPUs. Retain existing environments, do not install
CUDA-Q into barbeq_final. Full reference tests require torch; core
tests skip those only when unavailable.

## Workstation execution

Existing candidate-v3, phase10/summary-v1, phase11a/summary-v1,
phase11b/{summary-v1,runs-v1} and phase11c/{summary-v1,runs-v1}
must remain unchanged. All new outputs are non-overwriting.

    cd ~/projects/Quantum-Triad
    git switch feature/barbeq-quantum-kernel-attention
    git pull --ff-only origin feature/barbeq-quantum-kernel-attention
    conda activate barbeq_final
    git status --short
    python -m pytest tests/test_phase11d.py tests/test_phase11c.py tests/test_progress.py -v -rs

Use a Bash array to avoid copying incorrect artifact roots:

    common=(
      --dataset artifacts/phase2/candidate-v3
      --phase10 artifacts/phase10/summary-v1
      --phase11a artifacts/phase11a/summary-v1
      --phase11b artifacts/phase11b
      --phase11c artifacts/phase11c
      --threads 2
    )
    CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11d audit "${common[@]}"

    python -m scripts.launch_phase11d "${common[@]}" \
      --gpus 0 1 2 --output-root artifacts/phase11d/runs-v1

The launcher shows overall 2,880 and per-fold 720 completed epochs with
live tqdm ETA. Noise stage shows actual row progress and a separate
approximate row ETA; preprocessing and audit do not falsely increment
epoch counts. The first three folds run in parallel; fold 3 is queued
on the first successful GPU. Require all four worker exit codes zero.
The epoch ETA is not a total wall-time guarantee (audit, map-building,
noise and save overhead). If tqdm is missing install tqdm==4.67.1.
For an optional second terminal:

    python -m scripts.monitor_progress \
      --state-dir artifacts/phase11d/runs-v1/progress \
      --workers f0:720 f1:720 f2:720 f3:720 --unit epoch

If a worker failed, preserve its logs and progress. Retry only missing
fold(s), with their output destination still nonexistent, and a new
progress file. Example:

    CUDA_VISIBLE_DEVICES=2 python -m scripts.run_phase11d fold "${common[@]}" \
      --fold 3 --device cuda --output-dir artifacts/phase11d/runs-v1/fold3 \
      --progress-file artifacts/phase11d/runs-v1/progress/f3-retry.json

After all four complete:

    CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11d summarize "${common[@]}" \
      --runs-root artifacts/phase11d/runs-v1 \
      --output-dir artifacts/phase11d/summary-v1

    CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11d verify "${common[@]}" \
      --runs-root artifacts/phase11d/runs-v1 --run artifacts/phase11d/summary-v1

    tar -czf artifacts/phase11d/phase11d-review-v1.tar.gz \
      -C artifacts/phase11d summary-v1 runs-v1

Both summary/verify rebuild fit-only landmarks, verify hashes, thresholds,
matched parameter counts and initial-state hashes, replay raw scores,
and show paired bootstrap progress for 24 score sets. Upload archive.
Stop for human review; no new held-out evaluation or further tuning
authorized. If negative, report the RBF and separable controls honestly
and conclude this trajectory line of investigation.
