# Phase 14 — topology-conditioned spatiotemporal fidelity

## Motivation and scope

Phase 13's accepted residual experiment completed 288 graph fits, but the
quantum correction was active in just one of four outer folds; full-data and
sample-efficiency signals were both negative. The working hypothesis is that
a local-history fidelity map mostly repeats information already learned by
Branch A and the graph network. This experiment tests a different *input
representation*, not a claim that a quantum circuit necessarily improves AP.

Use the same approved dataset and 0.43 risk-label cutoff, the same archived
four storm-grouped outer folds, three inner folds, nested storm availability
subsets and Phase 11B plain graph configuration. Phase 13 manifest and all
prior lineage must pass digest and inventory checks. No original validation,
calibration or test predictions are generated; Phase 10 outcomes were
previously exposed. This is conditional exploratory development on original
training storms only.

## Branch A and Branch B

A retains fixed expectation features on each bus's four observed timesteps,
16 features; a matched classical sine feature alternative and zero ablation
are retained. The ordinary STGNN still receives the same local angle history
and actual fixed adjacency with self-loops. B receives one of three histories:
true topology, local original angles, or topology with a fixed relabeling
of non-root nodes (root Bus 1 stays fixed, same tree degree/weights). The
scrambled descriptor is a negative control, not a changed GNN adjacency.

For each observed timestep, let w_i be the bounded wind angle in [-pi,pi].
For the rooted active tree, define d_ij as the sum of branch sqrt(R²+X²)
magnitudes along the unique path. This is an impedance-distance proxy, not
a power-flow calculation. Define a normalized inverse-distance weighted
mean over strict ancestors U(i) and strict descendants D(i), falling back to
the node's own w_i for an empty set. The third coordinate is half the
difference between parent wind (root uses self) and inverse-impedance
weighted immediate child wind (leaf uses self). Fourth coordinate is
pi(2|D(i)|/32 - 1), constant across the history. The three dynamic coordinates
are causal at each observed time. No future wind, bus labels, measured
outages, voltage or load are used to create these descriptors; normally-open
ties are excluded. These features derive from the **synthetic** IEEE-33
topology, not a surveyed Chiayi feeder. Both quantum and classical B use them.

For u=z/pi, reupload RY(pi(u+1)s/2) and RZ(pi*u*s/2) on all three dynamic
wires at all four t, with the static fourth wire rotated once. Apply
RZZ(2 b_ij u_i u_j) at each step on pairs (0,1), (0,2), (0,3), (1,3).
The interacting ideal kernel is K(z,z')=|<psi(z')|psi(z)>|². There are 8
bounded scale parameters, 4 qubits, 26 single-wire and 16 ZZ logical rotations
per feature-map preparation. The separable control omits ZZ; local and
scrambled controls use the exact same interaction schedule. RBF and
normalized degree-2 polynomial kernels use the same histories, standardization,
balanced alignment rows and number of search evaluations. The topology-linear
control uses fit-standardized 16 raw descriptor coordinates.

Twenty-four fixed-budget centered label-alignment trials per kernel family,
up to 64 rows per class, storm-weighted sampling, 16 fit-only maximin
landmarks for each descriptor, ideal PSD Gram regularized Nyström map
(ridge 0.05). Across topology families all fit rows, landmarks and
alignment labels are identical. Local/scrambled have their own fit-only
landmarks on the same candidate rows. No assessment labels select parameters,
landmarks, whitening or thresholds. Retain each family search trace and
kernel geometry diagnostics. A/B each has a 16-dimensional residual
projection and adaptive gate, with identical graph architecture, nominal
parameter count, initialization checksum, optimization and seeds for every
variant (zero branches naturally have no data-dependent contribution).
The primary is q_a_topo_q, not a post-hoc winner.

## Full-data roster (17 models)

| Model | A | B |
|---|---|---|
| plain | zero | zero |
| q_a | quantum | zero |
| c_a | sine | zero |
| topo_q_b | zero | interacting topology |
| topo_sep_b | zero | separable topology |
| topo_rbf_b | zero | RBF topology |
| q_a_topo_q | quantum | interacting topology (primary) |
| q_a_topo_sep | quantum | separable topology |
| q_a_topo_rbf | quantum | RBF topology |
| q_a_topo_poly | quantum | polynomial topology |
| q_a_topo_linear | quantum | standardized topology coordinates |
| c_a_topo_q | sine | interacting topology |
| c_a_topo_rbf | sine | RBF topology |
| c_a_topo_poly | sine | polynomial topology |
| q_a_local_q | quantum | interacting local |
| q_a_local_rbf | quantum | RBF local |
| q_a_scrambled_q | quantum | interacting scrambled |

At 25/50/75% use the seven frozen models q_a, q_a_topo_q,
q_a_topo_sep, q_a_topo_rbf, q_a_topo_poly, c_a_topo_rbf and c_a_topo_poly.
Each combination uses 3 inner fits (seed 42) to select its F2 threshold
from inner OOF scores, then 3 outer refits (42/43/44). 228 neural fits per
fold, 912 across four folds, 27,360 epochs, 456 outer checkpoints,
64 fit-group banks (7 kernel families across three descriptors), 174
pooled score sets including noise, 696 fold prediction sets.

## Simulated quantum noise and statistical decision

At full storm availability freeze trained weights, ideal whitening and
thresholds. On primary evaluate A-only, B-only and joint moderate channel
noise; A-only on q_a and B-only on topo_q_b. Each condition uses exact
mixed-state simulation and three independently seeded 8192-shot replicas.
Channel probabilities and the shot simulation reuse Phase 12 conventions.
B uses noisy chronological compute–uncompute survival (52 single-qubit
and 32 ZZ logical rotations per pair, not hardware transpiled counts),
not a guaranteed PSD noisy kernel. Verify state-vector zero-noise agreement,
direct density vs adjoint-effect agreement, trace/physicality/probability
constraints. A uses joint-bitstring simulated shot expectations; B uses
binomial survival. CPU NumPy circuit and mixed-state computations, GPU
PyTorch graph fits. No real QPU execution or computational speedup claim.

Equal outer-fold AP is primary, with pooled AP and threshold-based metrics
reported separately. 2,000 paired whole-storm bootstrap draws stratified
by outer fold, same draws across models/seeds/fractions. Full-data
development signal requires primary AP delta >=0.02 and lower 95% CI >0
against **all 16** registered full-data alternatives. Reduced-data signal
requires the same conditions for the mean of 25/50/75% AP deltas against
all six reduced-data alternatives. Pointwise conditional intervals, not
multiplicity-adjusted; neither criterion constitutes independent proof.
Compare true topology vs local/scrambled specifically, and topology
interacting vs separable/RBF/poly/linear to distinguish source information
from fidelity benefit. An AP or accuracy >0.90 by itself proves neither.
Failure means no positive registered development signal, not a reason to
remove a control or change the cutoff. Strong independent evidence would
require a frozen winner and new storm-disjoint observations, preferably
actual outage labels; computational advantage additionally needs a resource
scaling benchmark against strong classical algorithms.

## One command on Ubuntu with three RTX 2080 Ti GPUs

Keep all prior artifact directories unchanged. Require a clean source tree.
Execute on the prior feature branch, in the existing barbeq_final environment:

```bash
cd ~/projects/Quantum-Triad
git switch feature/barbeq-quantum-kernel-attention
git pull --ff-only origin feature/barbeq-quantum-kernel-attention
conda activate barbeq_final
git status --short
python -m pytest tests/test_phase14.py tests/test_phase12.py tests/test_progress.py -v -rs
python -m scripts.launch_phase14 \
    --dataset artifacts/phase2/candidate-v3 \
    --phase10 artifacts/phase10/summary-v1 \
    --phase11a artifacts/phase11a/summary-v1 \
    --phase11b artifacts/phase11b \
    --phase11c artifacts/phase11c \
    --phase11d artifacts/phase11d \
    --phase12 artifacts/phase12/full-v1 \
    --phase13 artifacts/phase13/full-v1 \
    --gpus 0 1 2 --threads 2 \
    --output-root artifacts/phase14/full-v1
```

The launcher audits all prior lineage before training, starts three folds in
parallel and schedules the fourth on the first free successful GPU. tqdm
shows aggregate and per-fold epoch counts, rates, ETA and current operations.
Kernel generation, CPU noise, summaries and compression add overhead;
epoch ETA is not end-to-end ETA. Bootstrap progress counts score sets.
Resume the same command with --resume after a failure (completed folds are
retained); never delete previous outputs. An incomplete published fold must
be preserved and a fresh output root used. Summary rebuilds all bank evidence
and exact simulated probabilities, checks fit/threshold/score consistency,
and verification replays all summary statistical tables. Checkpoints are
hashed but GPU training is not independently replayed. Upload:

`artifacts/phase14/full-v1/phase14-review-v1.tar.gz`

Local environment validation uses NumPy/scikit-learn circuit tests and a
shortened synthetic four-fold orchestration smoke (one epoch, three search
calls, five bootstrap draws, mocked graph fit/checkpoint). This does not
produce benchmark performance or test actual CUDA training. Run the
workstation pytest and full launch for scientific results.
