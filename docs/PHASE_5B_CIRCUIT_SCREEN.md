# Phase 5B — Bounded ideal quantum circuit screen

[Gate 5B approval](../configs/approved_phase5b.json) follows the verified
[Phase 5A report](validation/phase5a/workstation-diagnostics-v1/summary.json).
All original caches agreed within 1e-5 and the fixed linear probes showed
weak quantum feature discrimination. Keep all negative Phase 4/5A evidence.
No outer-validation, calibration, test or Danas prediction, no change to the
approved 0.43 synthetic vulnerability threshold, no graph fitting, CGWO,
Bayesian optimization or noise in this phase.

## Fixed design

The existing physical-to-angle transform is unchanged. Let t=(x+pi)/(2*pi)
for the original clipped input x in [-pi,pi]. Remap directly to theta=t*s,
where s=pi/2 or pi. This avoids the full-period endpoint alias of the original
RX embedding; it does not undo earlier physical clipping or guarantee
information preservation.

**A circuit:** four local RX or RY gates, then 0, 1 or 2 seeded Rot/CNOT
ring layers; the two-layer data-reuploading version applies the same data
angles before layer 2. Ring range 1 then 2. A measures Z on all four wires.
Weights are fixed, legacy RandomState(seed), same (2,4,3) tensor across
candidate circuits. No variational training. For depth 0, RX and RY yield
the identical analytic cos(theta); only RY is included to avoid duplicate
candidates. Seven four-channel classical controls per span: cosine, sine,
shifted cosine (pi/4), centered tanh, fixed random-mix cosine, sine and
tanh. Random-mix weights W ~ N(0,1)/2 and biases uniform [-pi,pi] use the
same declared seeds; no tuning beyond the fixed grid.

**B circuit:** RY product state with each theta, followed by a commuting
four-edge ring ZZ interaction. u=2*t-1, so -1 <= u_i <= 1. Each pair applies
exp(-i lambda*u_i*u_(i+1)*Z_i*Z_(i+1)) for lambda in {0,0.1,0.25,0.5}.
The previously proposed coupling scale is implemented with centered
unit-domain features, NOT the previous (pi-x_i)(pi-x_j) phase.
The output comprises fidelities to train-fold landmarks. Lambda=0 is
exactly the separable classical product kernel
K(x,l)=product_i cos^2((theta_i(x)-theta_i(l))/2). It is an explicit
noninteracting reference, not evidence of an entangling quantum advantage.
Both zero-layer and zero-coupling closed forms are numerically tested.

**Landmarks:** initial 8. Draw actual distinct fold-fit rows either by
a seeded permutation or deterministic coverage (nearest to fold-fit
standardized centroid, then farthest-point selection). A bank of 32 nested
actual rows is constructed so increasing the landmark count preserves the
prefix. Coverage may favor outliers; keep both policies. Standardization
and landmarks use ONLY fold-fit rows, never assessment storms. RBF controls
use the same bank, same fold-fit standardized original angle input, and
eight fixed gamma values from 1/32 to 4.

| Family | Initial configs | Extra refinement |
|---|---:|---:|
| A quantum | 14 | 0 |
| A classical | 14 | 0 |
| B quantum | 16 | 4 |
| B classical RBF | 16 | 4 |
| Raw and angle references | 2 | 0 |

The top two completed B configurations within each respective family
are refined with 16 and 32 landmarks (four extra each). 62 + 8 = 70 unique
configuration trials; 3 seeds × 4 original storm folds = 840 total
logistic fits. The original saved Phase 5A report is checked against the
Gate 5B manifest digest and all file hashes, and all fold assessments are
reconstructed and compared exactly. Mean fold AP is the primary screen,
mean fold AUROC the tie-break, then ID. Class-balanced logistic C=1,
train-only flattened-window StandardScaler, 1000 max iterations.
Candidate and fold failures (including convergence warnings) stay in the
trial ledger, and incomplete candidates are not eligible. A complete run
requires every planned fit and no recorded errors. Select top overall A/B
and retain best interacting A/B even when a separable exact classical
control ranks first. Shortlist reconstruction and geometry are diagnostic
only. Equal configuration counts do not mean identical computational cost.

This is adaptive screening within the training folds, not an unbiased
estimate of generalization of the selected candidates. Do not claim
predictive quantum advantage, hardware speedup, or entanglement causality
from these numbers. The exact small-state NumPy simulator is used for
screening speed; it is not a CUDA-Q GPU benchmark.

## Workstation execution

Use the existing reference environment (no new package installations).
First run the fixed screen.

```bash
cd ~/projects/Quantum-Triad
git pull --ff-only
conda activate barbeq_final
python -m pytest tests/test_phase5b_screen.py -v -rs

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase5b_screen \
    --dataset artifacts/phase2/candidate-v3 \
    --threads 4 --output-dir artifacts/phase5b/screen-v1
```

Default Phase 5A source is the archived, verified workstation report in
docs/validation/phase5a/workstation-diagnostics-v1. No need to re-upload
binary features/checkpoints. The output is immutable and contains all
trial records, configuration inventory, ranked list, selected candidates,
matched family AP deltas, fold/landmark evidence, and shortlist diagnostics.
Expected: 840 fits, zero failed fits, screen_complete=true. If failures
occur, the output ledger is retained and the command returns nonzero;
send the error/summary, do not discard or silently repeat.

### Backend parity for screening shortlist

Before graph training, compare shortlist against PennyLane and CUDA-Q
on real fold-0 training rows and, for B, that exact fold's selected
landmarks. The new A and B kernels are evaluated independently; ideal
expectation/fidelity matrix errors must be <=1e-5. The CUDA-Q parity script
includes PennyLane reference calculations and rejects any incomplete
screen, changed manifest or altered bank. It executes the best overall
and best interacting A/B, deduplicated, for seeds 42/43/44. No sampling,
density matrices, training or artificial noise.

```bash
conda activate barbeq_cudaq
CUDA_VISIBLE_DEVICES=2 python -m scripts.preflight --profile cudaq --require-gpu

CUDA_VISIBLE_DEVICES=2 BARBEQ_PHASE5B_CUDAQ_TARGET=nvidia \
    python -m pytest tests/test_phase5b_cudaq_parity.py -v -rs

CUDA_VISIBLE_DEVICES=2 python -m scripts.check_phase5b_parity \
    --screen-root artifacts/phase5b/screen-v1 \
    --backend cudaq --target nvidia \
    --output-dir artifacts/phase5b/parity-v1
```

If the chosen A circuit does not entangle, label it nonentangling, and if
a B map has zero interaction, label its fidelity classically equivalent.
Neither requires GPU computation in a deployed classical pipeline.

Submit the two compact directories (no binary models):
```bash
tar -czf artifacts/phase5b/screen-parity-v1.tar.gz \
    -C artifacts/phase5b screen-v1 parity-v1
```

Stop for review after 5B. 5C graph residual architecture, CGWO, BO,
uncertainty calibration, CTQW and simulated noise remain separate stages.
