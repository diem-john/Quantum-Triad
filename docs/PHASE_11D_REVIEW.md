# Phase 11D — accepted trajectory-kernel result review

Researcher supplied phase11d-review-v1.tar.gz. Summary manifest SHA256:
`ea6a4468633ce4413cb6027bfc436312f0b312d8dcd143edac1dd4587e3c9491`.
Original clean experimental source commit:
`0e5bfebbf6c2f3834cdfa79ca6f9810425dd1a40`.
Exact approved candidate-v3 and Phase 11A/B/C lineage; label cutoff .43.
Original 82 training storms, 665 snapshots, 21,945 synthetic bus labels
(3,450 positives). Four outer and three inner archived storm-disjoint folds.
No newly generated original validation, calibration, test or Danas scores
according to the manifests.

## Artifact verification

All five manifest inventories and prior identity checked; all 48 threshold
fits, 48 refits/checkpoints, 96 outer-fold prediction runs and 24 pooled OOF
arrays verified. All four progress states recorded 720/720 completed
epochs (2,880 total); fit histories and same-initialization SHA256 and
parameter counts matched within each fit group. Recomputed inner OOF
thresholds, AP, aligned outer scores, all six report tables including
2,000 stratified paired whole-storm bootstrap draws. All 16 bank membership
records match archived fit/assessment snapshot IDs; landmark histories
and archived fit scaler regenerate the ideal landmark Gram whitening.
Rechecked numerical parity on archived landmark histories. Workstation
source uses fit-only maximin and scaler; full fit-feature arrays were not
provided in the review bundle, so selection and scaler fitting cannot be
independently regenerated here. No checkpoint inference rerun, independent
model retraining or physical QPU test. Local NumPy/sklearn versions differ
from workstation; archived memberships used. Plain STGNN reproduced all
three seed arrays from Phase 11B exactly (maximum score difference zero).

## Results

Three-seed means. Primary equal-outer-fold AP; pooled AP reported separately.
Other columns pooled; default decision .5 (not label cutoff .43).

| Model | Equal-fold AP | Pooled AP | AUROC | Acc | Precision | Recall | F1 | F2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | .71331 | .67323 | .92113 | .88037 | .62976 | .58097 | .60413 | .58996 |
| RBF | .73265 | .70779 | .92920 | .88640 | .64552 | .61546 | .63010 | .62122 |
| Separable | .71920 | .69667 | .92426 | .88699 | .64805 | .61652 | .63173 | .62248 |
| Interacting | .72003 | .69680 | .92449 | .88477 | .64033 | .61111 | .62515 | .61660 |

Quantum-minus-control paired differences (percentage points; exploratory
conditional 95% whole-storm bootstrap, not multiplicity-adjusted):

| Control | Equal-fold AP delta [CI] | Pooled AP delta [CI] | Pooled inner-selected F2 delta [CI] |
|---|---|---|---|
| Plain | +.671 [-.921,+1.851] | +2.357 [-.131,+4.863] | -1.301 [-2.402,-.484] |
| RBF | -1.262 [-2.796,+.838] | -1.099 [-3.164,+1.201] | -1.673 [-3.088,-.543] |
| Separable | +.082 [-1.550,+1.408] | +.013 [-1.312,+1.443] | -.617 [-1.560,+.115] |

All primary AP intervals include zero: no positive quantum-specific
improvement or proof of statistical equivalence. RBF has best equal-fold
and pooled AP and AUROC. The interacting model exceeds plain in 3 of 4
folds, RBF in 2 of 4 (one by .034 pp), separable in 1 of 4.
Interacting AP at fold 1=.83672, highest of four models on that fold;
fold 0 accuracy=.90091, not aggregate 90% accuracy.
The gap to matched RBF narrowed versus 11C quantum-selected anchor
(-2.666 to -1.262 pp; distinct architecture/anchor, not causal).
Quantum AUROC remains >90%; at its inner-only F2 threshold,
recall .90860, precision .45521, accuracy .81455, F1 .60646, F2 .75757.
RBF corresponding recall .93159 and F2 .77430. Threshold selection does
not improve discrimination. Default F2 quantum-minus-plain +.026637
CI [-.000093,.050963]; inner-threshold F2 is lower than plain and RBF.
No simultaneous 90% metrics achieved.

## Noise and resources

Ideal interacting equal-fold AP .72003, exact moderate .70897,
moderate 8192-shot .70892. Moderate channel vector (.005,.02,.005,.005,.02)
as defined by Phase 8B; 3 finite-shot replicates per seed.
Equal-fold AP changes -1.106 pp [-2.084,+.234] exact and -1.111 pp
[-2.108,+.234] finite-shot versus ideal. No claim of equivalence.
Pooled inner-threshold F2 drops from .75757 to .75025/.75070:
exact delta -.007320 CI [-.014426,-.000979], finite shot -.006866
CI [-.014015,-.000526]. Shot variability adds little relative to
the exact moderate noise change under this setting. Noise is simulated
sequential compute-uncompute survival, frozen ideal Gram and weights.
All four parity reports passed (<1e-15 max error); no real hardware.
351,120 logical assessment-landmark pairs; 2,876,375,040 logical
shots per seed/replicate if each pair directly sampled. 64 single- and
32 two-qubit logical operations per interacting compute-uncompute pair
before decomposition. Recorded noise CPU map time 18.11 s summed over
four folds. 304.44 s inner fits and 454.93 s refits summed across workers;
not end-to-end wall time or speedup. Four-qubit simulation is small
and classically tractable.

## Decision

Phase 11D is complete and the final approved architecture investigation
should conclude here. A conditional benefit of kernel augmentation vs
plain is suggestive, not confirmed; matched RBF remains stronger on
primary AP point estimates and zero-ZZ is almost as accurate. Explicit
whole-history fidelity integration, matched controls and controlled
noise sensitivity are valid methodological contributions. Do not frame
as proven quantum computational or predictive advantage. Retain all
classical controls, synthetic-label limitation, and the previously
exposed Phase 10 held-out/Danas results as separate original protocol
evidence. The revised Phase 11D architecture is development-only and
has not been confirmed on independent unseen data. Further confirmatory
testing requires newly acquired storm-disjoint input, actual outage
labels for operational validation, a frozen protocol, and human approval.
Recommend publication planning/consolidation rather than more tuning
for a desired metric.
