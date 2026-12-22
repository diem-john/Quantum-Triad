# Phase 11C artifact review — frozen matched-capacity ablation

Researcher supplied phase11c-review-v1.tar.gz. Summary manifest SHA256
`53d3c6f69b0fdcdd176dc4bfd46e85c6931f1d7a831d13045b274372b7b47322`.
The clean scientific source commit was
`4fc56e3268f73bfbb116ded0f1f739e0b7588188`.
Original dataset, 82 training storms, 665 snapshots, 21,945 synthetic
bus labels (3,450 positives), cutoff .43, same four outer folds and
archived Phase 11B inner folds. Original validation/calibration/test/Danas
predictions were not generated according to manifests. No new search.

Verified all five artifact inventories, source/approval/prior provenance,
archived inner-fold memberships, thresholds and frozen configurations,
96 inner fits + 96 refits, 96 checkpoint files, 5,760 completed epochs
(progress state 1,440/1,440 in each fold), 192 outer prediction runs, 48
pooled score arrays and matched trainable parameter count + initial-state
hash at each anchor, inner fold and seed. Full quantum-selected Q and
separable-selected separable ideal predictions reproduce Phase 11B
exactly (all 24 fold-seed replay rows have zero maximum absolute score
difference). All seven result tables independently recomputed, including 2,000
stratified whole-storm bootstrap draws and exact Phase 11B replay.
Archived scores replayed; no independent retraining or
physical QPU execution. Local numerical package versions differ from
workstation; use archived memberships rather than regenerating them.

## Main results

Three-seed means, ideal. Primary AP is equal-weighted outer-fold AP;
pooled AP is secondary. Other columns pooled across outer folds.
F2 default uses probability .5. F2 inner uses only inner-OOF threshold
selection, not external calibration.

| Model | Equal-fold AP | Pooled AP | AUROC | Accuracy | Precision | Recall | F2 default | F2 inner |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q-anchor classical RBF | .73374 | .71592 | .93163 | .88934 | .66075 | .60986 | .61925 | .77617 |
| Q-anchor plain | .71655 | .70134 | .92758 | .88854 | .65582 | .61266 | .62073 | .76402 |
| Q-anchor separable | .71079 | .70115 | .92667 | .88559 | .64266 | .61304 | .61867 | .76650 |
| Q-anchor interacting full | .70708 | .69170 | .92331 | .88210 | .63337 | .59121 | .59904 | .76649 |
| Q-anchor interacting spatial | .71422 | .69368 | .92603 | .88681 | .65087 | .60406 | .61280 | .76833 |
| Q-anchor interacting temporal | .70933 | .69550 | .92533 | .88300 | .63581 | .59710 | .60436 | .76655 |
| S-anchor separable | .73037 | .68470 | .92286 | .87261 | .58762 | .63913 | .62764 | .77988 |
| S-anchor interacting full | .72750 | .67740 | .92105 | .87100 | .58305 | .63111 | .62056 | .78207 |

No positive interaction-specific AP benefit at either frozen anchor.
Primary matched quantum-minus-control equal-fold AP changes (percentage
points; conditional exploratory 95% stratified whole-storm bootstrap,
2,000 draws):

| Reference | Delta AP (pp) | 95% interval (pp) |
|---|---:|---:|
| Q-anchor separable | -0.371 | [-1.362, +0.319] |
| Q-anchor RBF | -2.666 | [-4.298, -0.929] |
| Q-anchor plain | -0.948 | [-3.258, +1.086] |
| Q-anchor spatial-only | -0.715 | [-2.913, +1.295] |
| Q-anchor temporal-only | -0.225 | [-0.622, +0.094] |
| S-anchor separable | -0.288 | [-0.855, -0.034] |

RBF outperforms full quantum model under the quantum-selected settings
on both primary and pooled AP, with intervals below zero. S-anchor
interaction is slightly worse than separable on AP; Q-anchor
interaction interval includes zero. Interacting spatial and temporal
only each have slightly higher point AP than full interaction; neither
improvement establishes superiority. CIs are exploratory, conditional,
not multiple-comparison-adjusted or independent test results.
The RBF bandwidth is fixed 1/32 and shared matched graph settings.
Capacity matching holds **within** each anchor, not across the two.

Best pooled default accuracy .88934 and precision .66075 are RBF.
Its recall .92850 using inner F2 setting comes with accuracy .82326
and precision .46900 (not simultaneous 90% metrics). Q-anchor quantum
AUROC .92331, inner recall .91816, inner F2 .76649. S-anchor interacting
inner F2 .78207 (pooled), +.00219 against matched separable with
interval [-.002525,.007178], equal-fold AP lower. No predictive or
computational quantum advantage established. Do not omit RBF results.

## Frozen noise replay

Both full interacting anchors passed ideal and moderate channel parity.
Q-anchor ideal equal-fold AP .70708, moderate exact .70856, moderate
8192-shot .70789; S-anchor .72750, .72791, .72785. The noise AP changes
have intervals including zero; small default-threshold F2 degradation
at both anchors has intervals below zero. Noise was simulated, not
hardware-measured, with frozen model weights. Inner-selected thresholds
remain frozen. Logical pair count 345,800 per anchor including measured
diagonals, 2,832,793,600 logical shots per anchor/seed/replicate if
all pairs directly sampled. Not QPU wall time or a speedup claim.
Training recorded 581.9 s across 96 inner fits and 883.4 s across 96
refits summed across workers (includes epoch progress write overhead).
Separate noise-map totals ~41.8 and ~30.5 s for the two anchors.

## Next gate recommendation (await researcher approval)

Do not continue tuning the same spatial/temporal affinity architecture
to chase 90% or reuse Phase 10 test/Danas. RBF is the strongest matched
reference. A principled bounded optional experiment is a whole-history
fidelity representation: encode the complete four-step observed hazard
sequence, rather than separate local-neighbor or time-to-last affinities,
and compare a residual landmark/Nystrom kernel representation alongside
the same classical STGNN backbone to matched RBF and zero-ZZ controls.
This investigates whether Branch B can encode storm trajectories more
discriminatively, not whether more search can find a favorable score.
Use fit-only landmarks and preprocessing, equal budgets, frozen labels,
paired comparisons and simulated noise. Before claiming generalization,
obtain truly new storm-disjoint data and freeze calibration and protocol.
If no meaningful advantage emerges, report negative finding and stability
rather than omit the stronger classical reference. Independent
confirmation and actual fault-label validation remain open.
