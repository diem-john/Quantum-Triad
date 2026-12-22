# Phase 11B accepted artifact review (development only)

Researcher supplied phase11b-review-v1.tar.gz. Summary manifest SHA256:
`27bdf03811854f124318b0c43b11c408668305cb5ea22546d9958eaba3a70f4e`.
Source commit `31eda951b3f463d53e0a8a3d1852257130296bfe` was clean.
All five inventories (four workers and the summary), 576 inner-fit
records, 48 refits/checkpoints, 96 outer prediction runs, 24 aligned OOF
arrays, frozen selection/threshold evidence and all seven result tables
(including 2,000 whole-storm bootstrap draws) independently replayed.
Archived inner split memberships were checked for exact outer-fit coverage,
storm disjointness, and both classes. Local regenerated inner storm
memberships differed using scikit-learn 1.8.0 / NumPy 2.3.5 rather than
workstation 1.7.2 / 2.2.6; replay was based on archived IDs, not a claim to
reproduce the splitter under different versions. No independent training
rerun or real QPU test. Original validation/calibration/test/Danas not
used for prediction in this experiment.

## Development results

Three-seed means; pooled probabilities across outer folds.
Default probability threshold .5 (all labels still defined by .43).

| Model | AP | AUROC | Accuracy | Precision | Recall | F2 |
|---|---:|---:|---:|---:|---:|---:|
| Plain | .67323 | .92113 | .88037 | .62976 | .58097 | .58996 |
| RBF | .68164 | .92063 | .87534 | .59739 | .63826 | .62934 |
| Separable B | .68470 | .92286 | .87261 | .58762 | .63913 | .62764 |
| Interacting B | .69170 | .92331 | .88210 | .63337 | .59121 | .59904 |

Pooled AP paired quantum-minus-control deltas (exploratory 95% whole-storm
intervals): plain +.01847 [-.02921,.07906]; RBF +.01007
[-.03650,.06146]; separable +.00701 [-.03833,.06521].
All contain zero. Equal-fold-mean AP ranks separable .73037 first, then
RBF .71471, plain .71331, quantum .70708. Quantum beat plain on only
one of four outer folds and separable on none. Pooled interfold score
ordering can reflect different calibration / selected class weights.
Do not call the pooled ranking a general superiority claim. Tuned
capacity also differs across models/folds (21,970,67,666,232,786).

Compared with 11A quantum pooled AP .70951, AUROC .92941, accuracy
.83440, precision .48553, recall .89459, F2 .76558: tuned quantum
accuracy and precision improved but AP, AUROC and recall decreased.
At fold-specific frozen inner-F2 thresholds 11B quantum recall .91816,
F2 .76649, accuracy .81877, precision .46215, F1 .61455. Thus the
default operating point trades substantial recall for precision,
not uniformly improved performance. Equal-fold quantum AP moved from
.69949 in 11A to .70708. Thresholds are never selected on outer labels.

All four selected interacting maps use positive spatial and temporal
strengths: spatial 20,50,50,20; temporal 50,5,20,20; coupling
1.50,1.50,1.50,.25; depths 2,1,2,2. Weighted by outer snapshots,
ideal nonself spatial mean .88010 vs .99081 in 11A, ideal nonself
temporal mean .75630. Kernel contrast demonstrably increased; no proof
of causal entanglement benefit or better discrimination. Moderate noise:
pooled AP .69205 exact and .69141 with 8192 shots, vs ideal .69170.
F2 .59335 and .59401 vs .59904; default F2 differences have intervals
below zero, despite small magnitude. Logical pair count 345,800
including measured diagonals, ~2.833 billion shots per seed replicate
if all pairs sampled directly, no QPU execution. Mean training time
~6.54 s/inner fit and ~9.90 s/refit; time excludes map and other
overhead. Total measured fit time ~4,241 s summed across workers.

## Recommendation pending approval

Do not tune to a 90% threshold or reuse Phase 10 test. Freeze 11B
and run a controlled capacity-matched follow-up: paired same-config
quantum/separable/RBF/plain controls, quantum spatial-only and
temporal-only ablations, and a separable-selected matched anchor to
guard against a quantum-selected architecture bias. Same grouped
folds and seeds, no search on outer scores. Report equal-fold AP and
pooled AP with storm-level paired uncertainty, F2 under both policies
and noise sensitivity. This is conditional development evidence;
new storm-disjoint data are needed for confirmation. Noise-aware
training can follow if ablation evidence justifies it.
