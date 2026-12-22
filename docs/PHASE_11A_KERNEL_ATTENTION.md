# Phase 11A — Direct quantum fidelity in graph attention

Researcher approved Branch B integration following Phase 10 and requested
90%+ metrics if feasible. This is a new development experiment, not a
replacement of previously reported results. Keep the accepted original
Phase 10 branch and artifact immutable; its test and Danas outcomes are
already known and may not be treated as fresh confirmatory evidence.

## Technical change

Let x_i,t be the four original Phase 2 angles at node i and historical time
t. Use the selected four-qubit Branch B half-span RY and ring ZZ circuit
(coupling 0.25):

```
K_Q(j,i;t) = |<psi_B(x_i,t)|psi_B(x_j,t)>|^2
e_ij^h = LeakyReLU(a_dst^h W^h h_i + a_src^h W^h h_j)
alpha_ij^h = softmax over j in N(i) of
              e_ij^h + lambda log(epsilon + (1-epsilon) K_Q(j,i;t))
```

lambda=1 and epsilon=0.001, fixed before assessment. This is a multiplicative
similarity prior on unnormalized attention (equivalent to adding a logarithmic
bias), not a change in electrical connectivity. Compute similarity only for
existing directed physical lines: 32 undirected fixed lines, 64 directed links
and 33 deterministic self loops. Every self-loop prior is 1, including noisy
evaluation; there is no self-loop quantum circuit in the logical budget.
All four models use the SAME 4 original input channels, trainable parameters,
masked multihead additive attention, temporal convolution, BiLSTM, temporal
attention and classifier. Dense 33x33 masked aggregation is used for
simplicity and consistency across the four models. No trainable quantum
parameters, no Branch A in this controlled experiment, no landmark feature
concatenation. This is a new graph architecture and must not be represented as
the old Phase 5C/10 checkpoints.

Matched controls:

| Condition | Fixed edge similarity |
|---|---|
| plain_attention | K=1 -> ordinary additive graph attention |
| rbf_attention | exp(-gamma squared standardized distance), gamma 1/32; fit scaler on fit-fold only |
| separable_attention | exact zero-ZZ fidelity product of squared cosines |
| quantum_kernel_attention | interacting explicit Branch B fidelity |

No additional edges, capacity, trainable bias or optimization budget for the
quantum condition. Higher similarity increases relative neighbor attention at
fixed learned logits; this does not prove physical failure propagation.
No claim of quantum advantage from use of a quantum kernel alone.

In ideal conditions, the quantum fidelity is a PSD kernel on state density
features. Noisy forward/inverse compute-uncompute survival is directed and
need not be a symmetric PSD Gram kernel; it is used as an edge affinity.
Numerical cache parity compares the new edge contraction against full paired
circuit simulation for ideal and moderate logical-gate channels. This
reuses Phase 8B's validated CPU density simulator rather than claiming
physical QPU simulation on GPU. Independent shots per edge occurrence and
replicate, 8,192 shots, seed domain 11001; once per directed edge/time/snapshot.
No re-training on noisy conditions in this phase.

## Scope and fixed development protocol

Only the original TRAIN partition (82 storms, 665 snapshots, 21,945
bus-level synthetic risk labels, 3,450 positive), grouped into the exact
original 4 Phase 5B/5D training folds. Integrity verification reads/checks
all dataset file hashes and validates structural metadata; no assessment
or model inference on original validation, calibration, test or Danas.
Training-fold assessment is used solely for exploratory development.
No early stopping on the fold being scored: 30 fixed epochs; fit-fold
weighted BCE, train-fold StandardScaler, seed 42/43/44, batch 32, Adam
lr=0.001, weight decay 0.0001, dropout 0.2, conv width 16, 2 heads,
BiLSTM hidden width 32. Frozen probability threshold 0.5 (not the synthetic
risk-label threshold 0.43). Same seed initializes each matched model and
shuffles its batches. Deterministic algorithms warn-only on CUDA as in the
existing project. Each OOF observation is scored exclusively by the model
fit on other storms. Report sole primary AP, secondary F2, AUROC, F1,
accuracy, recall, precision, specificity, balanced accuracy, Brier.

4 models x 4 folds x 3 seeds = 48 fits. Quantum model only receives
moderate exact and three independent moderate 8192-shot evaluations, with
the frozen fold checkpoint; 96 total fold prediction runs, 24 combined
OOF arrays. Per-fold and pooled OOF metrics, seed means/SD, shot replicate
metrics averaged within seed. AP over concatenated fold probabilities is
descriptive; equal-fold means also reported. 2,000 common whole-storm
bootstrap draws for 3 ideal quantum-vs-control AP/F2 comparisons and
2 noise-vs-ideal within-quantum contrasts (10 rows). These intervals are
exploratory, conditional on fixed fit folds/seeds, not independent external
test evidence. No threshold or model selection and no claim that 90%+
performance is guaranteed.

## Workstation commands

Create/switch the new branch without deleting artifacts in the prior branch.
Use the same `barbeq_final` environment as Phase 10. CPU computes all edge
affinities; three RTX 2080 Ti GPUs train the matched graph models separately.

```bash
cd ~/projects/Quantum-Triad
git fetch origin refs/heads/feature/barbeq-quantum-kernel-attention:refs/remotes/origin/feature/barbeq-quantum-kernel-attention
git switch -c feature/barbeq-quantum-kernel-attention --track origin/feature/barbeq-quantum-kernel-attention
conda activate barbeq_final
git status --short
python -m pytest tests/test_phase11a_kernel_attention.py -v -rs

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11a cache \
    --dataset artifacts/phase2/candidate-v3 \
    --phase10 artifacts/phase10/summary-v1 \
    --threads 2 --output-dir artifacts/phase11a/cache-v1

python -m scripts.launch_phase11a \
    --dataset artifacts/phase2/candidate-v3 \
    --phase10 artifacts/phase10/summary-v1 \
    --cache artifacts/phase11a/cache-v1 \
    --gpus 0 1 2 --threads 2 \
    --output-root artifacts/phase11a/runs-v1
```

The explicit refspec handles repositories cloned with --single-branch.
If the local branch already exists, switch to it instead of creating again.

Require all worker exit codes zero. Never overwrite existing artifacts.
Inspect the log in runs-v1/logs if failure occurs.

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11a summarize \
    --dataset artifacts/phase2/candidate-v3 \
    --phase10 artifacts/phase10/summary-v1 \
    --cache artifacts/phase11a/cache-v1 \
    --runs-root artifacts/phase11a/runs-v1 --output-dir artifacts/phase11a/summary-v1

CUDA_VISIBLE_DEVICES="" python -m scripts.run_phase11a verify \
    --dataset artifacts/phase2/candidate-v3 \
    --phase10 artifacts/phase10/summary-v1 \
    --run artifacts/phase11a/summary-v1

tar -czf artifacts/phase11a/phase11a-review-v1.tar.gz \
    -C artifacts/phase11a summary-v1 cache-v1 runs-v1
```

Keep the original calibration, test, and Danas evidence unchanged. No new
Phase 10 inference. Archive the OOF scores, matched fit checkpoints and
manifests for review.

## Optimization plan after human review (not authorized to run yet)

Phase 11B: if 11A confirms that the kernel influences performance but remains
below the desired target, run prespecified nested **training-only** grouped
hyperparameter optimization with equal search budgets for plain, RBF,
separable, and quantum models (kernel strength, circuit geometry, dropout,
hidden size, and class weighting). Distinguish AP/F1/F2 improvement from high
accuracy caused by class imbalance. Maintain predeclared primary AP and
secondary F2, not a target based on selective reporting. Consider Nyström
normalization and controlled quantum/classical multiple-kernel attention as
separate comparisons rather than silently changing Phase 11A. A 90%+ AUROC
goal is plausible based on the previous investigation; 90%+ AP, F1 and
balanced accuracy are not guaranteed. Review all results before choosing a
frozen model. Any independent confirmatory evaluation needs newly collected
and storm-disjoint data that were never inspected during development, and a
separate conformal calibration split, approved by the researcher. Phase 10
test/Danas must not be repeatedly used to optimize or assess new variants.
