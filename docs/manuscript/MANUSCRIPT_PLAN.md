# BarbeQ — manuscript development plan

**2026-12-24 (Taipei)** | Phase 16 completed; experimental source frozen at
`1637f77dd450c3f910d3a3e7ea2dbcfd887ae729`. Researcher approved transition
from development to manuscript preparation. No new model training, threshold
changes, data changes, or new experiments are authorized by this handoff.

## 1. Scientific positioning

Working title (proposed, not final):

**BarbeQ: Topology-Conditioned Quantum Fidelity Kernels for Uncertainty-Aware
Spatiotemporal Learning and Distribution Grid Resilience**

Alternate shorter title: **Quantum Fidelity Kernel–Enhanced Spatiotemporal
Graph Learning for Typhoon-Exposed Distribution Networks**.

Target an IEEE Transactions-style journal manuscript; the specific venue,
page limit, final author list and template still require researcher approval.
The primary research question is whether a topology-conditioned quantum
fidelity kernel can meaningfully enhance graph learning under selected
conditions, not whether quantum computing universally outperforms classical
methods. The downstream QCP and CTQW demonstrate a multi-quantum resilience
workflow rather than independent proof of computational advantage.

### Contributions to develop

1. A causal, geographically mapped synthetic IEEE-33 typhoon-risk benchmark,
   with storm-disjoint partitions, a six-hour target horizon, fixed risk
   proxy and a documented source/label audit.
2. A graph-learning architecture with a four-qubit expectation-encoding
   Branch A and a four-qubit, topology-conditioned fidelity-kernel Branch B.
   Branch B is the actual inner-product kernel. Adaptive fusion of quantum
   fidelity and classical polynomial maps, fit-only landmarks and matched
   controls expose when kernel augmentation helps and when it does not.
3. A downstream fit-only four-qubit quantum measurement head, count-based
   conformal scores, finite-shot and noisy-readout tests, followed by a
   six-qubit CTQW that extracts topological contingency partitions.
4. A reproducible comparison campaign: storm-grouped nested assessments,
   matched model/seed pairs, classical/separable/zero controls, noise and
   shot conditions, explicit feasibility and independence limitations.

## 2. Provisional abstract

Typhoon exposure presents a spatiotemporally correlated risk to distribution
networks. This study proposes BarbeQ, a hybrid quantum–classical framework
that integrates topology-conditioned quantum fidelity kernels with a
spatiotemporal graph neural network, quantum-output conformal prediction
and continuous-time quantum walks. A synthetic IEEE-33 network mapped to
Chiayi is evaluated on a storm-disjoint benchmark of 137 historical storms,
with risk labels derived from a six-hour vulnerability proxy. Four-qubit
expectation features and an interacting fidelity kernel complement a
classical graph backbone through adaptive quantum–polynomial feature
fusion. On nested grouped development assessments, the adaptive hybrid
achieved an equal-fold average precision (AP) of 0.7662 compared with
0.7133 for the plain graph model; stronger matched kernel controls remained
competitive. In a separate, descriptive one-snapshot-per-storm assessment,
the shot-measured quantum conformal head increased F2 from 59.12% to
68.49% and pooled hazardous-bus label coverage from 44.96% to 68.60%
at 256 shots, while overall pooled coverage remained below the nominal
90% target. Six-qubit quantum walks reproduced 48 of 48 reference
topological contingency partitions using both exact simulated states and
finite-shot measurement. These findings indicate task-dependent benefits
of quantum feature and measurement integration, without establishing
general predictive or computational quantum advantage, physical QPU
performance, or electrical feasibility of the candidate islands.

Keywords: quantum fidelity kernel, spatiotemporal graph neural network,
quantum conformal prediction, continuous-time quantum walk, distribution
network resilience, typhoon, uncertainty quantification.

## 3. Proposed outline and drafting order

| Section | Purpose and required contents | Evidence |
|---|---|---|
| Abstract | Problem, framework, matched comparisons, QCP and CTQW outcomes, limits | Evidence register Tables 1–5 |
| I. Introduction | Typhoon risk and grid topology; deficit of uncertainty-aware graph approaches; precise research question and contributions | Benchmark and final design |
| II. Related Work | Physics-inspired hazard proxies; STGNNs; fidelity and classical kernels; QCP; CTQW/islanding; distinction between representational benefit and complexity advantage | Literature review to be performed and citations independently verified |
| III. Problem Formulation and Benchmark | Grid, causal history, target equation, feature bounds, storm-disjoint split, non-outage labels | Phase 2 candidate-v3 and source audit |
| IV. Proposed BarbeQ Methodology | A. Backbone and Branch A; B. topology-conditioned fidelity kernel and Nyström features; C. adaptive hybrid multi-kernel fusion; D. shot QCP; E. CTQW | Phase 14–16 source and configs |
| V. Experimental Protocol | Phase 3–10 sequence vs subsequent development; four outer / three inner folds; 25/50/75/100% storm availability; controls; shot/noise design; AP, AUROC, F1/F2, coverage and component agreement | Phases 2–16, evidence register |
| VI. Results and Discussion | A. Early baseline/failed ablations; B. original frozen holdout; C. fidelity-kernel ablation and matched controls; D. adaptive mixture and noise; E. QCP discrimination and coverage-efficiency tradeoff; F. CTQW and Danas | Tables and figures below |
| VII. Limitations and Future Work | Synthetic targets, prior test exposure, finite sample, multiplicity, simulator, no runtime advantage and no electrical island feasibility | Freeze manifest and study scopes |
| VIII. Conclusion | Conditional improvement; integrated workflow validated on simulator; no broad quantum-advantage claim | All verified evidence |

Write Section III and IV first to freeze notation and avoid describing legacy
CGWO/BO or simple weighted fusion as the final Phase 15 architecture. Next
write Section V and VI with tables sourced from the register. Write
Introduction, Related Work, Abstract and Conclusion after reviewing the
result interpretation. Related-work references are not yet compiled or
verified. No publication submission is performed.

## 4. Proposed figure and table inventory

| ID | Proposed figure | Source / constraint |
|---|---|---|
| F1 | End-to-end four-component BarbeQ architecture | Phase 15 fusion + Phase 16 head/walk; label CPU vs CUDA-Q distinctly |
| F2 | Synthetic Chiayi IEEE-33 network and storm history/forecast window | grid_geometry.py + Phase 2 config; not real utility map |
| F3 | Branch A expectation circuit and Branch B interacting fidelity circuit | phase5b_cudaq.py, phase14_kernel.py, phase16_cudaq.py; separate expectation and overlap |
| F4 | Matched-model AP vs available training storms (25,50,75,100%) | Phase 12–15 archived equal-fold AP; label development only |
| F5 | Paired AP forest plot vs plain, A-only, polynomial, RBF, separable and duplicate-slot controls | paired_equal_fold_AP.csv; include negative and zero-crossing intervals |
| F6 | Noise/shot profiles, AP change relative to frozen ideal | Phase 8/14/15; show simulated vs actual CUDA-Q measurement distinctions |
| F7 | QCP overall/positive/simultaneous coverage and set size | phase16_qcp_summary.csv; 90% reference line; show both calibration rules |
| F8 | Bus 6 / Buses 6,18,25 CTQW partitions and Danas risk policies | Phase 16 raw counts, components and fixed graph; distinguish failed singleton nodes |
| F9 (supplement) | Development trajectory and matched comparison inventory | Phase 3–15; no pooled cross-phase ranking across differing cohorts |

| ID | Table |
|---|---|
| T1 | Dataset split, sample and class counts, six-hour horizon, proxy definition |
| T2 | Matched architecture and kernel controls, parameter/search budget, qubits and landmarks |
| T3 | Main Phase 15 ideal AP and paired intervals, with full controls; Phase 14 B-only comparator |
| T4 | Simulated channel/shot conditions and actual CUDA-Q downstream configuration |
| T5 | QCP point metrics, both calibration rules, coverage and efficiency |
| T6 | CTQW exact and finite-shot component agreement and scenario-specific partitions |
| T7 (supplement) | Full Phase 12–15 development AP comparisons, including unsuccessful variants |

The final figure count is subject to venue space. Prioritize F1, F3, F5,
F7 and F8; place complete ablation grids and detailed resources in a
supplement when space is limited, not to suppress unfavorable results.

## 5. Writing milestones and human review

- [x] Close experiment campaign, pin immutable source/checkpoint/dataset identity.
- [x] Assemble preliminary abstract, paper structure, claims register, and
  machine-readable AP/QCP/CTQW evidence.
- [ ] Researcher confirms title, target venue, scope, and contribution framing.
- [ ] Draft full methods and experimental protocol with equations and circuit diagrams.
- [ ] Generate figures from frozen artifacts and reproduce tabulated values.
- [ ] Draft results/discussion and limitations, checking matched controls and
  prior assessment exposure. Review the full result inventory.
- [ ] Verify bibliography and related-work claims using primary sources.
- [ ] Assemble manuscript in the selected IEEE template, review author list,
  affiliations, acknowledgments and data/code availability.
- [ ] Researcher and supervisor review; revise and authorize submission.

No new independent confirmation exists for Phase 11–16. If the supervisor
requires a stronger predictive-advantage claim, it must be treated as a
new separately approved study with untouched storm data and prespecified
controls. Do not modify the original test set to manufacture confirmation.

## 6. Repository handoff

Read [evidence register](MANUSCRIPT_EVIDENCE.md) and
[freeze manifest](freeze_manifest.json). The CSV files in this directory
are derived reporting artifacts, not experimental inputs. Keep full
original run archives on the workstation; retain checksummed summary tables.
No code, configurations or model weights are changed in this manuscript
handoff. A full journal manuscript, related-work search, and production
figures are subsequent writing tasks, not claimed as completed here.
