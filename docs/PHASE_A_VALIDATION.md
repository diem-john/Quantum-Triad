# Phase A scientific integrity audit
Base: weighted-feature-fusion (6d7ae81d). Re-run all experiments; historical metrics are not directly comparable.

- Label-independent sampling reserves one random snapshot per storm then fills uniformly; freeze four complete-storm partitions before CGWO. Class-aware partition allocation still uses labels to balance splits; sampled observations are not a census.
- CGWO uses train-only fitting and validation-only scoring; mask applied on feature axis, logistic seed 0.731, fixed RNG. Exact validation reference enumerates 11 subsets for four features with minimum two. No optimization advantage assumed.
- Seed synthetic label noise and model initialization; invalidate downstream state on new data, feature locking, retraining or calibration.
- Exact conformal order statistic, bounded fallback, raw stream for both calibration and prediction. No implicit calibration fallback. Empirical coverage before operational empty-set expansion, per-storm coverage and set sizes exported. Dependence prevents a blanket guarantee.
- Binary metrics use failure class and one confusion matrix, with TP/TN/FP/FN exported.

Run:
    python -m pytest tests/test_validation_audit.py -v
    python -m py_compile main.py src/qcp.py src/validation_audit.py
    python -m pytest tests/ -v
    streamlit run main.py

Start a fresh session. Extract, CGWO, lock, optional BO, train, calibrate, infer. Export artifacts/metrics before overwriting. Use identical frozen split for matched architectures. Keep the test partition for final comparisons.

Remaining: validate chronological source ordering and synthetic labels; check QKN feature truncation when qubits < input features; BO tunes A-only proxy; no fitted temperature scaling confirmed; legacy ablation is not certified; CTQW classical comparison, electrical feasibility, storm-level conformal design and CUDA-Q fidelity migration are pending.

## CTQW connectivity cross-check
Phase 6 now compares the reported CTQW partition with exact NetworkX connected components for the selected snapshot and exports component counts, validity, exact-match status and observed execution times to artifacts/metrics/ctqw_connectivity_audit.csv. This is a topological check only, not a full timing benchmark or electrical feasibility test. Run multiple representative contingencies before drawing conclusions.
