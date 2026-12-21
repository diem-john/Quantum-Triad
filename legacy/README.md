# Historical code and artifacts — not for scientific runs

The original ablation application and original Streamlit application are preserved
here unchanged from the Phase 0 baseline. The ablation application contained
random-data fallback and fixed optimization results. It is not a valid runner.
The former processed CSV and trained model are preserved in data/legacy/;
the CSV is only an exploratory smoke fixture (no event IDs), and the checkpoint
must not be loaded as a final model. Raw historical input CSVs remain unchanged.

Use main.py for the maintained application (after Phase 2 data preparation) and
the experiments/ modules for explicitly scoped row-wise smoke/benchmark runs.
