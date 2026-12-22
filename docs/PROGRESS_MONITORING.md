# Live progress reporting for workstation experiments

Phase 11B results are already accepted; do not rerun them just to see
a progress bar. This tooling changes only the launcher/display and
dependency list, not the fit, kernel, split, scoring or result schema.

`tqdm==4.67.1` is explicitly declared in requirements-core.txt. If missing:
```bash
conda activate barbeq_final
python -m pip install tqdm==4.67.1
```

The Phase 11B launcher now uses one aggregate terminal progress bar
automatically and gives per-fold completed/total counts and current
model/trial. The denominator is 624 actual model fits (156 per outer
fold). A completed tuning trial advances three fits, a completed refit
advances one. Logs are still written separately. The estimate is based
on observed work throughput; it will fluctuate across workloads and
when fewer GPUs are running, and may be absent before the first fit
completes. It is not a guaranteed ETA or an epoch progress meter.
The bar counts fits; audit, quantum map preparation, noise replay and
summary overhead are not additional fits. Wait for worker exit codes
even if the bar reaches 100%. Use `--no-progress` for noninteractive
jobs if needed. Missing or failed workers are not marked complete.

To watch existing logs in a separate terminal without altering the run:
```bash
python -m scripts.monitor_progress \
    --phase11b-root artifacts/phase11b/runs-v1
```
For the already finished run, append `--once` to view a snapshot;
it should show 624/624, not a new run.

Future GPU or noise workers should use `src.progress.ProgressReporter`
to write one atomic JSON progress state per worker, outside the scientific
staging directory; increment by actual completed work (epochs, circuits,
shots batches, etc.), with a fixed known denominator. For example:
```python
from src.progress import ProgressReporter
progress = ProgressReporter("artifacts/next/progress/gpu0.json", 300, "training")
for epoch in range(300):
    # train_one_epoch(...)
    progress.update(1, f"training epoch {epoch+1}")
progress.set_stage("done")
```
Attach the read-only single-terminal monitor:
```bash
python -m scripts.monitor_progress \
    --state-dir artifacts/next/progress \
    --workers gpu0:300 gpu1:300 gpu2:300 --unit epoch
```
Use actual workload counts, not a fabricated ETA. Report errors as
stage `failed`; progress status is operational, never evidence of
scientific completion. Final manifests and verification remain required.
