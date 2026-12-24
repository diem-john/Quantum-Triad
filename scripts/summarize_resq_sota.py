"""Aggregate checksummed validation-only RESQ SOTA runs across paired seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.prepare_phase2 import staged_directory, write_json
from src.phase2_data import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def aggregate(runs_root, output, config_path=ROOT/"configs/resq.sota.json",
              approval_path=ROOT/"configs/approved_dataset.json", require_complete=True):
    cfg = json.loads(Path(config_path).read_text())
    approval = json.loads(Path(approval_path).read_text())
    expected = {(m, s) for m in cfg["models"] for s in cfg["seeds"]}
    seen, frames, commits = set(), [], set()
    for path in sorted(Path(runs_root).rglob("run_manifest.json")):
        meta = json.loads(path.read_text())
        if meta.get("status") != "validation_only_not_final_evaluation" or meta.get("sota_config_sha256") is None:
            continue
        if (meta["dataset_id"] != approval["dataset_id"] or
            meta["dataset_approval_sha256"] != sha256_file(approval_path) or
            meta["sota_config_sha256"] != sha256_file(config_path) or
            meta["model_fit_partitions"] != ["train"] or
            meta["model_selection_partitions"] != ["validation"] or
            meta["model_prediction_partitions"] != ["validation"] or meta["heldout_model_predictions_generated"]):
            raise ValueError(f"Run protocol/identity mismatch: {path}")
        if not meta["git"]["commit"] or meta["git"]["tracked_worktree_dirty"] is not False:
            raise ValueError(f"Uncommitted run: {path}")
        commits.add(meta["git"]["commit"])
        files = meta["file_sha256"]
        if "validation_metrics.csv" not in files:
            raise ValueError(f"Missing metric inventory: {path}")
        observed = {str(f.relative_to(path.parent)) for f in path.parent.rglob("*")
                    if f.is_file() and f != path}
        if set(files) != observed:
            raise ValueError(f"File inventory mismatch: {path}")
        for file, digest in files.items():
            target = path.parent/file
            if not target.resolve().is_relative_to(path.parent.resolve()) or sha256_file(target) != digest:
                raise ValueError(f"Checksum mismatch: {target}")
        frame = pd.read_csv(path.parent/"validation_metrics.csv")
        keys = set(zip(frame.model, frame.seed))
        policies = frame.groupby(["model", "seed"]).decision_policy.agg(list)
        if (keys != {(m, meta["seed"]) for m in meta["models"]} or not keys <= expected or
            any(sorted(p) != ["default", "validation_selected"] for p in policies) or seen & keys):
            raise ValueError(f"Unexpected, incomplete, or duplicate model/seed: {path}")
        seen |= keys
        frames.append(frame)
    if not frames:
        raise ValueError("No valid SOTA run manifests.")
    if len(commits) != 1:
        raise ValueError("Mixed code commits; evaluate all seeds on the same commit.")
    missing = sorted(expected-seen)
    if require_complete and missing:
        raise ValueError(f"Missing declared model/seed combinations: {missing}")
    combined = pd.concat(frames, ignore_index=True)
    columns = ["AveragePrecision", "AUROC", "Acc", "Pre", "Rec", "F1", "F2",
               "BalancedAcc", "Specificity", "Brier", "fit_seconds", "validation_inference_seconds"]
    if not set(columns) <= set(combined):
        raise ValueError("Missing metric columns.")
    groups = combined.groupby(["model", "decision_policy"])
    summary = groups[columns].agg(["mean", "std"])
    summary.columns = [f"{x}_{y}" for x, y in summary.columns]
    summary["n_seeds"] = groups.size()
    summary = summary.reset_index()
    report = {"dataset_id": approval["dataset_id"], "status": "validation_only_not_final_evaluation",
              "observed_model_seed_runs": len(seen), "expected": len(expected), "missing": missing,
              "complete": not missing, "code_commit": next(iter(commits)),
              "note": "Seed sample SD describes run variability, not independent-storm confidence. No held-out evaluation."}
    with staged_directory(output) as root:
        combined.to_csv(root/"per_seed_validation_metrics.csv", index=False)
        summary.to_csv(root/"validation_summary.csv", index=False)
        write_json(root/"summary.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--allow-incomplete", action="store_true")
    a = p.parse_args()
    print(json.dumps(aggregate(a.runs_root, a.output_dir, require_complete=not a.allow_incomplete), indent=2))


if __name__ == "__main__":
    main()
