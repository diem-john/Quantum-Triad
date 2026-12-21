"""Train classical references on the approved training set; validation only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from scripts.prepare_phase2 import git_metadata, staged_directory, write_json
from src.classical_baselines import (ALL_MODELS, GRAPH_MODELS, TABULAR_MODELS,
                                    fit_tabular, read_approved_training_data,
                                    score_outputs, validate_baseline_config)
from src.phase2_data import sha256_file, FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def package_versions():
    versions = {}
    for name in ("numpy", "pandas", "scikit-learn", "joblib", "torch", "torch-geometric"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run(dataset, output, models, seed, device, threads, *, config_path=ROOT/"configs/phase3.baselines.json",
        approval_path=ROOT/"configs/approved_dataset.json"):
    """Produce immutable model artifacts and validation predictions/metrics only."""
    cfg = validate_baseline_config(json.loads(Path(config_path).read_text()))
    if seed not in cfg["seeds"]:
        raise ValueError(f"Seed must be declared in configuration: {cfg['seeds']}")
    if not models or len(set(models)) != len(models) or any(m not in ALL_MODELS for m in models):
        raise ValueError("Expected unique supported model choices.")
    if threads < 1 or device not in ("cpu","cuda"):
        raise ValueError("Invalid threads or device.")
    if device == "cuda" and any(m in TABULAR_MODELS for m in models):
        raise ValueError("Scikit-learn baselines use CPU; select graph models for a CUDA run.")
    if Path(output).exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}")
    git = git_metadata()
    if not git["commit"] or git["tracked_worktree_dirty"] is not False:
        raise ValueError("Production runs require a clean, committed code snapshot.")
    config_hash, approval_hash = sha256_file(config_path), sha256_file(approval_path)
    parts, edges, bus_ids, meta, physics = read_approved_training_data(dataset, approval_path)
    train, val = parts["train"], parts["validation"]
    start = perf_counter()
    graph_fit = None
    if any(m in GRAPH_MODELS for m in models):
        # Must be set before importing/initializing CUDA torch.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        from src.phase3_graph import fit_graph
        graph_fit = fit_graph
    print(f"Phase 3: approved dataset {meta['dataset_id']} | train={len(train.y)} val={len(val.y)} | seed={seed}", flush=True)
    results = []
    with staged_directory(output) as path:
        per_model = path/"models"
        per_model.mkdir()
        all_metrics, all_storms = [], []
        for model in models:
            print(f"Fitting {model} ({device})", flush=True)
            if model in GRAPH_MODELS:
                fitted = graph_fit(model, train, val, edges, cfg, seed, threads, device,
                    progress=lambda row: print(f"  epoch {row['epoch']:02}: val AP={row['validation_average_precision']:.5f}", flush=True))
            else:
                fitted = fit_tabular(model, train, val, cfg, physics, seed, threads)
            metrics, predictions, storm_metrics = score_outputs(model, fitted, val, bus_ids)
            folder = per_model/model
            folder.mkdir()
            kind = fitted["artifact_type"]
            if kind == "joblib":
                artifact_name = "model.joblib"
                joblib.dump(fitted["artifact"], folder/artifact_name, compress=3)
            elif kind == "torch_state_dict":
                import torch
                artifact_name = "model.pt"
                torch.save(fitted["artifact"], folder/artifact_name)
            else:
                artifact_name = "model.json"
                write_json(folder/artifact_name, fitted["artifact"])
            metrics.update({"seed": seed, "dataset_id": meta["dataset_id"],
                            "partition": "validation", "artifact": f"models/{model}/{artifact_name}",
                            "graph_runtime": fitted.get("graph_runtime")})
            results.append(metrics)
            write_json(folder/"validation_metrics.json", metrics)
            predictions.to_csv(folder/"validation_predictions.csv", index=False)
            if fitted["history"]:
                pd.DataFrame(fitted["history"]).to_csv(folder/"training_history.csv", index=False)
            for policy in ("default", "validation_selected"):
                all_metrics.append({"model":model,"seed":seed,"decision_policy":policy,"fit_seconds":metrics["fit_seconds"],
                                    "validation_inference_seconds":metrics["validation_inference_seconds"],**metrics[policy]})
            all_storms.extend({"seed":seed,**row} for row in storm_metrics)
            print(f"  validation AP={metrics['default']['AveragePrecision']:.5f}, "
                  f"default F1={metrics['default']['F1']:.5f}, "
                  f"validation-selected F2={metrics['validation_selected']['F2']:.5f}", flush=True)
        pd.DataFrame(all_metrics).to_csv(path/"validation_metrics.csv", index=False)
        pd.DataFrame(all_storms).to_csv(path/"validation_storm_metrics.csv", index=False)
        write_json(path/"baseline_config.json", cfg)
        if config_hash != sha256_file(config_path) or approval_hash != sha256_file(approval_path):
            raise RuntimeError("Configuration/approval changed during run.")
        # Dataset was verified before training; verify again before publishing.
        from scripts.prepare_phase2 import verify
        if verify(dataset)["dataset_id"] != meta["dataset_id"]:
            raise RuntimeError("Dataset identity changed during training.")
        if git_metadata() != git:
            raise RuntimeError("Code state changed during training.")
        ranked = sorted(results, key=lambda m: (-m["default"]["AveragePrecision"], m["model"]))
        summary = {
            "phase": 3, "status": "validation_only_not_final_evaluation",
            "dataset_id": meta["dataset_id"], "dataset_approval_sha256": approval_hash,
            "baseline_config_sha256": config_hash, "git": git,
            "created_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
            "platform": platform.platform(), "python": sys.version.split()[0], "packages": package_versions(),
            "requested_device": device, "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            "threads": threads, "models": list(models), "feature_names": list(FEATURE_NAMES),
            "feature_order": "snapshot,bus,time,feature; flattened time-major per bus for tabular; channels-before-time for STGNN",
            "train_snapshots": len(train.y), "train_storms": len(set(train.storm_id)),
            "train_bus_labels": train.y.size, "train_positive": int(train.y.sum()),
            "validation_snapshots": len(val.y), "validation_storms": len(set(val.storm_id)),
            "validation_bus_labels": val.y.size, "validation_positive": int(val.y.sum()),
            "integrity_verified_all_partitions": True, "model_fit_partitions": ["train"],
            "model_selection_partitions": ["validation"], "model_prediction_partitions": ["validation"],
            "heldout_model_predictions_generated": False,
            "primary_validation_metric": "average_precision",
            "validation_ranked_models": [m["model"] for m in ranked],
            "validation_threshold_selection": cfg["threshold_selection"],
            "validation_metrics_note": "Threshold-selected validation metrics are in-sample selection summaries, not test performance.",
            "probability_note": "Class-weighted classifier probabilities are not independently calibrated; SVC decision and persistence risk scores are not probabilities.",
            "elapsed_seconds": perf_counter()-start, "results": results,
            "file_sha256": {str(f.relative_to(path)): sha256_file(f) for f in sorted(path.rglob("*")) if f.is_file()}
        }
        write_json(path/"run_manifest.json", summary)
    print(json.dumps({"dataset_id": summary["dataset_id"], "seed": seed,
                      "validation_ranked_models": summary["validation_ranked_models"],
                      "heldout_model_predictions_generated": False,
                      "validation_metrics": [{"model": m["model"], "AP": m["default"]["AveragePrecision"],
                                              "F1_default": m["default"]["F1"],
                                              "F2_validation_selected": m["validation_selected"]["F2"]}
                                             for m in ranked]}, indent=2))
    print(f"Run: {output}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("artifacts/phase2/candidate-v3"))
    p.add_argument("--output-dir", type=Path, required=True)
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument("--profile", choices=["tabular","graph"])
    select.add_argument("--models", nargs="+", choices=ALL_MODELS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    models = args.models if args.models else (TABULAR_MODELS if args.profile=="tabular" else GRAPH_MODELS)
    try:
        run(args.dataset, args.output_dir, models, args.seed, args.device, args.threads)
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as exc:
        print(f"Phase 3 failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
