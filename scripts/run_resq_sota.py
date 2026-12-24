"""Train literature-inspired SOTA adaptations on approved Phase 2 train/validation only."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

import pandas as pd

from scripts.prepare_phase2 import git_metadata, staged_directory, verify, write_json
from src.classical_baselines import read_approved_training_data, score_outputs
from src.grid_geometry import bus_geometry
from src.phase2_data import FEATURE_NAMES, sha256_file

ROOT = Path(__file__).resolve().parents[1]


def run(dataset, output, seed, device, threads, models=None,
        config_path=ROOT/"configs/resq.sota.json",
        approval_path=ROOT/"configs/approved_dataset.json"):
    if Path(output).exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {output}")
    git = git_metadata()
    if not git["commit"] or git["tracked_worktree_dirty"] is not False:
        raise ValueError("Production runs require clean committed code.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from src.sota_models import MODEL_IDS, DOIS
    from src.sota_training import fit_sota, validate_config
    cfg = validate_config(json.loads(Path(config_path).read_text()))
    models = list(MODEL_IDS if models is None else models)
    if not models or len(set(models)) != len(models) or not set(models)<=set(MODEL_IDS):
        raise ValueError("Select unique supported SOTA models.")
    if seed not in cfg["seeds"]:
        raise ValueError("Seed must be declared in config.")
    config_hash, approval_hash = sha256_file(config_path), sha256_file(approval_path)
    parts, edges, buses, meta, _ = read_approved_training_data(dataset, approval_path)
    train, val = parts["train"], parts["validation"]
    coords, _ = bus_geometry()
    coordinates = [coords[int(b)] for b in buses]
    with staged_directory(output) as root:
        metrics_rows, storm_rows, results = [], [], []
        for name in models:
            print(f"Fitting {name} on {device} seed={seed}", flush=True)
            fitted = fit_sota(name, train, val, edges, coordinates, cfg, seed, threads, device,
                progress=lambda row: print(f"epoch {row['epoch']}: val AP={row['validation_average_precision']:.5f}", flush=True))
            metrics, preds, storms = score_outputs(name, fitted, val, buses)
            folder = root/"models"/name
            folder.mkdir(parents=True)
            artifact = fitted["artifact"]
            torch.save(artifact, folder/"model.pt")
            pd.DataFrame(fitted["history"]).to_csv(folder/"training_history.csv", index=False)
            if "cgan" in artifact:
                pd.DataFrame(artifact["cgan"]["history"]).to_csv(folder/"gan_history.csv", index=False)
            preds.to_csv(folder/"validation_predictions.csv", index=False)
            metrics.update(seed=seed, dataset_id=meta["dataset_id"], partition="validation",
                           doi=DOIS[name], graph_runtime=fitted["graph_runtime"],
                           artifact=f"models/{name}/model.pt", reproduction_status="dataset_adaptation")
            write_json(folder/"validation_metrics.json", metrics)
            results.append(metrics)
            for policy in ("default", "validation_selected"):
                metrics_rows.append({"model": name, "seed": seed, "decision_policy": policy,
                                     "fit_seconds": metrics["fit_seconds"],
                                     "validation_inference_seconds": metrics["validation_inference_seconds"],
                                     **metrics[policy]})
            storm_rows.extend({"seed": seed, **row} for row in storms)
        pd.DataFrame(metrics_rows).to_csv(root/"validation_metrics.csv", index=False)
        pd.DataFrame(storm_rows).to_csv(root/"validation_storm_metrics.csv", index=False)
        write_json(root/"sota_config.json", cfg)
        if (config_hash != sha256_file(config_path) or approval_hash != sha256_file(approval_path) or
            verify(dataset)["dataset_id"] != meta["dataset_id"] or git_metadata() != git):
            raise RuntimeError("Configuration, approval, dataset or code changed during training.")
        manifest = {"status": "validation_only_not_final_evaluation", "dataset_id": meta["dataset_id"],
                    "dataset_approval_sha256": approval_hash, "sota_config_sha256": config_hash,
                    "git": git, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "seed": seed, "models": models, "device": device, "threads": threads,
                    "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
                    "feature_names": list(FEATURE_NAMES), "model_fit_partitions": ["train"],
                    "model_selection_partitions": ["validation"], "model_prediction_partitions": ["validation"],
                    "heldout_model_predictions_generated": False, "train_storms": len(set(train.storm_id)),
                    "train_snapshots": len(train.y), "train_positive": int(train.y.sum()),
                    "validation_storms": len(set(val.storm_id)), "validation_snapshots": len(val.y),
                    "validation_positive": int(val.y.sum()), "primary_validation_metric": "average_precision",
                    "results": results, "file_sha256": {str(p.relative_to(root)): sha256_file(p)
                                                        for p in sorted(root.rglob("*")) if p.is_file()}}
        write_json(root/"run_manifest.json", manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("artifacts/phase2/candidate-v3"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--models", nargs="+", choices=["zhang_gcn_cgan_gat", "hu_ep_chebnet_adapted", "xu_r2g_stgeonet_adapted"])
    a = p.parse_args()
    try:
        run(a.dataset, a.output_dir, a.seed, a.device, a.threads, a.models)
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as exc:
        print(f"SOTA run failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
