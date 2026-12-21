"""Check independent Phase 3 runs and summarize validation-only seed results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scripts.prepare_phase2 import staged_directory, write_json
from src.classical_baselines import ALL_MODELS, validate_baseline_config
from src.phase2_data import sha256_file

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("AveragePrecision","AUROC","Acc","Pre","Rec","F1","F2","BalancedAcc","Brier",
           "fit_seconds","validation_inference_seconds")


def aggregate(runs_root, output, *, approval_path=ROOT/"configs/approved_dataset.json",
              config_path=ROOT/"configs/phase3.baselines.json"):
    approval = json.loads(Path(approval_path).read_text())
    config = validate_baseline_config(json.loads(Path(config_path).read_text()))
    if approval.get("status") != "approved" or approval.get("gate") != 3:
        raise ValueError("Gate 3 approval is required.")
    expected = {(model, seed) for model in ALL_MODELS for seed in config["seeds"]}
    paths = sorted(Path(runs_root).glob("*/run_manifest.json"))
    if not paths:
        raise ValueError("No Phase 3 run manifests found.")
    observed = set()
    rows, provenance = [], []
    for path in paths:
        m = json.loads(path.read_text())
        if (m["dataset_id"] != approval["dataset_id"] or
            m["dataset_approval_sha256"] != sha256_file(approval_path) or
            m["baseline_config_sha256"] != sha256_file(config_path)):
            raise ValueError(f"Run does not match approved data/config: {path.parent.name}")
        if (m["phase"] != 3 or m["model_fit_partitions"] != ["train"] or
            m["model_selection_partitions"] != ["validation"] or
            m["model_prediction_partitions"] != ["validation"] or
            m["heldout_model_predictions_generated"] is not False):
            raise ValueError(f"Run violates partition protocol: {path.parent.name}")
        files = {str(p.relative_to(path.parent)) for p in path.parent.rglob("*")
                 if p.is_file() and p != path}
        if files != set(m["file_sha256"]):
            raise ValueError(f"Run file inventory mismatch: {path.parent.name}")
        for name, checksum in m["file_sha256"].items():
            if sha256_file(path.parent/name) != checksum:
                raise ValueError(f"Run file checksum mismatch: {path.parent.name}/{name}")
        if set(m["models"]) != {x["model"] for x in m["results"]}:
            raise ValueError("Run model inventory differs from recorded results.")
        for result in m["results"]:
            key = result["model"], m["seed"]
            if key not in expected or key in observed:
                raise ValueError(f"Unexpected or duplicate model/seed: {key}")
            if result["partition"] != "validation" or result["seed"] != m["seed"]:
                raise ValueError("Unexpected validation metadata.")
            actual = json.loads((path.parent/"models"/key[0]/"validation_metrics.json").read_text())
            if actual != result:
                raise ValueError("Model metric record differs from run manifest.")
            observed.add(key)
            for policy in ("default","validation_selected"):
                metric = result[policy]
                if metric["labels"] != m["validation_bus_labels"] or metric["positive_labels"] != m["validation_positive"]:
                    raise ValueError("Validation support differs across run records.")
                rows.append({"model":key[0],"seed":key[1],"policy":policy,
                             "device":m["requested_device"],"run":path.parent.name,
                             **{k:result[k] if k in ("fit_seconds","validation_inference_seconds") else metric[k] for k in METRICS},
                             "threshold":metric["threshold"]})
        provenance.append({"run":path.parent.name,"manifest_sha256":sha256_file(path),
                           "git_commit":m["git"]["commit"],"seed":m["seed"],"device":m["requested_device"],
                           "cuda_visible_devices":m["cuda_visible_devices"]})
    per_seed=pd.DataFrame(rows).sort_values(["model","policy","seed"])
    grouped=[]
    for (model,policy),part in per_seed.groupby(["model","policy"],sort=True):
        row={"model":model,"policy":policy,"n_seeds":len(part),
             "seeds":sorted(map(int,part.seed))}
        for k in METRICS:
            a=part[k].dropna().astype(float).to_numpy()
            row[k+"_mean"]=float(a.mean()) if len(a) else None
            row[k+"_std"]=float(a.std(ddof=1)) if len(a)>1 else None
        grouped.append(row)
    missing=sorted(expected-observed)
    summary={"dataset_id":approval["dataset_id"],"stage":"validation_only",
             "all_expected_model_seeds_complete":not missing,"expected_model_seed_runs":len(expected),
             "observed_model_seed_runs":len(observed),
             "missing_model_seeds":[{"model":m,"seed":s} for m,s in missing],
             "primary_metric":"AveragePrecision_mean", "seed_std_note":"Sample SD across repeated seeds, not confidence intervals across independent storms.",
             "runtime_note":"Descriptive timings; hardware/device and model workloads differ, not a quantum speed comparison.",
             "heldout_predictions_generated":False,"run_provenance":provenance,"validation_summary":grouped}
    with staged_directory(output) as root:
        per_seed.to_csv(root/"per_seed_validation_metrics.csv",index=False)
        pd.DataFrame(grouped).to_csv(root/"validation_summary.csv",index=False)
        write_json(root/"summary.json",summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root",type=Path,default=Path("artifacts/phase3"))
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--require-complete",action="store_true")
    args=p.parse_args()
    try:
        m=aggregate(args.runs_root,args.output_dir)
    except (ValueError,OSError,KeyError) as exc:
        print(f"Phase 3 summarization failed: {exc}",file=sys.stderr); return 1
    print(json.dumps({k:m[k] for k in ("dataset_id","all_expected_model_seeds_complete",
                    "observed_model_seed_runs","expected_model_seed_runs","missing_model_seeds")},indent=2))
    return 2 if args.require_complete and not m["all_expected_model_seeds_complete"] else 0


if __name__=="__main__":
    raise SystemExit(main())
