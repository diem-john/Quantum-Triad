"""Phase 4: prepare exact ideal quantum caches and train five paired GNNs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.prepare_phase2 import git_metadata, staged_directory, write_json
from scripts.summarize_phase3 import aggregate as aggregate_phase3
from src.classical_baselines import read_approved_training_data, score_outputs, validate_baseline_config
from src.phase2_data import sha256_file
from src.phase4_features import (MODELS, IdealMaps, check_parity, extract_partition, model_input,
                                 select_landmarks, train_rbf_scaler, validate_config)

ROOT = Path(__file__).resolve().parents[1]
GATE = ROOT/"configs/approved_phase4.json"
DATA_APPROVAL = ROOT/"configs/approved_dataset.json"
CONFIG = ROOT/"configs/phase4.quantum.json"
BASE = ROOT/"configs/phase3.baselines.json"


def read_json(p): return json.loads(Path(p).read_text())


def context(dataset):
    gate, cfg, base = read_json(GATE), validate_config(read_json(CONFIG)), validate_baseline_config(read_json(BASE))
    if gate.get("gate") != 4 or gate.get("status") != "approved" or gate.get("phase3_observed_model_seeds") != 30:
        raise ValueError("Gate 4 approval required.")
    parts, edges, bus_ids, meta, _ = read_approved_training_data(dataset, DATA_APPROVAL)
    if meta["dataset_id"] != gate["dataset_id"] or cfg["seeds"] != base["seeds"]:
        raise ValueError("Approved dataset or paired seeds differ.")
    identity = {"dataset_id":meta["dataset_id"], "gate4_sha256":sha256_file(GATE),
                "dataset_approval_sha256":sha256_file(DATA_APPROVAL), "phase4_config_sha256":sha256_file(CONFIG),
                "phase3_config_sha256":sha256_file(BASE)}
    return cfg, base, parts, edges, bus_ids, identity


def clean_commit():
    git = git_metadata()
    if not git["commit"] or git["tracked_worktree_dirty"] is not False:
        raise ValueError("Production runs require clean, committed source.")
    return git


def phase3_verified(root):
    # Independently verify all original manifests, files, checksums and coverage.
    with tempfile.TemporaryDirectory() as tmp:
        s = aggregate_phase3(root, Path(tmp)/"summary")
    if not s["all_expected_model_seeds_complete"] or s["observed_model_seed_runs"] != 30:
        raise ValueError("Phase 3 is incomplete; complete all 30 model-seed runs first.")
    return s


def inventory(path, manifest_name):
    return {str(p.relative_to(path)):sha256_file(p) for p in sorted(path.rglob("*")) if p.is_file() and p.name != manifest_name}


def verify_inventory(path, manifest_name, manifest):
    if inventory(path,manifest_name) != manifest["file_sha256"]:
        raise ValueError(f"File inventory or checksum mismatch: {path}")


def versions():
    result = {}
    for package in ("numpy","scikit-learn","pennylane","pennylane-lightning","cudaq","torch","torch-geometric"):
        try: result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: result[package] = None
    return result


def prepare(args):
    cfg, _, parts, _, _, identity = context(args.dataset)
    if args.seed not in cfg["seeds"]: raise ValueError("Seed not declared.")
    git = clean_commit()
    if args.output and args.output.exists(): raise FileExistsError(f"Refusing to overwrite existing cache: {args.output}")
    s = phase3_verified(args.phase3_runs)
    tr, va = parts["train"].X_angle, parts["validation"].X_angle
    ids, landmarks = select_landmarks(tr,args.seed,cfg["n_landmarks"])
    scaler = train_rbf_scaler(tr)
    maps = IdealMaps(cfg,args.seed,args.backend,args.target)
    parity = check_parity(maps,tr,landmarks,cfg,args.seed)
    print("Ideal parity:",json.dumps(parity),flush=True)
    if args.check_only: return
    start=perf_counter()
    lstates=np.stack([maps.state(row) for row in landmarks])
    arrays={"landmark_indices":ids,"landmarks":landmarks,"weights":np.asarray(maps.a.weights),
            "rbf_mean":scaler.mean_,"rbf_scale":scaler.scale_, "train_snapshot_id":parts["train"].snapshot_id,
            "validation_snapshot_id":parts["validation"].snapshot_id}
    timing={}
    for name,x in (("train",tr),("validation",va)):
        data, timing[name] = extract_partition(x,maps,landmarks,lstates,scaler,
            progress=lambda i,n: print(f"{name}: {i}/{n} unique angle rows",flush=True))
        arrays.update({f"{name}_{key}":value for key,value in data.items()})
    with staged_directory(args.output) as path:
        np.savez_compressed(path/"features.npz",**arrays)
        manifest={"phase":4,"stage":"ideal_feature_cache","identity":identity,"git":git,"seed":args.seed,
                  "backend":args.backend,"target":args.target,"noise":"none","shots":None,
                  "cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES"),"packages":versions(),
                  "created_utc":datetime.now(timezone.utc).isoformat(),"feature_partitions":["train","validation"],
                  "landmarks_train_only":True,"landmark_indices":ids.tolist(),"parity":parity,
                  "phase3_run_provenance":s["run_provenance"],"timing":timing,"total_feature_seconds":perf_counter()-start,
                  "file_sha256":inventory(path,"cache_manifest.json")}
        if clean_commit()!=git or context(args.dataset)[-1]!=identity: raise RuntimeError("Code or dataset changed.")
        write_json(path/"cache_manifest.json",manifest)
    print(f"Cache: {args.output}",flush=True)


def read_cache(root, identity, parts, cfg, seed):
    root=Path(root); m=read_json(root/"cache_manifest.json")
    if (m.get("phase")!=4 or m.get("stage")!="ideal_feature_cache" or m.get("identity")!=identity or m.get("seed")!=seed or
        m.get("noise")!="none" or m.get("shots") is not None or m.get("feature_partitions")!=["train","validation"] or
        not m.get("landmarks_train_only") or not m.get("parity",{}).get("passed") or
        m.get("backend") not in ("cudaq","pennylane")):
        raise ValueError("Cache protocol, parity, seed or identity mismatch.")
    verify_inventory(root,"cache_manifest.json",m)
    with np.load(root/"features.npz",allow_pickle=False) as z:
        ids, landmarks=select_landmarks(parts["train"].X_angle,seed,cfg["n_landmarks"])
        scaler=train_rbf_scaler(parts["train"].X_angle)
        if (not np.array_equal(z["landmark_indices"],ids) or not np.array_equal(z["landmarks"],landmarks) or
            m["landmark_indices"]!=ids.tolist() or not np.allclose(z["rbf_mean"],scaler.mean_) or not np.allclose(z["rbf_scale"],scaler.scale_) or
            not np.array_equal(z["weights"],np.random.RandomState(seed).standard_normal((2,4,3)))):
            raise ValueError("Cache landmarks, circuit weights or scaling differ from train-only reconstruction.")
        features={}
        for name,part in parts.items():
            if not np.array_equal(z[name+"_snapshot_id"],part.snapshot_id): raise ValueError("Cache snapshot order differs.")
            features[name]={}
            for k,width in (("a",4),("b",8),("rbf",8)):
                a=z[f"{name}_{k}"]
                if (a.shape!=(*part.X_angle.shape[:-1],width) or a.dtype!=np.float32 or not np.isfinite(a).all() or np.any(a>1) or np.any(a<(-1 if k=="a" else 0))):
                    raise ValueError(f"Invalid cached {name}/{k} shape or range.")
                features[name][k]=a
    return m,features


def train(args):
    cfg,base,parts,edges,bus_ids,identity=context(args.dataset)
    if args.seed not in cfg["seeds"] or args.threads<1: raise ValueError("Invalid seed or threads.")
    if args.output.exists(): raise FileExistsError(f"Refusing to overwrite existing run: {args.output}")
    git=clean_commit(); cache, features=read_cache(args.cache,identity,parts,cfg,args.seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase3_graph import fit_graph_representation
    tr,va=parts["train"],parts["validation"]
    results,rows,storms=[],[],[]
    start=perf_counter()
    with staged_directory(args.output) as path:
        for model in MODELS:
            train_x,fusion=model_input(model,tr.X_angle,features["train"],cfg)
            val_x,_=model_input(model,va.X_angle,features["validation"],cfg)
            print(f"Fitting {model} ({args.device})",flush=True)
            fit=fit_graph_representation(model,tr,va,train_x,val_x,edges,base,args.seed,args.threads,args.device,
                progress=lambda row: print(f"  epoch {row['epoch']:02}: val AP={row['validation_average_precision']:.5f}",flush=True),fusion=fusion)
            metrics,pred,per_storm=score_outputs(model,fit,va,bus_ids)
            folder=path/"models"/model; folder.mkdir(parents=True)
            torch.save(fit["artifact"],folder/"model.pt")
            metrics.update({"seed":args.seed,"dataset_id":identity["dataset_id"],"partition":"validation",
                            "artifact":f"models/{model}/model.pt","graph_runtime":fit["graph_runtime"]})
            write_json(folder/"validation_metrics.json",metrics)
            pred.to_csv(folder/"validation_predictions.csv",index=False)
            pd.DataFrame(fit["history"]).to_csv(folder/"training_history.csv",index=False)
            results.append(metrics)
            for policy in ("default","validation_selected"):
                rows.append({"model":model,"seed":args.seed,"decision_policy":policy,"fit_seconds":metrics["fit_seconds"],
                    "validation_inference_seconds":metrics["validation_inference_seconds"],**metrics[policy]})
            storms.extend({"seed":args.seed,**row} for row in per_storm)
            print(f"  validation AP={metrics['default']['AveragePrecision']:.5f}, F1={metrics['default']['F1']:.5f}",flush=True)
        pd.DataFrame(rows).to_csv(path/"validation_metrics.csv",index=False)
        pd.DataFrame(storms).to_csv(path/"validation_storm_metrics.csv",index=False)
        write_json(path/"phase4_config.json",cfg)
        write_json(path/"baseline_config.json",base)
        # Embed cache manifest; the feature NPZ stays in its immutable cache.
        write_json(path/"cache_manifest.json",cache)
        manifest={"phase":4,"status":"validation_only_not_final_evaluation","identity":identity,"git":git,"seed":args.seed,
                  "models":list(MODELS),"requested_device":args.device,"cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES"),
                  "packages":versions(),"created_utc":datetime.now(timezone.utc).isoformat(),"backend":cache["backend"],"target":cache["target"],
                  "cache_manifest_sha256":sha256_file(args.cache/"cache_manifest.json"),"cache_features_sha256":cache["file_sha256"]["features.npz"],
                  "phase3_run_provenance":cache["phase3_run_provenance"],"model_fit_partitions":["train"],
                  "model_selection_partitions":["validation"],"model_prediction_partitions":["validation"],
                  "heldout_model_predictions_generated":False,"noise":"none","shots":None,"results":results,
                  "elapsed_seconds":perf_counter()-start,"file_sha256":inventory(path,"run_manifest.json")}
        if clean_commit()!=git or context(args.dataset)[-1]!=identity: raise RuntimeError("Code or dataset changed.")
        verify_inventory(args.cache,"cache_manifest.json",cache)
        if sha256_file(args.cache/"cache_manifest.json")!=manifest["cache_manifest_sha256"]: raise RuntimeError("Cache changed.")
        write_json(path/"run_manifest.json",manifest)
    print(f"Run: {args.output}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    for name in ("prepare","train"):
        a=sub.add_parser(name); a.add_argument("--dataset",type=Path,default=Path("artifacts/phase2/candidate-v3")); a.add_argument("--seed",type=int,required=True)
        a.add_argument("--output-dir",dest="output",type=Path,required=name=="train")
        if name=="prepare":
            a.add_argument("--phase3-runs",type=Path,default=Path("artifacts/phase3")); a.add_argument("--backend",choices=["cudaq","pennylane"],required=True)
            a.add_argument("--target",choices=["nvidia","qpp-cpu"]); a.add_argument("--check-only",action="store_true")
        else:
            a.add_argument("--cache",type=Path,required=True); a.add_argument("--device",choices=["cpu","cuda"],required=True); a.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    if args.command=="prepare" and not args.check_only and args.output is None: p.error("prepare requires --output-dir or --check-only")
    try: (prepare if args.command=="prepare" else train)(args)
    except (ValueError,RuntimeError,OSError,KeyError,ImportError,TypeError,AttributeError) as exc:
        print(f"Phase 4 failed: {exc}",file=sys.stderr); return 1
    return 0


if __name__=="__main__": raise SystemExit(main())
