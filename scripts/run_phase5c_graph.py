"""Phase 5C: immutable ideal feature cache and fixed matched graph fits."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.prepare_phase2 import staged_directory, write_json
from scripts.run_phase4_quantum import (context as phase4_context, clean_commit,
    read_json, inventory, verify_inventory, versions)
from scripts.run_phase5b_screen import verified_context
from src.classical_baselines import score_outputs
from src.phase2_data import sha256_file
from src.phase5c_features import (A,B,ZERO,SEEDS,MODELS,validate_config,
    verify_shortlist,build_arrays,parity_checks,cache_contract,model_input,width)

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase5c.json"
CONFIG=ROOT/"configs/phase5c.graph.json"
REPORTS=ROOT/"docs/validation/phase5b/workstation-screen-parity-v1"
DATASET=Path("artifacts/phase2/candidate-v3")


def context(dataset):
    cfg=validate_config(read_json(CONFIG));gate=read_json(GATE)
    _,base,parts,edges,bus_ids,dataset_identity=phase4_context(dataset)
    _,_,_,_,previous_identity=verified_context(dataset)
    if (gate.get("gate")!="5C" or gate.get("status")!="approved" or
        gate.get("dataset_id")!=dataset_identity["dataset_id"] or
        gate.get("expected_model_seed_runs")!=len(SEEDS)*len(MODELS) or list(SEEDS)!=base["seeds"] or
        any(previous_identity[k]!=v for k,v in dataset_identity.items())):
        raise ValueError("Gate 5C approval or dataset lineage mismatch.")
    screen_root=REPORTS/"screen-v1"; parity_root=REPORTS/"parity-v1"
    for root,key in ((screen_root,"phase5b_screen_manifest_sha256"),(parity_root,"phase5b_parity_manifest_sha256")):
        if sha256_file(root/"run_manifest.json") != gate[key]:
            raise ValueError("Archived approved Phase 5B manifest differs.")
        m=read_json(root/"run_manifest.json")
        if m["identity"]!=previous_identity: raise ValueError("Phase 5B lineage mismatch.")
        verify_inventory(root,"run_manifest.json",m)
    screen=read_json(screen_root/"summary.json")
    parity=read_json(parity_root/"parity_summary.json")
    if (not screen["screen_complete"] or screen["observed_fits"]!=840 or screen["failed_fits"] or
        screen["new_outer_validation_predictions"] or screen["calibration_test_danas_predictions"] or
        not parity["all_passed"] or len(parity["reports"])!=9 or
        not all(r["passed"] for r in parity["reports"]) or
        parity["backend"]!="cudaq" or parity["target"]!="nvidia" or
        parity["screen_manifest_sha256"]!=gate["phase5b_screen_manifest_sha256"]):
        raise ValueError("Complete accepted Phase 5B workstation reports required.")
    verify_shortlist(read_json(screen_root/"shortlist.json"))
    identity={**previous_identity, "gate5c_sha256":sha256_file(GATE),
        "phase5c_config_sha256":sha256_file(CONFIG),
        **{k:gate[k] for k in ("phase5b_screen_manifest_sha256","phase5b_parity_manifest_sha256")}}
    return cfg,base,parts,edges,bus_ids,identity


def verify_parity(reports,backend,target,train,arrays):
    expected={(A["id"],s) for s in SEEDS}|{(B["id"],SEEDS[0]),(ZERO["id"],SEEDS[0])}
    if len(reports)!=5 or {(r["candidate_id"],r["seed"]) for r in reports}!=expected:
        raise ValueError("Incomplete final bank parity inventory.")
    n=int(np.prod(train.X_angle.shape[:-1]))
    for r in reports:
        if r["candidate_id"]==A["id"]:
            ids=np.random.default_rng(r["seed"]+53000).choice(n,size=min(12,n),replace=False)
        else:
            ids=np.unique(np.r_[arrays["landmark_indices"],
                np.random.default_rng(53042).choice(n,size=min(12,n),replace=False)])
        errors=[r[k] for k in ("analytic_vs_pennylane_max_abs_error",
            "backend_vs_analytic_max_abs_error","backend_vs_pennylane_max_abs_error")]
        if (not r["passed"] or r["backend"]!=backend or r["target"]!=target or r["tolerance"]!=1e-5 or
            r["sample_row_indices"]!=ids.tolist() or r["rows"]!=len(ids) or
            not all(np.isfinite(x) and 0<=x<=1e-5 for x in errors)):
            raise ValueError("Final bank parity failed or mismatched.")
        if r["candidate_id"]==ZERO["id"]:
            e=r["classical_equivalent_closed_form_max_abs_error"]
            if e is None or not np.isfinite(e) or not 0<=e<=1e-5:
                raise ValueError("Zero-interaction closed-form parity failed.")


def prepare(a):
    if a.output_dir.exists(): raise FileExistsError(f"Refusing to overwrite cache: {a.output_dir}")
    git=clean_commit()
    cfg,_,parts,_,bus_ids,identity=context(a.dataset)
    start=perf_counter()
    arrays,timing=build_arrays(parts,a.threads)
    feature_seconds=perf_counter()-start
    t=perf_counter()
    reports=parity_checks(parts["train"],arrays,a.backend,a.target,cfg["parity_atol"])
    parity_seconds=perf_counter()-t
    for r in reports: print(json.dumps(r),flush=True)
    verify_parity(reports,a.backend,a.target,parts["train"],arrays)
    t=perf_counter(); reconstruction=cache_contract(arrays,parts,a.threads)
    reconstruction_seconds=perf_counter()-t
    shape=parts["train"].X_angle.shape[:-1]
    indices=arrays["landmark_indices"]
    snapshot,bus,time=np.unravel_index(indices,shape)
    with staged_directory(a.output_dir) as out:
        bank=pd.DataFrame({"landmark":np.arange(32),"train_row_index":indices,
            "snapshot_id":parts["train"].snapshot_id[snapshot],"bus_id":bus_ids[bus],
            "time_index":time})
        for j in range(4): bank[f"angle_{j}"]=arrays["landmarks"][:,j]
        bank.to_csv(out/"landmarks.csv",index=False)
        np.savez_compressed(out/"features.npz",**arrays)
        write_json(out/"parity.json",reports)
        write_json(out/"phase5c_config.json",cfg)
        m={"phase":"5C","stage":"ideal_feature_cache","identity":identity,"git":git,
           "created_utc":datetime.now(timezone.utc).isoformat(),"packages":versions(),
           "feature_engine":cfg["feature_engine"],"parity_backend":a.backend,"parity_target":a.target,
           "cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES"),
           "seeds":list(SEEDS),"feature_partitions":["train","validation"],
           "landmarks_train_only":True,"landmark_indices":indices.tolist(),
           "rbf_mean":arrays["rbf_mean"].tolist(),"rbf_scale":arrays["rbf_scale"].tolist(),
           "noise":"none","shots":None,"heldout_model_predictions_generated":False,
           "all_parity_passed":True,"full_cache_reconstruction_max_abs_error":reconstruction,
           "feature_seconds":feature_seconds,"parity_seconds":parity_seconds,
           "reconstruction_seconds":reconstruction_seconds,"feature_timing":timing,
           "file_sha256":inventory(out,"cache_manifest.json")}
        if clean_commit()!=git or context(a.dataset)[-1]!=identity:
            raise RuntimeError("Code or dataset lineage changed.")
        write_json(out/"cache_manifest.json",m)
    print(f"Cache: {a.output_dir} | 32 landmarks | 5/5 parity | full cache checked | feature seconds={feature_seconds:.3f}",flush=True)


def read_cache(root,identity,parts,threads,require_gpu=False):
    root=Path(root);m=read_json(root/"cache_manifest.json")
    if (m.get("phase")!="5C" or m.get("stage")!="ideal_feature_cache" or m.get("identity")!=identity or
        m.get("seeds")!=list(SEEDS) or m.get("feature_engine")!="independent_exact_numpy" or
        m.get("feature_partitions")!=["train","validation"] or m.get("landmarks_train_only") is not True or
        m.get("noise")!="none" or m.get("shots") is not None or
        m.get("heldout_model_predictions_generated") is not False or m.get("all_parity_passed") is not True):
        raise ValueError("Cache protocol, identity or parity mismatch.")
    backend,target=m["parity_backend"],m["parity_target"]
    if (backend,target) not in (("cudaq","nvidia"),("cudaq","qpp-cpu"),("pennylane",None)):
        raise ValueError("Unexpected parity backend/target.")
    if require_gpu and (backend,target)!=("cudaq","nvidia"):
        raise ValueError("GPU graph experiments require final-bank CUDA-Q nvidia parity.")
    verify_inventory(root,"cache_manifest.json",m)
    if read_json(root/"phase5c_config.json")!=validate_config(read_json(CONFIG)):
        raise ValueError("Cache config mismatch.")
    with np.load(root/"features.npz",allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
    error=cache_contract(arrays,parts,threads)
    if (m["landmark_indices"]!=arrays["landmark_indices"].tolist() or
        m["rbf_mean"]!=arrays["rbf_mean"].tolist() or m["rbf_scale"]!=arrays["rbf_scale"].tolist()):
        raise ValueError("Cache bank metadata differs from features.")
    verify_parity(read_json(root/"parity.json"),backend,target,parts["train"],arrays)
    return m,arrays,error


def train(a):
    if a.output_dir.exists(): raise FileExistsError(f"Refusing to overwrite run: {a.output_dir}")
    if a.seed not in SEEDS: raise ValueError("Seed not declared.")
    git=clean_commit();cfg,base,parts,edges,bus_ids,identity=context(a.dataset)
    cache,arrays,reconstruction=read_cache(a.cache,identity,parts,a.threads,a.device=="cuda")
    if cache["git"]!=git: raise ValueError("Cache and training must use same clean commit.")
    digest=sha256_file(a.cache/"cache_manifest.json")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase3_graph import fit_graph_representation
    if a.device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; no CPU fallback.")
    results,rows,storms,failures=[],[],[],[]
    start=perf_counter()
    with staged_directory(a.output_dir) as out:
        for model in MODELS:
            print(f"Fitting {model} ({width(model)} channels, {a.device})",flush=True)
            try:
                tr,va=parts["train"],parts["validation"]
                x=model_input(model,tr,arrays,"train",a.seed)
                v=model_input(model,va,arrays,"validation",a.seed)
                fit=fit_graph_representation(model,tr,va,x,v,edges,base,a.seed,a.threads,a.device,
                    progress=lambda r: print(f"  epoch {r['epoch']:02}: val AP={r['validation_average_precision']:.5f}",flush=True))
                metrics,pred,per_storm=score_outputs(model,fit,va,bus_ids)
                folder=out/"models"/model;folder.mkdir(parents=True)
                torch.save(fit["artifact"],folder/"model.pt")
                metrics.update(seed=a.seed,dataset_id=identity["dataset_id"],partition="validation",
                    artifact=f"models/{model}/model.pt",graph_runtime=fit["graph_runtime"],
                    input_channels=width(model),components=list(MODELS[model]))
                write_json(folder/"validation_metrics.json",metrics)
                pred.to_csv(folder/"validation_predictions.csv",index=False)
                pd.DataFrame(fit["history"]).to_csv(folder/"training_history.csv",index=False)
                results.append(metrics)
                for policy in ("default","validation_selected"):
                    rows.append({"model":model,"seed":a.seed,"decision_policy":policy,
                        "input_channels":width(model),"parameter_count":metrics["graph_runtime"]["parameter_count"],
                        "fit_seconds":metrics["fit_seconds"],"validation_inference_seconds":metrics["validation_inference_seconds"],
                        **metrics[policy]})
                storms.extend({"seed":a.seed,**r} for r in per_storm)
                print(f"  AP={metrics['default']['AveragePrecision']:.5f} F2={metrics['validation_selected']['F2']:.5f}",flush=True)
            except (ValueError,RuntimeError,FloatingPointError) as e:
                failure={"model":model,"seed":a.seed,"error":f"{type(e).__name__}: {e}"}
                failures.append(failure);print(json.dumps(failure),file=sys.stderr,flush=True)
                if a.device=="cuda":torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out/"validation_metrics.csv",index=False)
        pd.DataFrame(storms).to_csv(out/"validation_storm_metrics.csv",index=False)
        write_json(out/"phase5c_config.json",cfg);write_json(out/"baseline_config.json",base)
        write_json(out/"cache_manifest.json",cache)
        m={"phase":"5C","status":"validation_only_not_final_evaluation","identity":identity,"git":git,
            "seed":a.seed,"models":list(MODELS),"results":results,"failures":failures,
            "complete":len(results)==len(MODELS) and not failures,
            "requested_device":a.device,"cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES"),
            "packages":versions(),"created_utc":datetime.now(timezone.utc).isoformat(),
            "cache_manifest_sha256":digest,"cache_features_sha256":cache["file_sha256"]["features.npz"],
            "full_cache_reconstruction_max_abs_error":reconstruction,"model_fit_partitions":["train"],
            "model_selection_partitions":["validation"],"model_prediction_partitions":["validation"],
            "heldout_model_predictions_generated":False,"noise":"none","shots":None,
            "elapsed_seconds":perf_counter()-start,"file_sha256":inventory(out,"run_manifest.json")}
        if clean_commit()!=git or context(a.dataset)[-1]!=identity:raise RuntimeError("Code or dataset changed.")
        verify_inventory(a.cache,"cache_manifest.json",cache)
        if sha256_file(a.cache/"cache_manifest.json")!=digest:raise RuntimeError("Cache manifest changed.")
        write_json(out/"run_manifest.json",m)
    print(f"Run: {a.output_dir} | {len(results)}/{len(MODELS)} fits | failures={len(failures)}",flush=True)
    return m["complete"]


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    for name in ("prepare","train"):
        s=sub.add_parser(name)
        s.add_argument("--dataset",type=Path,default=DATASET)
        s.add_argument("--output-dir",type=Path,required=True)
        s.add_argument("--threads",type=int,default=2)
        if name=="prepare":
            s.add_argument("--backend",choices=["pennylane","cudaq"],required=True)
            s.add_argument("--target",choices=["nvidia","qpp-cpu"])
        else:
            s.add_argument("--cache",type=Path,required=True)
            s.add_argument("--seed",type=int,choices=SEEDS,required=True)
            s.add_argument("--device",choices=["cpu","cuda"],required=True)
    a=p.parse_args()
    if a.threads<1:p.error("--threads must be positive")
    if a.command=="prepare" and (a.backend=="cudaq")!=(a.target is not None):p.error("CUDA-Q needs explicit target; PennyLane does not.")
    try:
        if a.command=="prepare":prepare(a);return 0
        return 0 if train(a) else 2
    except (ValueError,RuntimeError,OSError,KeyError,ImportError,TypeError,AttributeError) as e:
        print(f"Phase 5C failed: {e}",file=sys.stderr);return 1


if __name__=="__main__":raise SystemExit(main())
