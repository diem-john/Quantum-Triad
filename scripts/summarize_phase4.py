"""Verify ideal quantum runs and compare paired validation results to Phase 3."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import context, phase3_verified, read_json, verify_inventory
from src.phase4_features import MODELS


def summarize(dataset,phase3,runs,output,require_complete=False):
    cfg,_,parts,_,_,identity=context(dataset)
    base=phase3_verified(phase3)
    expected={(m,s) for m in MODELS for s in cfg["seeds"]}
    seen=set(); rows=[]; provenance=[]; simulator=None
    paths=sorted(Path(runs).glob("*/run_manifest.json"))
    for p in paths:
        m=read_json(p); path=p.parent
        if (m.get("phase")!=4 or m.get("status")!="validation_only_not_final_evaluation" or m.get("identity")!=identity or
            m.get("model_fit_partitions")!=["train"] or m.get("model_selection_partitions")!=["validation"] or m.get("model_prediction_partitions")!=["validation"] or
            m.get("heldout_model_predictions_generated") is not False or m.get("noise")!="none" or m.get("shots") is not None or
            m.get("phase3_run_provenance")!=base["run_provenance"]):
            raise ValueError(f"Run protocol/identity or Phase 3 provenance mismatch: {path}")
        verify_inventory(path,"run_manifest.json",m)
        cache=read_json(path/"cache_manifest.json")
        if (cache["identity"]!=identity or cache["seed"]!=m["seed"] or cache["backend"]!=m["backend"] or cache["target"]!=m["target"] or
            not cache["parity"]["passed"] or cache["file_sha256"]["features.npz"]!=m["cache_features_sha256"]):
            raise ValueError("Invalid cache provenance.")
        backend=(m["backend"],m["target"])
        if simulator is not None and simulator!=backend: raise ValueError("Mixed simulator backends/targets; summarize separate experiments.")
        simulator=backend
        if set(m["models"])!=set(MODELS) or len(m["results"])!=len(MODELS): raise ValueError("Incomplete or duplicate model inventory.")
        for result in m["results"]:
            key=(result["model"],m["seed"])
            if key not in expected or key in seen or result["seed"]!=m["seed"] or result["partition"]!="validation": raise ValueError(f"Unexpected model-seed run: {key}")
            if read_json(path/"models"/key[0]/"validation_metrics.json")!=result: raise ValueError("Run metric record mismatch.")
            seen.add(key)
            for policy in ("default","validation_selected"):
                metric=result[policy]
                if metric["labels"]!=parts["validation"].y.size or metric["positive_labels"]!=int(parts["validation"].y.sum()): raise ValueError("Validation label support mismatch.")
                rows.append({"model":key[0],"seed":key[1],"policy":policy,"fit_seconds":result["fit_seconds"],
                  "validation_inference_seconds":result["validation_inference_seconds"],"parameter_count":result["graph_runtime"]["parameter_count"],**metric})
        provenance.append({"run":path.name,"seed":m["seed"],"git":m["git"],"backend":m["backend"],"target":m["target"],"cache":cache["timing"],"feature_seconds":cache["total_feature_seconds"],"parity":cache["parity"]})
    missing=sorted(expected-seen)
    if not rows: raise ValueError("No Phase 4 model results.")
    if require_complete and missing: raise ValueError(f"Missing expected ideal combinations: {missing}")
    df=pd.DataFrame(rows)
    metrics=["AveragePrecision","AUROC","Acc","Pre","Rec","F1","F2","BalancedAcc","Brier","fit_seconds","validation_inference_seconds","parameter_count"]
    summary=[]
    for (model,policy),g in df.groupby(["model","policy"],sort=True):
        row={"model":model,"policy":policy,"n_seeds":len(g)}
        for k in metrics:
            v=g[k].dropna().to_numpy(dtype=float);row[k+"_mean"]=float(v.mean()) if len(v) else None;row[k+"_std"]=float(v.std(ddof=1)) if len(v)>1 else None
        summary.append(row)
    # Phase 3 and Phase 4 share seed/event identity. Compute paired AP deltas
    # from the original per-model record, not rounded terminal summaries.
    baseline={}
    for p in sorted(Path(phase3).glob("*/run_manifest.json")):
        m=read_json(p)
        for r in m["results"]:
            baseline[(r["model"],m["seed"])]=float(r["default"]["AveragePrecision"])
    baseline.update({(r.model,int(r.seed)):float(r.AveragePrecision) for r in df[df.policy=="default"].itertuples()})
    pairs=[]
    for q,control in (("qstgnn_a","stgnn_angle"),("qstgnn_b","stgnn_rbf_landmarks"),("qstgnn_ab","stgnn_angle_rbf"),("qstgnn_ab","stgnn_angle")):
        for seed in cfg["seeds"]:
            if (q,seed) in baseline and (control,seed) in baseline:
                a,b=baseline[q,seed],baseline[control,seed]
                pairs.append({"quantum_model":q,"control_model":control,"seed":seed,"quantum_AP":a,"control_AP":b,"delta_AP":a-b})
    pair_df=pd.DataFrame(pairs)
    comparisons=[]
    if len(pair_df):
        for (q,c),g in pair_df.groupby(["quantum_model","control_model"]):
            a=g.delta_AP.to_numpy();comparisons.append({"quantum_model":q,"control_model":c,"n_seeds":len(a),"delta_AP_mean":float(a.mean()),"delta_AP_std":float(a.std(ddof=1)) if len(a)>1 else None})
    result={"dataset_id":identity["dataset_id"],"phase":4,"stage":"ideal_validation_only","expected_model_seed_runs":len(expected),
            "observed_model_seed_runs":len(seen),"all_expected_model_seeds_complete":not missing,"missing_model_seeds":[list(x) for x in missing],
            "simulator_backend_target":list(simulator),"heldout_predictions_generated":False,"run_provenance":provenance,
            "phase3_validation_summary":base["validation_summary"],"phase4_validation_summary":summary,"paired_AP_deltas":comparisons,
            "note":"Validation-only model-selection diagnostics; seed SD is not confidence interval across storms. Simulator timings are not hardware quantum speedup. Feature extraction and graph fit times separate."}
    with staged_directory(output) as out:
        df.to_csv(out/"per_seed_validation_metrics.csv",index=False)
        pd.DataFrame(summary).to_csv(out/"validation_summary.csv",index=False)
        pair_df.to_csv(out/"paired_AP_deltas.csv",index=False)
        pd.DataFrame(comparisons).to_csv(out/"paired_AP_summary.csv",index=False)
        pd.DataFrame(base["validation_summary"]).to_csv(out/"phase3_validation_summary.csv",index=False)
        write_json(out/"summary.json",result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("artifacts/phase2/candidate-v3")); p.add_argument("--phase3-runs",type=Path,default=Path("artifacts/phase3"))
    p.add_argument("--runs-root",type=Path,default=Path("artifacts/phase4/runs"));p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--require-complete",action="store_true")
    a=p.parse_args()
    try:
        r=summarize(a.dataset,a.phase3_runs,a.runs_root,a.output_dir,a.require_complete)
        print(json.dumps({k:r[k] for k in ("dataset_id","observed_model_seed_runs","expected_model_seed_runs","all_expected_model_seeds_complete","paired_AP_deltas")},indent=2))
    except (ValueError,OSError,RuntimeError,KeyError,ImportError) as exc: print(f"Phase 4 summary failed: {exc}",file=sys.stderr);return 1
    return 0

if __name__=="__main__": raise SystemExit(main())
