"""Verify all Phase 5C validation artifacts and produce paired comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import read_json,verify_inventory
from scripts.run_phase5c_graph import context,read_cache,DATASET
from src.classical_baselines import score_outputs
from src.phase2_data import sha256_file
from src.phase5c_features import MODELS,SEEDS,PAIRS,width

METRICS=("AveragePrecision","AUROC","Acc","Pre","Rec","F1","F2","Specificity",
         "BalancedAcc","Brier","fit_seconds","validation_inference_seconds","parameter_count")
POLICIES=("default","validation_selected")


def equal_metrics(actual,expected):
    if set(actual)!=set(expected):return False
    for key,value in expected.items():
        a=actual[key]
        if isinstance(value,float):
            if not isinstance(a,(int,float)) or not np.isclose(a,value,rtol=1e-10,atol=1e-12):return False
        elif a!=value:return False
    return True


def checked_predictions(folder,result,val,bus_ids):
    pred=pd.read_csv(folder/"validation_predictions.csv",dtype={"snapshot_id":str,"storm_id":str},float_precision="round_trip")
    if len(pred)!=val.y.size or list(pred.columns)!=["model","partition","snapshot_id","storm_id","bus_id","label","score","default_prediction","selected_prediction"]:
        raise ValueError("Prediction inventory mismatch.")
    fit={"scores":pred.score.to_numpy().reshape(val.y.shape),"score_kind":"probability","default_threshold":.5,
         "fit_seconds":result["fit_seconds"],"validation_inference_seconds":result["validation_inference_seconds"],
         "balance_policy":result["balance_policy"]}
    reconstructed,ordered,storms=score_outputs(result["model"],fit,val,bus_ids)
    # CSV serialization can convert IDs to strings. Compare canonical ordering.
    for k in ("snapshot_id","storm_id","bus_id"):
        pred[k]=pred[k].astype(str);ordered[k]=ordered[k].astype(str)
    pd.testing.assert_frame_equal(pred,ordered,check_dtype=False,check_exact=True)
    for policy in POLICIES:
        if not equal_metrics(result[policy],reconstructed[policy]):
            raise ValueError(f"Recomputed validation metrics mismatch: {result['model']}/{policy}")
    return storms


def summarize(dataset,cache_root,runs_root,output,require_complete=False):
    cfg,base,parts,_,bus_ids,identity=context(dataset)
    cache,_,_=read_cache(cache_root,identity,parts,2)
    digest=sha256_file(Path(cache_root)/"cache_manifest.json")
    expected={(m,s) for m in MODELS for s in SEEDS}
    seen=set(); run_seeds=set(); rows=[]; storms=[]; provenance=[]; failures=[]; runtime_identity=None
    for p in sorted(Path(runs_root).glob("*/run_manifest.json")):
        m=read_json(p);root=p.parent
        if (m["phase"]!="5C" or m["status"]!="validation_only_not_final_evaluation" or m["identity"]!=identity or
            m["git"]!=cache["git"] or m["models"]!=list(MODELS) or m["seed"] not in SEEDS or m["seed"] in run_seeds or
            m["cache_manifest_sha256"]!=digest or m["cache_features_sha256"]!=cache["file_sha256"]["features.npz"] or
            m["model_fit_partitions"]!=["train"] or m["model_selection_partitions"]!=["validation"] or
            m["model_prediction_partitions"]!=["validation"] or m["heldout_model_predictions_generated"] is not False or
            m["noise"]!="none" or m["shots"] is not None):
            raise ValueError(f"Run lineage/protocol mismatch: {root}")
        run_seeds.add(m["seed"])
        if m["requested_device"]=="cuda" and (cache["parity_backend"],cache["parity_target"])!=("cudaq","nvidia"):
            raise ValueError("CUDA runs require CUDA-Q nvidia final-bank parity.")
        verify_inventory(root,"run_manifest.json",m)
        if sha256_file(root/"cache_manifest.json")!=digest or read_json(root/"phase5c_config.json")!=cfg or read_json(root/"baseline_config.json")!=base:
            raise ValueError("Embedded cache/config differs.")
        if m["complete"]!=(len(m["results"])==len(MODELS) and not m["failures"]):
            raise ValueError("Run completeness inconsistent.")
        failure_keys=[(r["model"],r["seed"]) for r in m["failures"]]
        success_keys=[(r["model"],r["seed"]) for r in m["results"]]
        if (len(set(failure_keys+success_keys))!=len(MODELS) or len(failure_keys+success_keys)!=len(MODELS) or
            set(failure_keys+success_keys)!={(k,m["seed"]) for k in MODELS}):
            raise ValueError("Invalid per-seed success/failure inventory.")
        failures.extend(m["failures"])
        for r in m["results"]:
            key=(r["model"],m["seed"]);model,seed=key
            if (key not in expected or key in seen or r["seed"]!=seed or r["partition"]!="validation" or
                r["dataset_id"]!=identity["dataset_id"] or r["input_channels"]!=width(model) or
                r["components"]!=list(MODELS[model]) or r["score_kind"]!="probability"):
                raise ValueError(f"Unexpected model result: {key}")
            folder=root/"models"/model
            if read_json(folder/"validation_metrics.json")!=r or not (folder/"model.pt").is_file():
                raise ValueError("Model artifact/metric mismatch.")
            g=r["graph_runtime"]
            if any(not np.isfinite(r[k]) or r[k]<0 for k in ("fit_seconds","validation_inference_seconds")) or g["parameter_count"]<=0:
                raise ValueError("Invalid runtime evidence.")
            ri=(m["requested_device"],g["device"],g["torch_version"],g["torch_cuda_build"],g["gpu_name"])
            if runtime_identity is None:runtime_identity=ri
            if ri!=runtime_identity:raise ValueError("Mixed graph hardware/software profiles; summarize separately.")
            if (m["requested_device"]=="cuda")!=(g["device"]=="cuda:0"):
                raise ValueError("Unexpected graph runtime device.")
            ps=checked_predictions(folder,r,parts["validation"],bus_ids)
            storms.extend({"seed":seed,**s} for s in ps)
            for policy in POLICIES:
                rows.append({"model":model,"seed":seed,"policy":policy,"input_channels":width(model),
                    "fit_seconds":r["fit_seconds"],"validation_inference_seconds":r["validation_inference_seconds"],
                    "parameter_count":g["parameter_count"],**r[policy]})
            seen.add(key)
        provenance.append({"run":root.name,"seed":m["seed"],"git":m["git"],
            "device":m["requested_device"],"cuda_visible_devices":m["cuda_visible_devices"],
            "run_manifest_sha256":sha256_file(p),"elapsed_seconds":m["elapsed_seconds"],
            "complete":m["complete"]})
    missing=sorted(expected-seen)
    if not rows:raise ValueError("No successful Phase 5C results.")
    if require_complete and (missing or failures):
        raise ValueError(f"Missing model/seed combinations: {missing}; failures: {failures}")
    df=pd.DataFrame(rows)
    # Input widths are equal for matched controls; the shared architecture must
    # produce identical parameter counts across models of the same width.
    if (df.groupby("input_channels").parameter_count.nunique()>1).any():
        raise ValueError("Matched-width parameter counts differ.")
    summary=[]
    for (model,policy),g in df.groupby(["model","policy"],sort=False):
        row={"model":model,"policy":policy,"input_channels":width(model),"n_seeds":len(g)}
        for k in METRICS:
            v=g[k].dropna().to_numpy(dtype=float)
            row[k+"_mean"]=float(v.mean()) if len(v) else None
            row[k+"_std"]=float(v.std(ddof=1)) if len(v)>1 else None
        summary.append(row)
    pair_rows=[]
    lookup={(r.model,int(r.seed),r.policy):r for r in df.itertuples()}
    for model,control in PAIRS:
        for seed in SEEDS:
            for policy in POLICIES:
                a=lookup.get((model,seed,policy));b=lookup.get((control,seed,policy))
                if a is None or b is None:continue
                row={"model":model,"control":control,"seed":seed,"policy":policy,
                    "matched_width":width(model)==width(control),"parameter_delta":int(a.parameter_count-b.parameter_count)}
                row.update({f"delta_{k}":float(getattr(a,k)-getattr(b,k)) for k in ("AveragePrecision","AUROC","F1","F2","Rec")})
                pair_rows.append(row)
    pair_summary=[]
    pairs=pd.DataFrame(pair_rows,columns=["model","control","seed","policy","matched_width","parameter_delta",
                                         "delta_AveragePrecision","delta_AUROC","delta_F1","delta_F2","delta_Rec"])
    for (model,control,policy),g in pairs.groupby(["model","control","policy"],sort=False):
        row={"model":model,"control":control,"policy":policy,"n_seeds":len(g),
             "matched_width":bool(g.matched_width.iloc[0]),"parameter_delta":int(g.parameter_delta.iloc[0])}
        for k in ("AveragePrecision","AUROC","F1","F2","Rec"):
            v=g[f"delta_{k}"].to_numpy(dtype=float)
            row[f"delta_{k}_mean"]=float(v.mean())
            row[f"delta_{k}_std"]=float(v.std(ddof=1)) if len(v)>1 else None
        pair_summary.append(row)
    result={"phase":"5C","stage":"ideal_validation_only","dataset_id":identity["dataset_id"],
            "identity":identity,"expected_model_seed_runs":len(expected),"observed_model_seed_runs":len(seen),
            "all_expected_model_seeds_complete":not missing and not failures,"missing_model_seeds":[list(k) for k in missing],
            "failed_fits":failures,"heldout_model_predictions_generated":False,
            "cache_manifest_sha256":digest,"cache_features_sha256":cache["file_sha256"]["features.npz"],
            "feature_engine":cache["feature_engine"],"feature_seconds":cache["feature_seconds"],
            "feature_timing":cache["feature_timing"],"parity_seconds":cache["parity_seconds"],
            "parity_backend":cache["parity_backend"],"parity_target":cache["parity_target"],
            "graph_runtime_identity":list(runtime_identity),"run_provenance":provenance,
            "validation_summary":summary,"paired_deltas":pair_summary,
            "note":"Validation-only selection evidence on synthetic vulnerability labels; seed SD is not a storm-generalization CI. Cache preparation is shared, not charged independently to each fit. No hardware quantum speedup or held-out predictive claim."}
    with staged_directory(output) as out:
        df.to_csv(out/"per_seed_validation_metrics.csv",index=False)
        pd.DataFrame(summary).to_csv(out/"validation_summary.csv",index=False)
        pd.DataFrame(storms).to_csv(out/"validation_storm_metrics.csv",index=False)
        pairs.to_csv(out/"paired_deltas.csv",index=False)
        pd.DataFrame(pair_summary).to_csv(out/"paired_summary.csv",index=False)
        write_json(out/"summary.json",result)
        write_json(out/"cache_manifest.json",cache)
        write_json(out/"summary_manifest.json",{"phase":"5C","identity":identity,
            "complete":result["all_expected_model_seeds_complete"],"file_sha256":{
            str(p.relative_to(out)):sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--runs-root",type=Path,default=Path("artifacts/phase5c/runs"))
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--require-complete",action="store_true")
    a=p.parse_args()
    try:
        r=summarize(a.dataset,a.cache,a.runs_root,a.output_dir,a.require_complete)
        print(json.dumps({k:r[k] for k in ("dataset_id","observed_model_seed_runs","expected_model_seed_runs",
            "all_expected_model_seeds_complete","paired_deltas")},indent=2))
    except (ValueError,RuntimeError,OSError,KeyError,ImportError,AssertionError) as e:
        print(f"Phase 5C summary failed: {e}",file=sys.stderr);return 1
    return 0

if __name__=="__main__":raise SystemExit(main())
