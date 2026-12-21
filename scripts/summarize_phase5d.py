"""Verify frozen optimized refits; aggregate matched and optimization ablations."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import read_json,verify_inventory
from scripts.run_phase5d import context,read_selection,guard,REPORT,DATASET
from scripts.summarize_phase5c import checked_predictions,METRICS,POLICIES
from src.phase5d_optimization import MODELS,SEEDS,variants,check_feature_meta
from src.phase2_data import sha256_file

DELTA_METRICS=("AveragePrecision","AUROC","F1","F2","Rec")


def comparison_specs(choices):
    names=lambda m,r,k:f"{m}__{r}__{k}"
    specs=[]
    for r in choices["regimes"]:
        for k in ("fixed","bo"):
            for control in MODELS[1:]:
                specs.append(("quantum_vs_classical",names(MODELS[0],r,k),names(control,r,k)))
        for m in MODELS:specs.append(("BO_increment",names(m,r,"bo"),names(m,r,"fixed")))
    if "selected" in choices["regimes"]:
        for m in MODELS:
            specs.extend([("mask_only",names(m,"selected","fixed"),names(m,"all","fixed")),
                ("mask_after_BO",names(m,"selected","bo"),names(m,"all","bo")),
                ("mask_and_BO",names(m,"selected","bo"),names(m,"all","fixed"))])
    return specs


def aggregate(rows,choices):
    df=pd.DataFrame(rows);summary=[]
    metrics=METRICS+("feature_seconds",)
    for (model,policy),g in df.groupby(["model","policy"],sort=False):
        row={"model":model,"policy":policy,"n_seeds":len(g),"architecture":g.architecture.iloc[0],
             "regime":g.regime.iloc[0],"kind":g.kind.iloc[0],"input_channels":int(g.input_channels.iloc[0])}
        if g.parameter_count.nunique()!=1:raise ValueError("Seed-dependent parameter count.")
        for k in metrics:
            v=g[k].dropna().to_numpy(float)
            row[k+"_mean"]=float(v.mean()) if len(v) else None
            row[k+"_std"]=float(v.std(ddof=1)) if len(v)>1 else None
        summary.append(row)
    lookup={(r.model,int(r.seed),r.policy):r for r in df.itertuples()}
    pairs=[]
    for comparison,a,b in comparison_specs(choices):
        for policy in POLICIES:
            for seed in SEEDS:
                x,y=lookup[(a,seed,policy)],lookup[(b,seed,policy)]
                row={"comparison":comparison,"model":a,"control":b,"seed":seed,"policy":policy,
                     "matched_width":x.input_channels==y.input_channels,"parameter_delta":int(x.parameter_count-y.parameter_count)}
                row.update({f"delta_{k}":float(getattr(x,k)-getattr(y,k)) for k in DELTA_METRICS})
                pairs.append(row)
    paired=pd.DataFrame(pairs);paired_summary=[]
    for (c,a,b,p),g in paired.groupby(["comparison","model","control","policy"],sort=False):
        row={"comparison":c,"model":a,"control":b,"policy":p,"n_seeds":len(g),
             "matched_width":bool(g.matched_width.iloc[0]),"parameter_delta":int(g.parameter_delta.iloc[0])}
        for k in DELTA_METRICS:
            values=g["delta_"+k].to_numpy(float)
            row["delta_"+k+"_mean"]=float(values.mean());row["delta_"+k+"_std"]=float(values.std(ddof=1))
        paired_summary.append(row)
    return df,summary,paired,paired_summary


def summarize(a):
    if a.output_dir.exists():raise FileExistsError(f"Refusing to overwrite summary: {a.output_dir}")
    _,_,parts,_,bus,folds,identity=context(a.dataset)
    # Read historical git provenance rather than require the checkout to
    # remain at a training commit for later archival review.
    git=read_json(a.selection/"run_manifest.json")["git"]
    choices,digest=read_selection(a,identity,git,parts["train"],folds);cases=variants(choices)
    expected={(name,seed) for name in cases for seed in SEEDS}
    seen=set();seeds=set();rows=[];storms=[];provenance=[];profile=None
    for p in sorted(a.runs_root.glob("*/run_manifest.json")):
        m=read_json(p);root=p.parent;guard(m,identity,git,"validation_refit")
        if (m["seed"] not in SEEDS or m["seed"] in seeds or m["selection_manifest_sha256"]!=digest or
            m["models"]!=list(cases) or not m["complete"] or m["failures"] or len(m["results"])!=len(cases) or
            m["model_fit_partitions"]!=["train"] or m["model_selection_partitions"]!=["validation"] or
            m["model_prediction_partitions"]!=["validation"]):
            raise ValueError(f"Incomplete or incompatible validation run {root}.")
        seeds.add(m["seed"]);verify_inventory(root,"run_manifest.json",m)
        if read_json(root/"selection.json")!=choices:raise ValueError("Embedded freeze mismatch.")
        for r in m["results"]:
            model,seed=r["model"],r["seed"];key=(model,seed)
            if key not in expected or key in seen or seed!=m["seed"] or r["case"]!=cases[model] or r["partition"]!="validation" or r["dataset_id"]!=identity["dataset_id"]:
                raise ValueError("Validation variant/seed mismatch.")
            folder=root/"models"/model
            if read_json(folder/"validation_metrics.json")!=r or not (folder/"model.pt").is_file():
                raise ValueError("Checkpoint/metric record mismatch.")
            g=r["graph_runtime"];case=r["case"];meta=r["feature_transform"]
            check_feature_meta(meta,case["model"],parts["train"],parts["validation"],case["mask"],seed)
            ri=(m["device"],g["device"],g["torch_version"],g["torch_cuda_build"],g["gpu_name"])
            if profile is None:profile=ri
            if ri!=profile:raise ValueError("Mixed refit hardware/software.")
            ps=checked_predictions(folder,r,parts["validation"],bus)
            storms.extend({"seed":seed,**s} for s in ps)
            for policy in POLICIES:
                rows.append({"model":model,"seed":seed,"policy":policy,"architecture":case["model"],
                    "regime":case["regime"],"kind":case["kind"],"input_channels":r["input_channels"],
                    "parameter_count":g["parameter_count"],"fit_seconds":r["fit_seconds"],
                    "validation_inference_seconds":r["validation_inference_seconds"],
                    "feature_seconds":meta["feature_seconds"],**r[policy]})
            seen.add(key)
        provenance.append({"run":root.name,"seed":m["seed"],"manifest_sha256":sha256_file(p),
                           "gpu":m["cuda_visible_devices"],"elapsed_seconds":m["elapsed_seconds"]})
    if seen!=expected:raise ValueError(f"Missing expected model/seed refits: {sorted(expected-seen)}")
    df,summary,paired,paired_summary=aggregate(rows,choices)
    prior=pd.read_csv(REPORT/"summary-v1/per_seed_validation_metrics.csv")
    reference=[]
    for r in df[(df.regime=="all")&(df.kind=="fixed")&(df.policy=="default")].itertuples():
        old=prior[(prior.model==r.architecture)&(prior.seed==r.seed)&(prior.policy=="default")]
        if len(old)!=1:raise ValueError("Missing Phase 5C baseline.")
        v=float(old.AveragePrecision.iloc[0])
        reference.append({"model":r.architecture,"seed":r.seed,"phase5c_AP":v,"phase5d_AP":r.AveragePrecision,"delta_AP":r.AveragePrecision-v})
    result={"phase":"5D","dataset_id":identity["dataset_id"],"identity":identity,"selection_manifest_sha256":digest,
            "expected_model_seed_runs":len(expected),"observed_model_seed_runs":len(seen),"all_expected_model_seeds_complete":True,
            "regimes":choices["regimes"],"selected_mask":choices["selected_mask"],"inner_graph_fits":choices["inner_graph_fits"],
            "expected_studies":choices["expected_studies"],"selection":choices,"validation_summary":summary,
            "paired_deltas":paired_summary,"phase5c_fixed_replication":reference,"run_provenance":provenance,
            "runtime_profile":list(profile),"heldout_model_predictions_generated":False,
            "note":"Repeated validation selection only. Independent TPE settings may differ in parameters even at matched widths. Shared feature times displayed per applicable model, not summed. No quantum computational advantage or noise robustness claim."}
    with staged_directory(a.output_dir) as out:
        df.to_csv(out/"per_seed_validation_metrics.csv",index=False);pd.DataFrame(summary).to_csv(out/"validation_summary.csv",index=False)
        pd.DataFrame(storms).to_csv(out/"validation_storm_metrics.csv",index=False)
        paired.to_csv(out/"paired_deltas.csv",index=False);pd.DataFrame(paired_summary).to_csv(out/"paired_summary.csv",index=False)
        pd.DataFrame(reference).to_csv(out/"phase5c_fixed_replication.csv",index=False)
        write_json(out/"summary.json",result)
        write_json(out/"summary_manifest.json",{"phase":"5D","identity":identity,"complete":True,
            "file_sha256":{p.name:sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}})
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET)
    for name in ("mask-root","tuning-root","selection","runs-root","output-dir"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    try:
        s=summarize(a);print(json.dumps({k:s[k] for k in ("dataset_id","expected_model_seed_runs","observed_model_seed_runs",
            "all_expected_model_seeds_complete","inner_graph_fits","regimes")},indent=2))
    except (ValueError,RuntimeError,OSError,KeyError,ImportError,TypeError,AttributeError,AssertionError) as e:
        print(f"Phase 5D summary failed: {e}",file=sys.stderr);return 1
    return 0

if __name__=="__main__":raise SystemExit(main())
