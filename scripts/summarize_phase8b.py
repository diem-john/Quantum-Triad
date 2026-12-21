"""Verify, aggregate and compare the complete frozen Gate 8B sweep."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,verify_inventory
from scripts.run_phase8b import (context,require_pilot,manifest,ARCHIVE,ARCHIVE5C,DATASET,POLICIES,checked)
from src.phase8b_noise import MODELS,SEEDS,conditions
from src.phase2_data import sha256_file
from src.classical_baselines import evaluate_scores

MEASURES=("AveragePrecision","AUROC","F1","F2","Rec","Pre","Acc","Specificity","BalancedAcc","Brier")
CLASSICAL=("stgnn_angle","stgnn_rbf32","stgnn_product32","stgnn_rbf16","stgnn_angle_rbf32",
    "stgnn_angle_product32","stgnn_angle_rbf16","stgnn_angle_sine","stgnn_angle_sine_rbf32")
A_REFS=("qstgnn_angle_a__all__fixed","qstgnn_angle_a__all__bo")
MATCHED={"qstgnn_b32":"stgnn_rbf32","qstgnn_angle_b32":"stgnn_angle_rbf32","qstgnn_angle_ab32":"stgnn_angle_sine_rbf32"}

def check_metrics(row,actual):
    for k,v in actual.items():
        if v is None:
            if not pd.isna(row[k]):raise ValueError(f"Expected undefined metric: {k}")
        elif isinstance(v,str):
            if row[k]!=v:raise ValueError(f"Metric mismatch: {k}")
        elif not np.isclose(row[k],v,atol=1e-10,rtol=0):
            raise ValueError(f"Metric mismatch: {k}")

def summarize(a):
    git=clean_commit();parts,_,bus,identity,gate,_,_=context(a.dataset)
    if a.output_dir.exists():raise FileExistsError(f"Refusing to overwrite: {a.output_dir}")
    pdigest=require_pilot(a.pilot,identity,git);val=parts["validation"]
    reference=pd.read_csv(ARCHIVE5C/"summary-v1/per_seed_validation_metrics.csv",float_precision="round_trip").rename(columns={"decision_policy":"policy"})
    a_reference=pd.read_csv(ARCHIVE/"summary-v1/per_seed_means.csv",float_precision="round_trip")
    aq=a_reference.set_index(["model","policy","profile","shots","seed"])
    ref=reference.set_index(["model","seed","policy"])
    frames=[];storm_frames=[];stats=[];provenance=[]
    cases=conditions();expected={(c["id"],n,p) for c in cases for n in MODELS for p in POLICIES}
    for seed in SEEDS:
        path=a.runs_root/f"s{seed}"
        m=read_json(path/"run_manifest.json");verify_inventory(path,"run_manifest.json",m)
        if (m["phase"]!="8B" or m["stage"]!="sweep" or not m["complete"] or m["seed"]!=seed
            or m["identity"]!=identity or m["git"]!=git or m["pilot_sha256"]!=pdigest
            or m["source_run_sha256"]!=gate["phase5c_run_manifest_sha256"][str(seed)]
            or m["prediction_partitions"]!=["validation"] or m["model_fit_performed"] or m["threshold_selection_performed"]
            or m["heldout_model_predictions_generated"] or set(m["original_ideal_replication"])!=set(MODELS)):
            raise ValueError("Sweep manifest provenance mismatch.")
        f=pd.read_csv(path/"condition_metrics.csv",float_precision="round_trip")
        st=pd.read_csv(path/"storm_metrics.csv",float_precision="round_trip")
        fs=pd.read_csv(path/"feature_stats.csv",float_precision="round_trip")
        if (len(f)!=len(expected) or set(zip(f.id,f.model,f.policy))!=expected or set(f.seed)!={seed}
            or len(fs)!=len(cases) or set(fs.id)!={c["id"] for c in cases} or set(fs.seed)!={seed}
            or len(st)!=len(expected)*len(set(val.storm_id)) or set(st.seed)!={seed}):
            raise ValueError("Missing or duplicate condition, storm or feature records.")
        fi=f.set_index(["id","model","policy"]);si=st.set_index(["id","model","policy","storm_id"])
        if not fi.index.is_unique or not si.index.is_unique:raise ValueError("Duplicate metric records.")
        with np.load(path/"scores.npz",allow_pickle=False) as z:
            for k,v in (("snapshot_id",val.snapshot_id.astype(str)),("storm_id",val.storm_id.astype(str)),("bus_id",bus),
                        ("labels",val.y),("cases",np.asarray([c["id"] for c in cases])),("models",np.asarray(MODELS))):
                if not np.array_equal(z[k],v):raise ValueError(f"Prediction alignment mismatch: {k}")
            scores=z["scores"]
        if scores.shape!=(len(cases),len(MODELS),*val.y.shape):raise ValueError("Unexpected score tensor.")
        for i,c in enumerate(cases):
            for j,n in enumerate(MODELS):
                for pol in POLICIES:
                    th=float(ref.loc[(n,seed,pol),"threshold"]);row=fi.loc[(c["id"],n,pol)]
                    for k in ("profile","shots","replicate"):
                        if row[k]!=c[k]:raise ValueError("Condition specification mismatch.")
                    check_metrics(row,evaluate_scores(val.y,scores[i,j],th,"probability"))
                    for storm in sorted(set(val.storm_id)):
                        mask=val.storm_id==storm
                        check_metrics(si.loc[(c["id"],n,pol,str(storm))],evaluate_scores(val.y[mask],scores[i,j][mask],th,"probability"))
        frames.append(f);storm_frames.append(st);stats.append(fs)
        provenance.append(dict(seed=seed,run_manifest_sha256=sha256_file(path/"run_manifest.json"),ideal=m["original_ideal_replication"]))
    full=pd.concat(frames,ignore_index=True);storm=pd.concat(storm_frames,ignore_index=True);features=pd.concat(stats,ignore_index=True)
    # Average shot replicates within each model seed before across-seed aggregation.
    grouping=["model","policy","profile","shots"]
    by_seed=full.groupby(grouping+["seed"],as_index=False)[list(MEASURES)].mean()
    shot_sd=full[full.shots>0].groupby(grouping+["seed"],as_index=False)[list(MEASURES)].std()
    summary=by_seed.groupby(grouping)[list(MEASURES)].agg(["mean","std"]).reset_index()
    summary.columns=["_".join(c).strip("_") for c in summary.columns]
    baseline=by_seed[by_seed.profile=="ideal"].query("shots == 0").set_index(["model","policy","seed"])
    deltas=[]
    for r in by_seed.to_dict("records"):
        model,pol,seed=r["model"],r["policy"],r["seed"]
        keys={k:r[k] for k in grouping+["seed"]}
        for control in ("frozen_ideal",*CLASSICAL,*A_REFS):
            if control=="frozen_ideal":b=baseline.loc[(model,pol,seed)]
            elif control in A_REFS:b=aq.loc[(control,pol,r["profile"],r["shots"],seed)]
            else:b=ref.loc[(control,seed,pol)]
            deltas.append({**keys,"control":control,**{f"delta_{k}":r[k]-b[k] for k in MEASURES}})
    paired=pd.DataFrame(deltas)
    delta_cols=[f"delta_{k}" for k in MEASURES]
    ps=paired.groupby(grouping+["control"])[delta_cols].agg(["mean","std"]).reset_index()
    ps.columns=["_".join(c).strip("_") for c in ps.columns]
    with staged_directory(a.output_dir) as out:
        for name,frame in (("per_condition_metrics",full),("storm_metrics",storm),("feature_stats",features),
            ("per_seed_means",by_seed),("within_seed_shot_sd",shot_sd),("condition_summary",summary),
            ("paired_deltas",paired),("paired_summary",ps),("classical_reference",reference[reference.model.isin(CLASSICAL)]),("phase8a_reference",a_reference)):
            frame.to_csv(out/f"{name}.csv",index=False)
        s=dict(dataset_id=identity["dataset_id"],complete=True,expected_model_condition_seed_runs=153,
            observed_model_condition_seed_runs=len(full)//2,policy_rows=len(full),storm_rows=len(storm),
            cases_per_seed=17,exact_profiles=5,shot_conditions=12,seeds=list(SEEDS),models=list(MODELS),
            shot_replicates_averaged_within_seed=True,thresholds_frozen=True,heldout_model_predictions_generated=False,
            strongest_phase5c_fixed_classical="stgnn_rbf32",matched_controls=MATCHED,noisy_a_references=list(A_REFS),run_provenance=provenance)
        write_json(out/"summary.json",s)
        write_json(out/"run_manifest.json",manifest(out,"summary",identity,git,complete=True,pilot_sha256=pdigest,
            prediction_partitions=["validation"],run_provenance=provenance))
    print(json.dumps(s,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET);p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--runs-root",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    try:summarize(a);return 0
    except Exception as exc:
        print(f"Phase 8B summary failed: {type(exc).__name__}: {exc}",file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
