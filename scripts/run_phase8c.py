"""Gate 8C: verified validation evidence, paired cluster bootstrap, freeze candidate roster."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scripts.run_phase4_quantum import clean_commit,verify_inventory,read_json
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase8a import ARCHIVE as ARCHIVE5D
from scripts.run_phase8b import ROOT,ARCHIVE as ARCHIVE8A,ARCHIVE5C,context,manifest,checked,DATASET
from src.phase8a_noise import conditions as conditions_a,MODELS as MODELS_A
from src.phase8b_noise import conditions as conditions_b,MODELS as MODELS_B
from src.classical_baselines import evaluate_scores
from src.phase2_data import sha256_file
from src.phase8c_analysis import *

ARCHIVE8B=ROOT/"docs/validation/phase8b/workstation-noise-v1"
GATE=ROOT/"configs/approved_phase8c.json"

def csv(path):return pd.read_csv(path,float_precision="round_trip")

def accepted_archive(gate):
    m=checked(ARCHIVE8B/"archive_index.json",gate["phase8b_archive_index_sha256"])
    verify_inventory(ARCHIVE8B,"archive_index.json",m)
    for kind in ("pilot","summary"):
        checked(ARCHIVE8B/f"{kind}-v1/run_manifest.json",gate[f"phase8b_{kind}_manifest_sha256"])
    for seed in SEEDS:
        checked(ARCHIVE8B/f"runs-v1/s{seed}/run_manifest.json",gate["phase8b_run_manifest_sha256"][str(seed)])
    return m

def summary(root,phase,gate):
    p=root/"summary-v1";m=checked(p/"run_manifest.json",gate[f"phase8{phase.lower()}_summary_manifest_sha256"])
    verify_inventory(p,"run_manifest.json",m);s=read_json(p/"summary.json")
    n=312 if phase=="A" else 153
    if (m["phase"]!="8"+phase or not m["complete"] or m["prediction_partitions"]!=["validation"]
        or m["model_fit_performed"] or m["threshold_selection_performed"] or m["heldout_model_predictions_generated"]
        or s["dataset_id"]!=gate["dataset_id"] or not s["complete"] or not s["thresholds_frozen"]
        or s["observed_model_condition_seed_runs"]!=n or s["policy_rows"]!=2*n or s["storm_rows"]!=42*n):
        raise ValueError("Frozen summary lineage mismatch")
    f=csv(p/"per_condition_metrics.csv");st=csv(p/"storm_metrics.csv");by=csv(p/"per_seed_means.csv")
    keys=["model","policy","profile","shots","seed"]
    x=f.groupby(keys)[list(MEASURES)].mean().sort_index()
    if len(f)!=2*n or len(st)!=42*n or not x.index.equals(by.set_index(keys).sort_index().index):
        raise ValueError("Incomplete condition rows")
    np.testing.assert_allclose(x,by.set_index(keys)[list(MEASURES)].sort_index(),atol=1e-12,rtol=0)
    return m,f,st,by

def classical(root,gate,phase):
    p=root/"summary-v1";m=checked(p/"summary_manifest.json",gate[f"phase5{phase.lower()}_summary_manifest_sha256"])
    verify_inventory(p,"summary_manifest.json",m)
    f=csv(p/"per_seed_validation_metrics.csv").rename(columns={"decision_policy":"policy"})
    st=csv(p/"validation_storm_metrics.csv")
    models=CONTROLS5D if phase=="D" else CONTROLS5C
    f=f[f.model.isin(models)].copy();st=st[st.model.isin(models)].copy()
    if "policy" in st:st=st[st.policy=="validation_selected"].copy()
    elif "decision_policy" in st:st=st[st.decision_policy=="validation_selected"].copy()
    if len(f)!=len(models)*6 or len(st)!=len(models)*3*21:raise ValueError("Classical reference incomplete")
    return f,st

def tables(a,b,c,d):
    """Consolidated summary; fixed classical controls recorded once, noise exempt."""
    frames=[a[3],b[3]]
    for f,_ in (c,d):
        frames.append(f.assign(profile="ideal",shots=0)[["model","policy","profile","shots","seed",*MEASURES]])
    seed=pd.concat(frames,ignore_index=True);agg=summarize_conditions(seed)
    if seed.duplicated(["model","policy","profile","shots","seed"]).any():raise ValueError("Duplicate seed rows")
    storms=pd.concat([a[2].query("policy=='validation_selected'"),b[2].query("policy=='validation_selected'"),
        c[1].assign(profile="ideal",shots=0),d[1].assign(profile="ideal",shots=0)],ignore_index=True)
    return seed,agg,macro_pairs(storms,comparisons())

def verify_sweep(root,phase,seed,gate,sm,val,bus):
    r=root/"runs-v1"/f"s{seed}"
    m=checked(r/"run_manifest.json",gate[f"phase8{phase.lower()}_run_manifest_sha256"][str(seed)])
    verify_inventory(r,"run_manifest.json",m)
    if (m["identity"]!=sm["identity"] or m["git"]!=sm["git"] or m["pilot_sha256"]!=sm["pilot_sha256"]
        or m["seed"]!=seed or m["phase"]!="8"+phase or not m["complete"] or m["prediction_partitions"]!=["validation"]
        or m["heldout_model_predictions_generated"] or m["model_fit_performed"] or m["threshold_selection_performed"]):
        raise ValueError("Sweep provenance mismatch")
    cases,models=(conditions_a(),MODELS_A) if phase=="A" else (conditions_b(),MODELS_B)
    with np.load(r/"scores.npz",allow_pickle=False) as z:
        for k,v in (("snapshot_id",val.snapshot_id.astype(str)),("storm_id",val.storm_id.astype(str)),
            ("bus_id",bus),("labels",val.y),("models",np.asarray(models)),("cases",np.asarray([c["id"] for c in cases]))):
            if not np.array_equal(z[k],v):raise ValueError(f"Score alignment mismatch: {k}")
        scores=z["scores"]
    if scores.shape!=(len(cases),len(models),*val.y.shape):raise ValueError("Score shape mismatch")
    return cases,models,scores

def classical_scores(root,phase,seed,prior,val,bus,metrics):
    p=root/"runs"/f"s{seed}"
    m=checked(p/"run_manifest.json",prior[f"phase5{phase.lower()}_run_manifest_sha256"][str(seed)])
    verify_inventory(p,"run_manifest.json",m)
    if m["heldout_model_predictions_generated"] or not m["complete"] or m["seed"]!=seed:raise ValueError("Classical source mismatch")
    for name in (CONTROLS5D if phase=="D" else CONTROLS5C):
        q=csv(p/"models"/name/"validation_predictions.csv")
        for field,expected in (("snapshot_id",np.repeat(val.snapshot_id,len(bus))),("storm_id",np.repeat(val.storm_id,len(bus))),
            ("bus_id",np.tile(bus,len(val.y))),("label",val.y.ravel())):
            if not np.array_equal(q[field].astype(str),np.asarray(expected).astype(str)):raise ValueError("Classical score alignment")
        if set(q.partition)!={"validation"} or set(q.model)!={name}:raise ValueError("Unexpected prediction partition")
        row=metrics.query("model==@name and seed==@seed and policy=='validation_selected'").iloc[0]
        yield name,q.score.to_numpy(),row
        if not np.array_equal(q.selected_prediction,(q.score>=row.threshold).astype(int)):raise ValueError("Frozen decision mismatch")

def validate_scores(val,s,row):
    measured=evaluate_scores(val.y,np.asarray(s).reshape(val.y.shape),float(row.threshold),"probability")
    for k in MEASURES:
        if not np.isclose(measured[k],row[k],atol=1e-10,rtol=0):raise ValueError(f"Score/summary mismatch {row.model}: {k}")

def pooled(a,b,c,d,roots,gate,prior,val,bus):
    storms,g=np.unique(np.repeat(val.storm_id,len(bus)),return_inverse=True)
    if len(storms)!=21:raise ValueError("Unexpected validation storm count")
    weights=np.vstack((np.ones((1,len(storms)),dtype=int),draws(len(storms))))
    cache={}
    for seed in SEEDS:
        for phase,root,data in (("A",roots[0],a),("B",roots[1],b)):
            cases,models,scores=verify_sweep(root,phase,seed,gate,data[0],val,bus)
            for i,case in enumerate(cases):
                key=(case["profile"],case["shots"])
                if key not in BOOT_CASES:continue
                for j,name in enumerate(models):
                    f=data[1];row=f[(f.model==name)&(f.seed==seed)&(f.id==case["id"])&(f.policy=="validation_selected")]
                    if len(row)!=1:raise ValueError("Missing frozen condition metric")
                    row=row.iloc[0];s=scores[i,j]
                    validate_scores(val,s,row)
                    ar=weighted_ap_f2(val.y,s,row.threshold,g,weights)
                    cache.setdefault((name,*key),{}).setdefault(seed,[]).append(ar)
        for phase,root,data in (("C",roots[2],c),("D",roots[3],d)):
            for name,s,row in classical_scores(root,phase,seed,prior,val,bus,data[0]):
                validate_scores(val,s,row)
                cache.setdefault((name,"ideal",0),{}).setdefault(seed,[]).append(weighted_ap_f2(val.y,s,row.threshold,g,weights))
        print(f"Verified raw scores and bootstrap seed {seed}",flush=True)
    out=[]
    for key in BOOT_CASES:
        for model,control in comparisons():
            x=aggregate_draws(cache[(model,*key)])
            y=aggregate_draws(cache[(control,*(key if control in MODELS else ("ideal",0)))])
            for i,metric in enumerate(("pooled_AP","pooled_F2")):
                delta=x[:,i]-y[:,i]
                out.append(dict(model=model,control=control,profile=key[0],shots=key[1],metric=metric,
                    storms=len(storms),**interval(delta[0],delta[1:])))
    return pd.DataFrame(out)

def build_selection(phase5d,prior):
    """Bind each approved candidate/seed to its original frozen threshold and checkpoint."""
    refs=csv(phase5d/"summary-v1/per_seed_validation_metrics.csv")
    roster=[AF,ABO,*CONTROLS5D]
    selected=refs[(refs.policy=="validation_selected") & refs.model.isin(roster)]
    index=selected.set_index(["seed","model"],verify_integrity=True)
    expected={(seed,name) for seed in SEEDS for name in roster}
    if set(index.index)!=expected:
        raise ValueError("Frozen candidate/seed threshold roster mismatch")
    sources={}
    for seed in SEEDS:
        m=checked(phase5d/"runs"/f"s{seed}/run_manifest.json",prior["phase5d_run_manifest_sha256"][str(seed)])
        sources[str(seed)]={}
        for name in roster:
            threshold=float(index.loc[(seed,name),"threshold"])
            if not np.isfinite(threshold):
                raise ValueError("Nonfinite frozen candidate threshold")
            sources[str(seed)][name]=dict(
                checkpoint_sha256=m["file_sha256"][f"models/{name}/model.pt"],
                threshold=threshold)
    return dict(primary_pooled_AP_candidate=ABO,secondary_lower_capacity_candidate=AF,
        classical_controls=list(CONTROLS5D),retained_candidates=roster,
        reason="approved validation-only roster; pooled and equal-storm endpoints both retained; no threshold or architecture retuning",
        sources=sources,calibration_authorized=False,heldout_authorized=False)

def run(args):
    start=perf_counter();git=clean_commit();parts,_,bus,identity,prior,_,_=context(args.dataset)
    gate=read_json(GATE);old=read_json(ROOT/"configs/approved_phase8a.json")
    if (gate["gate"]!="8C" or gate["status"]!="approved" or gate["dataset_id"]!=identity["dataset_id"]
        or gate["risk_threshold"]!=.43 or gate["bootstrap_draws"]!=N_BOOT or gate["bootstrap_seed"]!=BOOT_SEED):
        raise ValueError("8C authorization mismatch")
    accepted_archive(gate)
    a=summary(args.phase8a,"A",gate);b=summary(args.phase8b,"B",gate)
    if b[0]["identity"]!=identity or any(identity.get(k)!=v for k,v in a[0]["identity"].items()):raise ValueError("Noise dataset identity mismatch")
    prior={**prior,**old}
    # Phase5C and 5D have different original manifests, not current git SHA.
    c=classical(args.phase5c,prior,"C");d=classical(args.phase5d,prior,"D")
    seed,agg,macro=tables(a,b,c,d)
    boot=pooled(a,b,c,d,(args.phase8a,args.phase8b,args.phase5c,args.phase5d),gate,prior,parts["validation"],bus)
    resources=pd.concat([a[1],b[1]],ignore_index=True)
    resources=resources[resources.policy=="validation_selected"].groupby(["model","profile","shots"]).inference_seconds.agg(["mean","std"]).reset_index()
    fit=csv(args.phase5d/"summary-v1/per_seed_validation_metrics.csv").query("policy=='validation_selected'")[["model","seed","parameter_count","fit_seconds","feature_seconds","validation_inference_seconds"]]
    feat=pd.concat([csv(args.phase8a/"summary-v1/feature_stats.csv").assign(phase="8A"),
        csv(args.phase8b/"summary-v1/feature_stats.csv").assign(phase="8B")],ignore_index=True)
    with staged_directory(args.output_dir) as out:
        logical=pd.DataFrame([dict(branch="A",qubits=4,logical_1q=16,logical_2q=8,settings_per_occurrence=1,
            convention="Rot counted as one logical 1q gate; shared Z bitstrings"),
            dict(branch="B32",qubits=4,logical_1q=8,logical_2q=8,settings_per_occurrence=32,
            convention="per compute-uncompute pair; one setting per landmark")])
        logical["validation_occurrences"]=int(parts["validation"].X_angle.size//4)
        logical["logical_circuit_executions_at_8192_shots"]=logical.settings_per_occurrence*logical.validation_occurrences*8192
        logical.to_csv(out/"logical_resources.csv",index=False)
        for name,frame in (("per_seed_metrics",seed),("condition_summary",agg),("macro_storm_paired",macro),("pooled_storm_bootstrap",boot),
            ("reported_inference_seconds",resources),("reported_phase5d_fit_resources",fit),("reported_feature_resources",feat)):
            frame.to_csv(out/f"{name}.csv",index=False)
        selection=build_selection(args.phase5d,prior)
        write_json(out/"selection.json",selection)
        s=dict(complete=True,dataset_id=identity["dataset_id"],expected_noise_evaluations=465,
            macro_comparisons=len(macro),pooled_comparisons=len(boot),bootstrap_draws=N_BOOT,
            elapsed_seconds=perf_counter()-start,selection=selection,heldout_model_predictions_generated=False)
        write_json(out/"summary.json",s)
        m=manifest(out,"consolidation",{**identity,"gate8c_sha256":sha256_file(GATE)},git,complete=True,
            prediction_partitions=["validation"],raw_score_bootstrap_verified=True,
            calibration_performed=False,phase8a_summary_sha256=gate["phase8a_summary_manifest_sha256"],
            phase8b_summary_sha256=gate["phase8b_summary_manifest_sha256"]);m["phase"]="8C"
        if clean_commit()!=git:raise ValueError("Worktree changed during analysis")
        write_json(out/"run_manifest.json",m)
    print(json.dumps({k:v for k,v in s.items() if k!="selection"},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET)
    for n in ("phase8a","phase8b","phase5c","phase5d"):p.add_argument("--"+n,type=Path,default=Path("artifacts")/n)
    p.add_argument("--output-dir",type=Path,required=True);args=p.parse_args()
    try:
        if args.output_dir.exists():raise FileExistsError("Refusing to overwrite run")
        run(args);return 0
    except Exception as exc:
        print(f"Phase 8C failed: {type(exc).__name__}: {exc}");return 1
if __name__=="__main__":raise SystemExit(main())
