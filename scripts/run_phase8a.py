"""Gate 8A: training-only parity/runtime pilot, immutable validation sweeps."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,inventory,verify_inventory,versions
from scripts.run_phase5d import context as prior_context
from src.classical_baselines import evaluate_scores
from src.phase2_data import sha256_file
from src.phase4_features import rows_of
from src.phase5b_screen import a_exact
from src.phase5c_features import A
from src.phase8a_noise import (profiles,conditions,probabilities,physicality,density,readout,
    expectation,shot_expectation,reference_probs,ZERO,MODELS,SEEDS)

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase8a.json"
ARCHIVE=ROOT/"docs/validation/phase5d/workstation-optimization-v1"
POLICIES=("default","validation_selected")
BASE=Path("artifacts/phase5d")
DATASET=Path("artifacts/phase2/candidate-v3")
ATOL=1e-5

def checked(path,digest):
    if sha256_file(path)!=digest:raise ValueError(f"Approved checksum mismatch: {path}")
    return read_json(path)

def context(dataset):
    _,_,parts,edges,bus_ids,_,old=prior_context(dataset)
    gate=read_json(GATE)
    if (gate["gate"]!="8A" or gate["status"]!="approved" or gate["dataset_id"]!=old["dataset_id"]
        or gate["risk_threshold"]!=.43 or gate["expected_model_condition_seed_runs"]!=len(conditions())*len(MODELS)*len(SEEDS)):
        raise ValueError("Gate 8A approval missing or mismatched.")
    root=ARCHIVE/"summary-v1"
    m=checked(root/"summary_manifest.json",gate["phase5d_summary_manifest_sha256"])
    verify_inventory(root,"summary_manifest.json",m)
    s=read_json(root/"summary.json")
    if (m["identity"]!=old or not m["complete"] or s["identity"]!=old
        or not s["all_expected_model_seeds_complete"] or s["observed_model_seed_runs"]!=24
        or s["selected_mask"]!=[1,1,1,1] or s["regimes"]!={"all":[1,1,1,1]}
        or s["selection_manifest_sha256"]!=gate["phase5d_selection_manifest_sha256"]):
        raise ValueError("Accepted Phase 5D summary changed.")
    sel=ARCHIVE/"selection-v1"
    sm=checked(sel/"run_manifest.json",gate["phase5d_selection_manifest_sha256"])
    verify_inventory(sel,"run_manifest.json",sm)
    for seed in SEEDS:
        r=checked(ARCHIVE/"runs"/f"s{seed}"/"run_manifest.json",gate["phase5d_run_manifest_sha256"][str(seed)])
        if not r["complete"] or r["failures"] or r["seed"]!=seed or r["identity"]!=old or r["selection_manifest_sha256"]!=gate["phase5d_selection_manifest_sha256"] or r["heldout_model_predictions_generated"]:
            raise ValueError("Accepted refit evidence changed.")
    return parts,edges,bus_ids,{**old,"gate8a_sha256":sha256_file(GATE),
        "phase5d_summary_manifest_sha256":gate["phase5d_summary_manifest_sha256"],
        "phase5d_selection_manifest_sha256":gate["phase5d_selection_manifest_sha256"]},gate

def manifest(out,stage,identity,git,**info):
    return dict(phase="8A",stage=stage,identity=identity,git=git,created_utc=datetime.now(timezone.utc).isoformat(),
        packages=versions(),cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        model_fit_performed=False,threshold_selection_performed=False,heldout_model_predictions_generated=False,
        **info,file_sha256=inventory(out,"run_manifest.json"))

def pilot(a):
    git=clean_commit()
    parts,_,_,identity,gate=context(a.dataset)
    train=np.unique(rows_of(parts["train"].X_angle),axis=0)
    val_rows=rows_of(parts["validation"].X_angle)
    unique_count=len(np.unique(val_rows,axis=0)) # count geometry only; no feature evaluation
    rng=np.random.default_rng(8501)
    rows=train[rng.choice(len(train),128,replace=False)]
    reports=[];seconds=[];shot_seconds=[]
    with threadpool_limits(limits=a.threads):
        for seed in SEEDS:
            for name,rates in profiles().items():
                start=perf_counter();p=probabilities(rows,seed,rates);elapsed=perf_counter()-start
                rho=density(rows[:2],seed,rates);phys=physicality(rho)
                ref=reference_probs(rows[:2],seed,rates)
                err=float(np.max(abs(p[:2]-ref)))
                density_err=float(np.max(abs(p[:2]-readout(np.diagonal(rho,axis1=1,axis2=2).real,rates[-1]))))
                ideal_err=float(np.max(abs(expectation(p)-a_exact(rows,A,seed)))) if name=="ideal" else None
                if max(err,density_err,ideal_err or 0)>ATOL:raise ValueError(f"Noise parity failed {seed} {name}")
                reports.append(dict(seed=seed,profile=name,probability_max_abs_error=err,density_max_abs_error=density_err,
                    ideal_expectation_max_abs_error=ideal_err,seconds=elapsed,**phys))
                seconds.append(elapsed)
                if name in ("ideal","moderate"):
                    expanded=p[np.arange(len(val_rows))%len(p)]
                    for c in conditions():
                        if c["shots"] and c["profile"]==name:
                            start=perf_counter();shot_expectation(expanded,seed,name,c["shots"],c["replicate"])
                            shot_seconds.append(perf_counter()-start)
    # Conservative SERIAL estimate across all seeds; parallelism is not assumed.
    projected=2*(sum(seconds)*max(1,unique_count/len(rows))+sum(shot_seconds)+312*.5)+60
    passed=projected <= gate["max_projected_serial_seconds"]
    with staged_directory(a.output_dir) as out:
        pd.DataFrame(reports).to_csv(out/"parity.csv",index=False)
        write_json(out/"profiles.json",{n:dict(zip(("depol1","depol2","amplitude","phase","readout"),r)) for n,r in profiles().items()})
        write_json(out/"conditions.json",conditions())
        write_json(out/"run_manifest.json",manifest(out,"pilot",identity,git,complete=passed,within_budget=passed,
            parity_passed=True,training_rows=128,reference_rows_per_profile_seed=2,validation_geometry_unique_rows=unique_count,
            validation_geometry_occurrences=len(val_rows),threads=a.threads,projected_serial_seconds=projected,
            maximum_serial_seconds=gate["max_projected_serial_seconds"],prediction_partitions=[]))
    print(json.dumps(dict(parity_passed=True,projected_serial_seconds=projected,within_budget=passed),indent=2))
    return passed

def require_pilot(root,identity,git):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="8A" or m["stage"]!="pilot" or m["identity"]!=identity or m["git"]!=git
        or not m["complete"] or not m["within_budget"] or not m["parity_passed"] or m["prediction_partitions"]):
        raise ValueError("Current successful training-only pilot required.")
    if read_json(root/"conditions.json")!=conditions():raise ValueError("Pilot condition roster changed.")
    p=pd.read_csv(root/"parity.csv")
    if len(p)!=84 or set(zip(p.seed,p.profile))!={(s,n) for s in SEEDS for n in profiles()} or (p.probability_max_abs_error>ATOL).any():
        raise ValueError("Incomplete pilot parity.")
    return sha256_file(root/"run_manifest.json")

def source_run(root,seed,gate):
    r=root/"runs"/f"s{seed}"
    digest=gate["phase5d_run_manifest_sha256"][str(seed)]
    m=checked(r/"run_manifest.json",digest)
    verify_inventory(r,"run_manifest.json",m)
    return r,m,digest

def frozen_model(root,result,device,edges):
    import torch
    from src.stgnn import SpatiotemporalGNN
    path=root/"models"/result["model"]/"model.pt"
    a=torch.load(path,map_location="cpu",weights_only=True)
    if (a["phase5d_case"]!=result["case"] or a["feature_transform"]!=result["feature_transform"]
        or a["seed"]!=result["seed"] or a["architecture"]["in_channels"]!=8
        or a["phase5d_case"]["mask"]!=[1,1,1,1]):
        raise ValueError("Unexpected frozen checkpoint representation.")
    model=SpatiotemporalGNN(**a["architecture"]).to(device)
    model.load_state_dict(a["state_dict"],strict=True);model.eval()
    mean=a["scaler_mean"].numpy();scale=a["scaler_scale"].numpy()
    if mean.shape!=(8,) or scale.shape!=(8,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("Invalid frozen training scaler.")
    return model,mean,scale,result["case"]["params"]["batch_size"]

def predict(frozen,features,y,edges,device):
    import torch
    from src.phase3_graph import _predict,_sync
    model,mean,scale,batch=frozen
    start=perf_counter()
    x=features.copy().reshape(-1,8)
    # Match StandardScaler.transform's two float32 in-place operations.
    x-=mean;x/=scale
    x=np.ascontiguousarray(x.reshape(features.shape).transpose(0,1,3,2),dtype=np.float32)
    scores,_=_predict(model,torch.from_numpy(x),torch.tensor(y,dtype=torch.float32),edges,batch,device)
    _sync(device)
    return scores,perf_counter()-start

def check_ideal(root,result,scores,val,bus_ids):
    p=pd.read_csv(root/"models"/result["model"]/"validation_predictions.csv")
    for field,expected in (("snapshot_id",np.repeat(val.snapshot_id,len(bus_ids))),
        ("storm_id",np.repeat(val.storm_id,len(bus_ids))),("bus_id",np.tile(bus_ids,len(val.y))),("label",val.y.ravel())):
        if not np.array_equal(p[field].astype(str),np.asarray(expected).astype(str)):raise ValueError(f"Original prediction alignment: {field}")
    orig=p.score.to_numpy();new=scores.ravel().astype(float)
    error=float(np.max(abs(orig-new)));aperr=0.;disagreements={}
    if error>ATOL:raise ValueError(f"Frozen ideal score mismatch: {error}")
    for policy in POLICIES:
        ref=result[policy];th=ref["threshold"]
        actual=evaluate_scores(val.y,scores,th,"probability")
        aperr=max(aperr,abs(actual["AveragePrecision"]-ref["AveragePrecision"]))
        if aperr>1e-4 or abs(actual["AUROC"]-ref["AUROC"])>1e-4:
            raise ValueError("Frozen ideal ranking metrics changed.")
        diff=(new>=th)!=(orig>=th)
        if (np.abs(orig[diff]-th)>ATOL).any() or diff.sum()>2:raise ValueError("Excessive ideal decision mismatches.")
        disagreements[policy]=int(diff.sum())
    return dict(score_max_abs_error=error,ap_max_abs_error=aperr,boundary_disagreements=disagreements)

def sweep(a):
    git=clean_commit()
    parts,edges,bus_ids,identity,gate=context(a.dataset)
    digest=require_pilot(a.pilot,identity,git)
    source,m,sd=source_run(a.phase5d,a.seed,gate)
    # Full checkpoint/selection artifacts stay local; archived hashes bind them.
    selected=checked(a.phase5d/"selection-v1"/"run_manifest.json",gate["phase5d_selection_manifest_sha256"])
    verify_inventory(a.phase5d/"selection-v1","run_manifest.json",selected)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase3_graph import _seed
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("GPU required; no fallback.")
    device=torch.device("cuda:0" if a.device=="cuda" else "cpu")
    _seed(a.seed,a.threads)
    edges=torch.tensor(edges,dtype=torch.long,device=device)
    val=parts["validation"];angles=val.X_angle
    rows,inverse=np.unique(rows_of(angles),axis=0,return_inverse=True)
    inverse=inverse.reshape(-1)
    results={r["model"]:r for r in m["results"] if r["model"] in MODELS}
    if set(results)!=set(MODELS):raise ValueError("Missing frozen model.")
    frozen={n:frozen_model(source,results[n],device,edges) for n in MODELS}
    metrics=[];storms=[];stats=[];checks={};scores_store=[];cache={};ideal_z=None
    start=perf_counter()
    with threadpool_limits(limits=a.threads), staged_directory(a.output_dir) as out:
        for c in conditions():
            t=perf_counter();profile=c["profile"]
            if not c["shots"]:
                p=probabilities(rows,a.seed,profiles()[profile])
                if profile in ("ideal","moderate"):cache[profile]=p
                z=expectation(p)[inverse]
            else:
                z=shot_expectation(cache[profile][inverse],a.seed,profile,c["shots"],c["replicate"])
            if ideal_z is None:ideal_z=z.copy()
            x=np.concatenate([angles,z.reshape(angles.shape)],axis=-1).astype(np.float32)
            secs=perf_counter()-t
            stats.append({**c,"seed":a.seed,"feature_seconds":secs,"unique_rows":len(rows),
                "occurrences":len(inverse),"mean_abs_feature_error":float(np.mean(abs(z-ideal_z))),
                "rmse_feature_error":float(np.sqrt(np.mean((z-ideal_z)**2)))})
            pair=[]
            for name in MODELS:
                result=results[name]
                scores,inf=predict(frozen[name],x,val.y,edges,device);pair.append(scores)
                if c["id"]=="ideal":checks[name]=check_ideal(source,result,scores,val,bus_ids)
                for pol in POLICIES:
                    th=result[pol]["threshold"]
                    metrics.append({**c,"seed":a.seed,"model":name,"policy":pol,"inference_seconds":inf,
                                    **evaluate_scores(val.y,scores,th,"probability")})
                    for storm in sorted(set(val.storm_id)):
                        ix=val.storm_id==storm
                        storms.append({**c,"seed":a.seed,"model":name,"policy":pol,"storm_id":str(storm),
                            "snapshots":int(ix.sum()),**evaluate_scores(val.y[ix],scores[ix],th,"probability")})
            scores_store.append(pair)
            print(f"seed {a.seed} {c['id']}: {metrics[-3]['AveragePrecision']:.6f}, {metrics[-1]['AveragePrecision']:.6f}",flush=True)
        pd.DataFrame(metrics).to_csv(out/"condition_metrics.csv",index=False)
        pd.DataFrame(storms).to_csv(out/"storm_metrics.csv",index=False)
        pd.DataFrame(stats).to_csv(out/"feature_stats.csv",index=False)
        np.savez_compressed(out/"scores.npz",scores=np.asarray(scores_store),labels=val.y,
             snapshot_id=val.snapshot_id.astype(str),storm_id=val.storm_id.astype(str),bus_id=bus_ids,
             cases=np.asarray([c["id"] for c in conditions()]),models=np.asarray(MODELS))
        if clean_commit()!=git:raise ValueError("Source changed during sweep.")
        write_json(out/"run_manifest.json",manifest(out,"sweep",identity,git,complete=True,seed=a.seed,
            pilot_sha256=digest,source_run_sha256=sd,device=str(device),
            gpu_name=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
            original_ideal_replication=checks,condition_count=len(conditions()),models=list(MODELS),
            prediction_partitions=["validation"],feature_engine="numpy_cpu_exact_density_and_joint_multinomial",
            elapsed_seconds=perf_counter()-start))
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="stage",required=True)
    for name in ("pilot","sweep"):
        s=sub.add_parser(name);s.add_argument("--dataset",type=Path,default=DATASET)
        s.add_argument("--threads",type=int,default=2);s.add_argument("--output-dir",type=Path,required=True)
        if name=="sweep":
            s.add_argument("--pilot",type=Path,required=True);s.add_argument("--phase5d",type=Path,default=BASE)
            s.add_argument("--seed",type=int,choices=SEEDS,required=True);s.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    try:
        if a.output_dir.exists():raise FileExistsError(f"Refusing to overwrite: {a.output_dir}")
        if a.threads<1:raise ValueError("Positive threads required.")
        return 0 if (pilot(a) if a.stage=="pilot" else sweep(a)) else 2
    except Exception as exc:
        print(f"Phase 8A failed: {type(exc).__name__}: {exc}",file=sys.stderr)
        return 1
if __name__=="__main__":raise SystemExit(main())
