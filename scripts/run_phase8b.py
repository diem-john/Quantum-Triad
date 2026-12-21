"""Approved 8B: training-only B fidelity parity/runtime pilot and frozen B/AB sweep."""
from __future__ import annotations
import argparse,json,os,sys
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,verify_inventory
from scripts.run_phase8a import context as context8a,checked,manifest as manifest8a,DATASET,POLICIES,ATOL
from scripts.run_phase5c_graph import context as context5c
from scripts.run_phase5d import REPORT as ARCHIVE5C
from src.classical_baselines import evaluate_scores
from src.phase2_data import sha256_file
from src.phase4_features import rows_of
from src.phase5c_features import landmark_bank,MODELS as MODELS5C,width
from src.phase8a_noise import probabilities,expectation,shot_expectation,reference_probs as a_reference
from src.phase8b_noise import (MODELS,SEEDS,profiles,conditions,survival,direct_probabilities,reference_probs,
    forward_density,physicality,inverse_effect,effect_physicality,sample_survival,ZERO)

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase8b.json"
ARCHIVE=ROOT/"docs/validation/phase8a/workstation-noise-v1"
BASE=Path("artifacts/phase5c")

def accepted_8a(identity,gate):
    idx=checked(ARCHIVE/"archive_index.json",gate["phase8a_archive_index_sha256"])
    verify_inventory(ARCHIVE,"archive_index.json",idx)
    pm=checked(ARCHIVE/"pilot-v1/run_manifest.json",gate["phase8a_pilot_manifest_sha256"])
    verify_inventory(ARCHIVE/"pilot-v1","run_manifest.json",pm)
    m=checked(ARCHIVE/"summary-v1/run_manifest.json",gate["phase8a_summary_manifest_sha256"])
    # Original summary inventory lists full local evidence; all retained files
    # must match its hashes. Omitted large raw score/storm files stay local.
    for f in (ARCHIVE/"summary-v1").iterdir():
        if f.name!="run_manifest.json" and sha256_file(f)!=m["file_sha256"][f.name]:
            raise ValueError("Archived 8A summary evidence changed.")
    s=read_json(ARCHIVE/"summary-v1/summary.json")
    if (m["identity"]!=identity or pm["identity"]!=identity or not pm["parity_passed"] or not pm["within_budget"]
        or not m["complete"] or m["pilot_sha256"]!=gate["phase8a_pilot_manifest_sha256"]
        or not s["complete"] or s["observed_model_condition_seed_runs"]!=312 or s["policy_rows"]!=624
        or s["storm_rows"]!=13104 or not s["thresholds_frozen"] or s["heldout_model_predictions_generated"]):
        raise ValueError("Accepted 8A evidence incomplete.")
    for seed in SEEDS:
        digest=gate["phase8a_run_manifest_sha256"][str(seed)]
        r=checked(ARCHIVE/"runs-v1"/f"s{seed}"/"run_manifest.json",digest)
        if not r["complete"] or r["seed"]!=seed or r["identity"]!=identity or r["pilot_sha256"]!=m["pilot_sha256"]:
            raise ValueError("Accepted 8A sweep changed.")
        if not any(x["seed"]==seed and x["run_manifest_sha256"]==digest for x in s["run_provenance"]):
            raise ValueError("8A summary provenance changed.")

def context(dataset):
    parts,edges,bus,identity,_=context8a(dataset)
    gate=read_json(GATE)
    if (gate["gate"]!="8B" or gate["status"]!="approved" or gate["dataset_id"]!=identity["dataset_id"]
        or gate["risk_threshold"]!=.43 or gate["expected_model_condition_seed_runs"]!=len(MODELS)*len(SEEDS)*len(conditions())
        or gate["exact_profiles"]!=len(profiles()) or gate["shot_conditions"]!=len(conditions())-len(profiles())):
        raise ValueError("Gate 8B approval mismatch.")
    accepted_8a(identity,gate)
    _,base,_,_,_,identity5c=context5c(dataset)
    if any(identity.get(k)!=v for k,v in identity5c.items()):raise ValueError("Phase 5C identity mismatch.")
    root=ARCHIVE5C/"summary-v1"
    m=checked(root/"summary_manifest.json",gate["phase5c_summary_manifest_sha256"])
    verify_inventory(root,"summary_manifest.json",m)
    cm=checked(root/"cache_manifest.json",gate["phase5c_cache_manifest_sha256"])
    if m["identity"]!=identity5c or cm["identity"]!=identity5c or not m["complete"] or not cm["landmarks_train_only"]:
        raise ValueError("Phase 5C accepted cache mismatch.")
    ids,landmarks,_=landmark_bank(parts["train"])
    if ids.tolist()!=cm["landmark_indices"] or len(landmarks)!=32:
        raise ValueError("Frozen training landmark bank changed.")
    for seed in SEEDS:
        r=checked(ARCHIVE5C/"runs"/f"s{seed}"/"run_manifest.json",gate["phase5c_run_manifest_sha256"][str(seed)])
        if (r["identity"]!=identity5c or not r["complete"] or r["failures"] or r["seed"]!=seed
            or r["cache_manifest_sha256"]!=gate["phase5c_cache_manifest_sha256"] or r["heldout_model_predictions_generated"]):
            raise ValueError("Approved Phase 5C run changed.")
    return parts,edges,bus,{**identity,"gate8b_sha256":sha256_file(GATE),
        "phase8a_summary_manifest_sha256":gate["phase8a_summary_manifest_sha256"],
        "phase5c_cache_manifest_sha256":gate["phase5c_cache_manifest_sha256"]},gate,landmarks,base

def manifest(out,stage,identity,git,**info):
    m=manifest8a(out,stage,identity,git,**info);m["phase"]="8B";return m

def pilot(a):
    git=clean_commit();parts,_,_,identity,gate,landmarks,_=context(a.dataset)
    train=np.unique(rows_of(parts["train"].X_angle),axis=0)
    v=rows_of(parts["validation"].X_angle);n=len(np.unique(v,axis=0))
    rng=np.random.default_rng(8601);rows=train[rng.choice(len(train),128,replace=False)]
    pi=np.array([0,17,49,127]);li=np.array([0,11,21,31])
    records=[];maps=[];shots_times=[]
    with threadpool_limits(limits=a.threads):
        for name,rates in profiles().items():
            start=perf_counter();b=survival(rows,landmarks,rates);bt=perf_counter()-start
            direct=direct_probabilities(rows[pi],landmarks[li],rates)
            pl=reference_probs(rows[pi],landmarks[li],rates)
            dual=survival(rows[pi],landmarks[li],rates,force_density=True)
            direct_err=float(np.max(abs(dual.diagonal()-direct[:,0])))
            ref_err=float(np.max(abs(direct-pl)))
            fast_err=float(np.max(abs(b[pi,li]-dual.diagonal())))
            phys=physicality(forward_density(rows[pi],rates));eff=effect_physicality(inverse_effect(landmarks,rates))
            if max(direct_err,ref_err,fast_err)>ATOL:raise ValueError(f"Failed B parity: {name}")
            records.append(dict(profile=name,dual_vs_direct_error=direct_err,direct_vs_pennylane_error=ref_err,
                production_vs_dual_error=fast_err,feature_seconds=bt,**phys,**eff))
            for seed in SEEDS:
                start=perf_counter();p=probabilities(rows,seed,rates);at=perf_counter()-start
                err=float(np.max(abs(p[pi]-a_reference(rows[pi],seed,rates))))
                if err>ATOL:raise ValueError(f"Failed A parity: {name}/{seed}")
                maps.append(dict(seed=seed,profile=name,a_error=err,feature_seconds=at))
                if name in ("ideal","moderate"):
                    expanded=np.arange(len(v))%len(rows)
                    for c in conditions():
                        if c["profile"]==name and c["shots"]:
                            start=perf_counter()
                            shot_expectation(p[expanded],seed,name,c["shots"],c["replicate"])
                            sample_survival(b[expanded],seed,name,c["shots"],c["replicate"])
                            shots_times.append(perf_counter()-start)
    # B has identical landmarks and representation for all seeds, but each
    # worker computes its own features. Bound serial work conservatively.
    projected=2*((sum(x["feature_seconds"] for x in records)*3+sum(x["feature_seconds"] for x in maps))
        *max(1,n/len(rows))+sum(shots_times)+153*.5)+60
    passed=projected<=gate["max_projected_serial_seconds"]
    with staged_directory(a.output_dir) as out:
        pd.DataFrame(records).to_csv(out/"b_parity.csv",index=False)
        pd.DataFrame(maps).to_csv(out/"a_parity.csv",index=False)
        write_json(out/"conditions.json",conditions());write_json(out/"profiles.json",{k:list(r) for k,r in profiles().items()})
        write_json(out/"run_manifest.json",manifest(out,"pilot",identity,git,complete=passed,within_budget=passed,parity_passed=True,
            training_rows=len(rows),reference_pairs_per_profile=len(pi),validation_geometry_unique_rows=n,
            validation_geometry_occurrences=len(v),threads=a.threads,projected_serial_seconds=projected,
            maximum_serial_seconds=gate["max_projected_serial_seconds"],prediction_partitions=[]))
    print(json.dumps(dict(parity_passed=True,projected_serial_seconds=projected,within_budget=passed),indent=2))
    return passed

def require_pilot(root,identity,git):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="8B" or m["stage"]!="pilot" or m["identity"]!=identity or m["git"]!=git
        or not m["complete"] or not m["within_budget"] or not m["parity_passed"] or m["prediction_partitions"]):
        raise ValueError("Current successful 8B pilot required.")
    if read_json(root/"conditions.json")!=conditions() or read_json(root/"profiles.json")!={k:list(r) for k,r in profiles().items()}:
        raise ValueError("Pilot protocol changed.")
    b=pd.read_csv(root/"b_parity.csv");a=pd.read_csv(root/"a_parity.csv")
    errors=b[["dual_vs_direct_error","direct_vs_pennylane_error","production_vs_dual_error"]].to_numpy()
    if (len(b)!=5 or set(b.profile)!=set(profiles()) or len(a)!=15 or set(zip(a.seed,a.profile))!={(s,n) for s in SEEDS for n in profiles()}
        or not np.isfinite(errors).all() or errors.max()>ATOL or not np.isfinite(a.a_error).all() or a.a_error.max()>ATOL):
        raise ValueError("Incomplete or failed parity.")
    return sha256_file(root/"run_manifest.json")

def source_run(root,seed,gate):
    r=root/"runs"/f"s{seed}";digest=gate["phase5c_run_manifest_sha256"][str(seed)]
    m=checked(r/"run_manifest.json",digest);verify_inventory(r,"run_manifest.json",m)
    if sha256_file(r/"cache_manifest.json")!=gate["phase5c_cache_manifest_sha256"]:
        raise ValueError("Original Phase 5C cache changed.")
    return r,m,digest

def frozen_model(root,result,device,batch):
    import torch
    from src.stgnn import SpatiotemporalGNN
    name=result["model"];w=width(name)
    a=torch.load(root/"models"/name/"model.pt",map_location="cpu",weights_only=True)
    if (a["representation"]!=name or a["seed"]!=result["seed"] or a["architecture"]["in_channels"]!=w
        or result["components"]!=list(MODELS5C[name]) or result["input_channels"]!=w
        or a["best_epoch"]!=result["graph_runtime"]["best_epoch"]):
        raise ValueError("Original checkpoint representation changed.")
    model=SpatiotemporalGNN(**a["architecture"]).to(device)
    model.load_state_dict(a["state_dict"],strict=True);model.eval()
    mean=a["scaler_mean"].numpy();scale=a["scaler_scale"].numpy()
    if mean.shape!=(w,) or scale.shape!=(w,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("Invalid frozen scaler.")
    return model,mean,scale,batch

def predict(frozen,features,y,edges,device):
    import torch
    from src.phase3_graph import _predict,_sync
    model,mean,scale,batch=frozen
    start=perf_counter()
    x=features.copy().reshape(-1,len(mean));x-=mean;x/=scale
    x=np.ascontiguousarray(x.reshape(features.shape).transpose(0,1,3,2),dtype=np.float32)
    scores,_=_predict(model,torch.from_numpy(x),torch.tensor(y,dtype=torch.float32),edges,batch,device)
    _sync(device);return scores,perf_counter()-start

def check_ideal(root,result,scores,val,bus_ids):
    # The saved scores are float64 decimal serializations of float32 outputs.
    # Default pandas parsing can move exact threshold ties by one float64 ULP.
    p=pd.read_csv(root/"models"/result["model"]/"validation_predictions.csv",float_precision="round_trip")
    for field,expected in (("snapshot_id",np.repeat(val.snapshot_id,len(bus_ids))),
        ("storm_id",np.repeat(val.storm_id,len(bus_ids))),("bus_id",np.tile(bus_ids,len(val.y))),("label",val.y.ravel())):
        if not np.array_equal(p[field].astype(str),np.asarray(expected).astype(str)):
            raise ValueError(f"Original prediction alignment: {field}")
    orig=p.score.to_numpy();new=scores.ravel().astype(float)
    error=float(np.max(abs(orig-new)));aperr=0.;disagreements={}
    if error>ATOL:raise ValueError(f"Frozen ideal score mismatch: {error}")
    for policy,field in (("default","default_prediction"),("validation_selected","selected_prediction")):
        ref=result[policy];th=ref["threshold"]
        actual=evaluate_scores(val.y,scores,th,"probability")
        aperr=max(aperr,abs(actual["AveragePrecision"]-ref["AveragePrecision"]))
        if aperr>1e-4 or abs(actual["AUROC"]-ref["AUROC"])>1e-4:
            raise ValueError("Frozen ideal ranking metrics changed.")
        stored=p[field].to_numpy()
        if not np.array_equal(stored,(orig>=th).astype(int)):
            raise ValueError("Archived original decisions inconsistent with original threshold/score.")
        diff=(new>=th)!=stored
        if (np.abs(orig[diff]-th)>ATOL).any() or diff.sum()>2:
            raise ValueError("Excessive ideal decision mismatches.")
        disagreements[policy]=int(diff.sum())
    return dict(score_max_abs_error=error,ap_max_abs_error=aperr,boundary_disagreements=disagreements)


def model_features(name,angles,a,b):
    c={"angle":angles,"a":a.reshape(angles.shape),"b32":b.reshape(*angles.shape[:-1],32)}
    return np.ascontiguousarray(np.concatenate([c[k] for k in MODELS5C[name]],axis=-1),dtype=np.float32)

def sweep(a):
    git=clean_commit();parts,edges,bus,identity,gate,landmarks,base=context(a.dataset)
    pdigest=require_pilot(a.pilot,identity,git);root,m,sd=source_run(a.phase5c,a.seed,gate)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase3_graph import _seed
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("GPU required; no fallback.")
    device=torch.device("cuda:0" if a.device=="cuda" else "cpu");_seed(a.seed,a.threads)
    edges=torch.tensor(edges,dtype=torch.long,device=device)
    val=parts["validation"];angles=val.X_angle
    rows,inv=np.unique(rows_of(angles),axis=0,return_inverse=True);inv=inv.reshape(-1)
    results={r["model"]:r for r in m["results"] if r["model"] in MODELS}
    if set(results)!=set(MODELS):raise ValueError("Missing frozen B/AB checkpoints.")
    frozen={n:frozen_model(root,results[n],device,base["stgnn"]["batch_size"]) for n in MODELS}
    metrics=[];storms=[];stats=[];checks={};scores_store=[];cache={};a0=b0=None
    start=perf_counter()
    with threadpool_limits(limits=a.threads),staged_directory(a.output_dir) as out:
        for c in conditions():
            t=perf_counter();name=c["profile"]
            if not c["shots"]:
                p=probabilities(rows,a.seed,profiles()[name]);b=survival(rows,landmarks,profiles()[name])
                if name in ("ideal","moderate"):cache[name]=(p,b)
                az=expectation(p)[inv];bz=b[inv]
            else:
                p,b=cache[name];az=shot_expectation(p[inv],a.seed,name,c["shots"],c["replicate"])
                bz=sample_survival(b[inv],a.seed,name,c["shots"],c["replicate"])
            if a0 is None:a0=az.copy();b0=bz.copy()
            secs=perf_counter()-t
            stats.append({**c,"seed":a.seed,"feature_seconds":secs,"unique_rows":len(rows),"occurrences":len(inv),
                "landmarks":len(landmarks),"logical_pair_occurrences":len(inv)*len(landmarks),
                "a_mae":float(np.mean(abs(az-a0))),"a_rmse":float(np.sqrt(np.mean((az-a0)**2))),
                "b_mae":float(np.mean(abs(bz-b0))),"b_rmse":float(np.sqrt(np.mean((bz-b0)**2)))})
            pair=[]
            for model in MODELS:
                scores,inf=predict(frozen[model],model_features(model,angles,az,bz),val.y,edges,device)
                pair.append(scores);result=results[model]
                if c["id"]=="ideal":checks[model]=check_ideal(root,result,scores,val,bus)
                for pol in POLICIES:
                    th=result[pol]["threshold"]
                    metrics.append({**c,"seed":a.seed,"model":model,"policy":pol,"inference_seconds":inf,
                        **evaluate_scores(val.y,scores,th,"probability")})
                    for storm in sorted(set(val.storm_id)):
                        ix=val.storm_id==storm
                        storms.append({**c,"seed":a.seed,"model":model,"policy":pol,"storm_id":str(storm),
                            "snapshots":int(ix.sum()),**evaluate_scores(val.y[ix],scores[ix],th,"probability")})
            scores_store.append(pair)
            print(f"seed {a.seed} {c['id']}: "+", ".join(f"{metrics[-6+2*i]['AveragePrecision']:.6f}" for i in range(3)),flush=True)
        pd.DataFrame(metrics).to_csv(out/"condition_metrics.csv",index=False)
        pd.DataFrame(storms).to_csv(out/"storm_metrics.csv",index=False)
        pd.DataFrame(stats).to_csv(out/"feature_stats.csv",index=False)
        np.savez_compressed(out/"scores.npz",scores=np.asarray(scores_store),labels=val.y,
            snapshot_id=val.snapshot_id.astype(str),storm_id=val.storm_id.astype(str),bus_id=bus,
            cases=np.asarray([c["id"] for c in conditions()]),models=np.asarray(MODELS))
        if clean_commit()!=git:raise ValueError("Source changed during sweep.")
        write_json(out/"run_manifest.json",manifest(out,"sweep",identity,git,complete=True,seed=a.seed,
            pilot_sha256=pdigest,source_run_sha256=sd,device=str(device),gpu_name=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
            original_ideal_replication=checks,condition_count=len(conditions()),models=list(MODELS),
            prediction_partitions=["validation"],feature_engine="numpy_cpu_forward_density_adjoint_survival_and_shots",elapsed_seconds=perf_counter()-start))
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="stage",required=True)
    for name in ("pilot","sweep"):
        s=sub.add_parser(name);s.add_argument("--dataset",type=Path,default=DATASET);s.add_argument("--threads",type=int,default=2)
        s.add_argument("--output-dir",type=Path,required=True)
        if name=="sweep":
            s.add_argument("--pilot",type=Path,required=True);s.add_argument("--phase5c",type=Path,default=BASE)
            s.add_argument("--seed",type=int,choices=SEEDS,required=True);s.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    a=p.parse_args()
    try:
        if a.output_dir.exists():raise FileExistsError(f"Refusing to overwrite: {a.output_dir}")
        if a.threads<1:raise ValueError("Positive threads required.")
        return 0 if (pilot(a) if a.stage=="pilot" else sweep(a)) else 2
    except Exception as exc:
        print(f"Phase 8B failed: {type(exc).__name__}: {exc}",file=sys.stderr);return 1
if __name__=="__main__":raise SystemExit(main())
