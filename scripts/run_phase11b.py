"""Gate 11B: nested matched kernel tuning on historical TRAIN storms only."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from scripts.run_phase11a import scope as scope11a, DATASET
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,inventory,verify_inventory,versions
from src.phase2_data import sha256_file
from src.classical_baselines import Partition
from src.phase5_diagnostics import group_folds
from src.phase11_kernel import MODELS,SEEDS,REPLICATES,CONDITIONS,SHOTS
from src.phase11b_kernel import exact_maps,rbf_maps,plain_maps,noisy_maps,shot_maps,parity
from src.phase11b_analysis import map_config,suggest,enqueue_params,threshold,tables,roster
ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase11b.json"

def scope(a):
    cfg=read_json(GATE)
    if (cfg["gate"]!="11B" or cfg["status"]!="approved_development_only" or cfg["outer_folds"]!=4
        or cfg["inner_folds"]!=3 or cfg["trials_per_model_fold"]!=12 or cfg["epochs"]!=30
        or cfg["seeds"]!=list(SEEDS) or cfg["tuning_seed"]!=42 or cfg["noise_profile"]!="moderate"
        or cfg["shots"]!=SHOTS or cfg["replicates"]!=list(REPLICATES)):
        raise ValueError("Unapproved Phase 11B protocol")
    _,part,e,bus,folds,fold_id,identity=scope11a(a.dataset,a.phase10)
    prior=read_json(a.phase11a/"run_manifest.json")
    if (sha256_file(a.phase11a/"run_manifest.json")!=cfg["phase11a_manifest_sha256"] or
        prior["identity"]!=identity or prior["git"]["commit"]!=cfg["phase11a_commit"] or
        prior["phase"]!="11A" or prior["stage"]!="oof_summary" or not prior["complete"] or
        not read_json(a.phase11a/"summary.json")["complete"]):
        raise ValueError("Phase 11A accepted evidence changed")
    verify_inventory(a.phase11a,"run_manifest.json",prior)
    return cfg,part,e,bus,folds,fold_id,{**identity,"gate11b_sha256":sha256_file(GATE),
                                    "phase11a_manifest_sha256":cfg["phase11a_manifest_sha256"]}

def inner_folds(part,outer_fit,cfg,outer):
    p=Partition(*(getattr(part,k)[outer_fit] for k in ("X_raw","X_angle","y","storm_id","snapshot_id")))
    folds=group_folds(p,dict(folds=cfg["inner_folds"],fold_seed=cfg["inner_fold_seed_base"]+outer))
    return [(outer_fit[tr],outer_fit[va]) for tr,va in folds]

def inner_evidence(p,folds):
    return [dict(inner_fold=i,fit_storm_ids=sorted(set(map(str,p.storm_id[tr]))),
                 assessment_storm_ids=sorted(set(map(str,p.storm_id[va]))),
                 fit_snapshot_ids=list(map(str,p.snapshot_id[tr])),assessment_snapshot_ids=list(map(str,p.snapshot_id[va])))
            for i,(tr,va) in enumerate(folds)]

def maps_for(model,x,e,tr,p):
    if model==MODELS[0]:return plain_maps(x,e)
    if model==MODELS[1]:return rbf_maps(x,e,tr,1/32)
    return exact_maps(x,e,map_config(p))

def manifest(out,identity,git,stage,**extra):
    return dict(phase="11B",stage=stage,complete=True,git=git,identity=identity,
        created_utc=datetime.now(timezone.utc).isoformat(),packages=versions(),
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),prediction_partitions=["training_nested_grouped_oof"],
        heldout_model_predictions_generated=False,original_validation_predictions_generated=False,
        calibration_performed=False,threshold_policy="inner_OOF_only",**extra,
        file_sha256=inventory(out,"run_manifest.json"))

def check(root,identity,git,stage):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="11B" or m["stage"]!=stage or m["identity"]!=identity or m["git"]!=git or not m["complete"] or
        m["heldout_model_predictions_generated"] or m["original_validation_predictions_generated"] or m["calibration_performed"]):
        raise ValueError("Phase 11B provenance mismatch")
    return m

def fit_outer(a,git,cfg,part,e,bus,folds,fold_id,identity):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import optuna,torch
    from src.phase11b_graph import fit
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr,va=folds[a.fold];inner=inner_folds(part,tr,cfg,a.fold);x=part.X_angle;y=part.y
    if set(part.storm_id[tr])&set(part.storm_id[va]):raise ValueError("Outer storm overlap")
    for u,v in inner:
        if (set(u)|set(v))!=set(tr) or set(u)&set(v) or (set(part.storm_id[u])&set(part.storm_id[v])):raise ValueError("Inner split leakage")
    rows=[];selected={};inner_selected={};final=[];noise_info={};pred={}
    with staged_directory(a.output_dir) as out,threadpool_limits(limits=a.threads):
        (out/"checkpoints").mkdir()
        write_json(out/"inner_folds.json",inner_evidence(part,inner))
        for model in MODELS:
            study=optuna.create_study(direction="maximize",
                  sampler=optuna.samplers.TPESampler(seed=cfg["sampler_seed"]+a.fold,n_startup_trials=4),
                  pruner=optuna.pruners.NopPruner())
            study.enqueue_trial(enqueue_params(cfg,model))
            best=-1.
            for j in range(cfg["trials_per_model_fold"]):
                trial=study.ask();p=suggest(trial,cfg,model)
                oof=np.full(y.shape,np.nan,np.float32);aps=[];seconds=[]
                pre=None if model==MODELS[1] else maps_for(model,x,e,tr,p)
                for k,(it,iv) in enumerate(inner):
                    m=maps_for(model,x,e,it,p) if pre is None else pre
                    q,info,_=fit(x,y,it,iv,e,m,p,cfg["tuning_seed"],a.threads,a.device,cfg["epochs"])
                    oof[iv]=q["ideal"];ap=float(average_precision_score(y[iv].ravel(),q["ideal"].ravel()))
                    aps.append(ap);seconds.append(info["fit_seconds"])
                    rows.append(dict(model=model,trial=j,inner_fold=k,AP=ap,fit_seconds=info["fit_seconds"],
                         parameter_count=info["parameter_count"],config_json=json.dumps(p,sort_keys=True)))
                if not np.isfinite(oof[tr]).all() or np.isfinite(oof[va]).any():raise ValueError("Bad inner OOF coverage")
                mean=float(np.mean(aps));study.tell(trial,mean)
                if mean>best:
                    best=mean;t,f=threshold(y[tr],oof[tr])
                    selected[model]=dict(trial=j,config=p,mean_inner_AP=mean,inner_fold_AP=aps,inner_threshold=t,inner_F2=f)
                    inner_selected[model]=oof[tr].copy()
                print(f"outer {a.fold} {model} trial {j+1}/{cfg['trials_per_model_fold']} mean inner AP={mean:.5f}",flush=True)
            if study.best_trial.number!=selected[model]["trial"]:raise ValueError("Selection rule mismatch")
        # Freeze selection and inner evidence before assessment prediction.
        write_json(out/"selected.json",selected)
        np.savez_compressed(out/"inner_selected_scores.npz",scores=np.stack([inner_selected[m] for m in MODELS]),
                            snapshot_id=part.snapshot_id[tr].astype(str),labels=y[tr])
        pd.DataFrame(rows).to_csv(out/"trials.csv",index=False)
        for model in MODELS:
            p=selected[model]["config"];m=maps_for(model,x,e,tr,p)
            # Compute moderate affinity only on outer assessment snapshots after selection.
            scenarios={}
            if model==MODELS[-1]:
                qc=map_config(p);probe=parity(x[tr],e,qc)
                t=perf_counter();moderate=noisy_maps(x[va],e,qc);seconds=perf_counter()-t
                noise_info=dict(parity=probe,seconds=seconds,
                   spatial_mean=float(moderate[0].mean()),temporal_mean=float(moderate[1].mean()),
                   ideal_spatial_nonself_mean=float(m[0][va][...,e[0]!=e[1]].mean()),
                   ideal_temporal_nonself_mean=float(m[1][va][...,:-1].mean()),
                   logical_pairs=int(sum(v.size for v in moderate)),
                   shots_per_replicate=int(sum(v.size for v in moderate)*SHOTS),
                   note="All spatial and terminal-query temporal pairs including measured diagonal survival")
                np.savez_compressed(out/"selected_noise.npz",spatial=moderate[0],temporal=moderate[1])
            for seed in SEEDS:
                if model==MODELS[-1]:
                    scenarios={"moderate":moderate,**{f"moderate_shots8192_r{r}":shot_maps(moderate,seed,a.fold,r) for r in REPLICATES}}
                q,info,art=fit(x,y,tr,va,e,m,p,seed,a.threads,a.device,cfg["epochs"],scenarios,save=True)
                for k,v in q.items():pred[seed,model,k]=v
                art.update(model=model,outer_fold=a.fold,fit_snapshot_ids=list(map(str,part.snapshot_id[tr])),
                           inner_threshold=selected[model]["inner_threshold"])
                torch.save(art,out/"checkpoints"/f"{model}_s{seed}.pt")
                final.append(dict(model=model,seed=seed,**{k:v for k,v in info.items() if k not in ("inference_seconds","history")},
                    inference_seconds_json=json.dumps(info["inference_seconds"]),history_json=json.dumps(info["history"])))
                print(f"outer {a.fold} {model} seed {seed}: frozen refit complete",flush=True)
        rr=roster()
        scores=np.stack([pred[r["seed"],r["model"],r["id"]] for r in rr])
        np.savez_compressed(out/"oof_scores.npz",scores=scores,labels=y[va],storm_id=part.storm_id[va].astype(str),
                  snapshot_id=part.snapshot_id[va].astype(str),bus_id=bus)
        pd.DataFrame(final).to_csv(out/"runtime.csv",index=False);write_json(out/"noise.json",noise_info)
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"outer_fold",fold=a.fold,
          trial_fits=len(rows),refits=len(final),prediction_runs=len(rr),model_fit_performed=True))
    print(json.dumps(dict(fold=a.fold,selected=selected,noise=noise_info),indent=2),flush=True)

def verify_selection(root,cfg,part,tr,inner):
    selected=read_json(root/"selected.json")
    if set(selected)!=set(MODELS) or read_json(root/"inner_folds.json")!=inner_evidence(part,inner):raise ValueError("Selection scope mismatch")
    trial=pd.read_csv(root/"trials.csv")
    if len(trial)!=len(MODELS)*cfg["trials_per_model_fold"]*cfg["inner_folds"]:raise ValueError("Incomplete inner fits")
    with np.load(root/"inner_selected_scores.npz",allow_pickle=False) as z:
        if not np.array_equal(z["snapshot_id"],part.snapshot_id[tr].astype(str)) or not np.array_equal(z["labels"],part.y[tr]):raise ValueError("Inner alignment mismatch")
        scores=z["scores"]
    if scores.shape!=(4,*part.y[tr].shape) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():raise ValueError("Invalid inner scores")
    idx={k:i for i,k in enumerate(tr)}
    for i,model in enumerate(MODELS):
        d=trial[trial.model==model].sort_values(["trial","inner_fold"]);p=selected[model]
        if (set(d.trial)!=set(range(cfg["trials_per_model_fold"])) or
            any(list(g.inner_fold)!=list(range(cfg["inner_folds"])) for _,g in d.groupby("trial"))):raise ValueError("Inner trial roster mismatch")
        means=d.groupby("trial").AP.mean()
        if int(means.idxmax())!=p["trial"] or abs(float(means.max())-p["mean_inner_AP"])>1e-12:raise ValueError("Best trial mismatch")
        chosen=d[d.trial==p["trial"]]
        if any(json.loads(s)!=p["config"] for s in chosen.config_json):raise ValueError("Frozen config mismatch")
        actual=[average_precision_score(part.y[v].ravel(),scores[i,[idx[k] for k in v]].ravel()) for _,v in inner]
        np.testing.assert_allclose(actual,p["inner_fold_AP"],rtol=0,atol=1e-12)
        t,f=threshold(part.y[tr],scores[i])
        if abs(t-p["inner_threshold"])>1e-12 or abs(f-p["inner_F2"])>1e-12:raise ValueError("Inner threshold mismatch")
    return selected,trial

def summarize(a,git,cfg,part,bus,folds,fold_id,identity):
    rr=roster();scores=np.full((len(rr),*part.y.shape),np.nan,np.float32)
    thresholds=np.full((len(rr),4),np.nan);selections=[];trials=[];runtime=[];noise=[];provenance=[]
    for f,(tr,va) in enumerate(folds):
        root=a.runs_root/f"fold{f}";m=check(root,identity,git,"outer_fold")
        if (m["fold"]!=f or m["trial_fits"]!=144 or m["refits"]!=12 or m["prediction_runs"]!=24 or
            len(list((root/"checkpoints").glob("*.pt")))!=12):raise ValueError("Incomplete outer fold")
        s,t=verify_selection(root,cfg,part,tr,inner_folds(part,tr,cfg,f))
        selections.extend(dict(outer_fold=f,model=k,**v) for k,v in s.items())
        trials.append(t.assign(outer_fold=f));r=pd.read_csv(root/"runtime.csv")
        if set(zip(r.model,r.seed))!={(k,j) for k in MODELS for j in SEEDS} or len(r)!=12:raise ValueError("Refit roster mismatch")
        runtime.append(r.assign(outer_fold=f));n=read_json(root/"noise.json")
        if not n["parity"]["passed"]:raise ValueError("Noise parity failed")
        noise.append(dict(outer_fold=f,**n));provenance.append(dict(fold=f,manifest_sha256=sha256_file(root/"run_manifest.json")))
        with np.load(root/"oof_scores.npz",allow_pickle=False) as z:
            for k,v in (("labels",part.y[va]),("storm_id",part.storm_id[va].astype(str)),("snapshot_id",part.snapshot_id[va].astype(str)),("bus_id",bus)):
                if not np.array_equal(z[k],v):raise ValueError("Outer OOF alignment mismatch")
            scores[:,va]=z["scores"]
        for i,r in enumerate(rr):thresholds[i,f]=s[r["model"]]["inner_threshold"]
    with threadpool_limits(limits=a.threads):result=tables(scores,part,fold_id,thresholds)
    with staged_directory(a.output_dir) as out:
        np.savez_compressed(out/"oof_scores.npz",scores=scores,thresholds=thresholds,labels=part.y,
              storm_id=part.storm_id.astype(str),snapshot_id=part.snapshot_id.astype(str),bus_id=bus,fold_id=fold_id)
        for k,v in result.items():v.to_csv(out/f"{k}.csv",index=False)
        pd.concat(trials,ignore_index=True).to_csv(out/"trials.csv",index=False)
        pd.concat(runtime,ignore_index=True).to_csv(out/"runtime.csv",index=False)
        write_json(out/"selected.json",selections);write_json(out/"noise.json",noise);write_json(out/"roster.json",rr)
        info=dict(complete=True,outer_folds=4,inner_folds=3,trial_fits=576,refits=48,
                  outer_prediction_runs=96,oof_runs=24,bootstrap_draws=2000,independent_test_authorized=False)
        write_json(out/"summary.json",info)
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"summary",model_fit_performed=False,fold_provenance=provenance))
    print(json.dumps(info,indent=2))

def verify(a,git,part,bus,fold_id,identity):
    check(a.run,identity,git,"summary")
    if read_json(a.run/"roster.json")!=roster():raise ValueError("Roster changed")
    with np.load(a.run/"oof_scores.npz",allow_pickle=False) as z:
        for k,v in (("labels",part.y),("storm_id",part.storm_id.astype(str)),("snapshot_id",part.snapshot_id.astype(str)),("bus_id",bus),("fold_id",fold_id)):
            if not np.array_equal(z[k],v):raise ValueError("Alignment mismatch")
        scores=z["scores"];thresholds=z["thresholds"]
    with threadpool_limits(limits=a.threads):result=tables(scores,part,fold_id,thresholds)
    for k,v in result.items():pd.testing.assert_frame_equal(pd.read_csv(a.run/f"{k}.csv",float_precision="round_trip"),v,
                                       check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    print(json.dumps(dict(verified=True,summary_tables=len(result),independent_test_authorized=False),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["audit","fold","summarize","verify"])
    p.add_argument("--dataset",type=Path,default=DATASET);p.add_argument("--phase10",type=Path,required=True)
    p.add_argument("--phase11a",type=Path,required=True);p.add_argument("--fold",type=int,choices=range(4))
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda");p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output-dir",type=Path);p.add_argument("--runs-root",type=Path);p.add_argument("--run",type=Path)
    a=p.parse_args()
    try:
        if a.threads<1:raise ValueError("Positive threads required")
        if a.stage in ("fold","summarize") and (a.output_dir is None or a.output_dir.exists()):raise ValueError("Fresh output required")
        if a.stage=="fold" and a.fold is None:raise ValueError("Specify --fold")
        if a.stage=="summarize" and a.runs_root is None:raise ValueError("Specify --runs-root")
        if a.stage=="verify" and a.run is None:raise ValueError("Specify --run")
        git=clean_commit();cfg,part,e,bus,folds,fold_id,identity=scope(a)
        if a.stage=="audit":
            print(json.dumps({"passed":True,"training_storms":len(set(part.storm_id)),"outer_folds":[dict(fold=f,fit_storms=len(set(part.storm_id[tr])),
                        assessment_storms=len(set(part.storm_id[va])),inner_folds=len(inner_folds(part,tr,cfg,f))) for f,(tr,va) in enumerate(folds)]},indent=2))
        elif a.stage=="fold":fit_outer(a,git,cfg,part,e,bus,folds,fold_id,identity)
        elif a.stage=="summarize":summarize(a,git,cfg,part,bus,folds,fold_id,identity)
        else:verify(a,git,part,bus,fold_id,identity)
        return 0
    except Exception as e:
        print(f"Phase 11B failed: {type(e).__name__}: {e}",flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
