"""Approved frozen dual-anchor matched ablation; original TRAIN storms only."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score
from scripts.run_phase11b import scope as scope11b,verify_selection,inner_evidence,DATASET
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,inventory,verify_inventory,versions
from src.phase2_data import sha256_file
from src.phase11_kernel import MODELS,SEEDS,REPLICATES,SHOTS
from src.phase11b_kernel import exact_maps,rbf_maps,plain_maps,noisy_maps,shot_maps,parity
from src.phase11b_analysis import map_config,threshold,roster as prior_roster
from src.phase11c_analysis import (VARIANTS,NOISE_MODELS,ANCHOR,GRAPH_KEYS,EPOCHS,EPOCHS_PER_FOLD,FITS_PER_FOLD,
    BOOTSTRAP_DRAWS,BOOTSTRAP_SEED,configs,roster,tables)
from src.progress import ProgressReporter,LiveProgress,ProgressState

ROOT=Path(__file__).resolve().parents[1];GATE=ROOT/"configs/approved_phase11c.json"

def archived_inner(part,tr,evidence):
    by_id={str(s):i for i,s in enumerate(part.snapshot_id)}
    if len(evidence)!=3 or len(by_id)!=len(part.snapshot_id):raise ValueError("Invalid archived inner evidence")
    out=[]
    for i,r in enumerate(evidence):
        if r["inner_fold"]!=i:raise ValueError("Unordered inner fold")
        a=np.array([by_id[s] for s in r["fit_snapshot_ids"]],int);b=np.array([by_id[s] for s in r["assessment_snapshot_ids"]],int)
        if (len(np.unique(a))!=len(a) or len(np.unique(b))!=len(b) or set(a)|set(b)!=set(tr) or set(a)&set(b)
            or set(part.storm_id[a])&set(part.storm_id[b]) or len(np.unique(part.y[a]))!=2 or len(np.unique(part.y[b]))!=2):
            raise ValueError("Archived inner split leakage or class mismatch")
        out.append((a,b))
    if not np.array_equal(np.sort(np.concatenate([b for _,b in out])),np.sort(tr)) or inner_evidence(part,out)!=evidence:
        raise ValueError("Archived inner-fold coverage or evidence mismatch")
    return out

def scope(a):
    cfg=read_json(GATE)
    if (cfg["gate"]!="11C" or cfg["status"]!="approved_development_only" or cfg["outer_folds"]!=4 or cfg["inner_folds"]!=3
        or cfg["epochs"]!=EPOCHS or cfg["threshold_seed"]!=42 or cfg["seeds"]!=list(SEEDS)
        or cfg["variants"]!=list(VARIANTS) or cfg["noise_models"]!=list(NOISE_MODELS) or cfg["noise_profile"]!="moderate"
        or cfg["shots"]!=SHOTS or cfg["replicates"]!=list(REPLICATES) or cfg["bootstrap_draws"]!=BOOTSTRAP_DRAWS
        or cfg["bootstrap_seed"]!=BOOTSTRAP_SEED or cfg["primary_metric"]!="equal_outer_fold_AP"):
        raise ValueError("Unapproved Phase 11C protocol")
    old,part,e,bus,folds,fold_id,identity=scope11b(a)
    summary=a.phase11b/"summary-v1";prior=read_json(summary/"run_manifest.json")
    if (sha256_file(summary/"run_manifest.json")!=cfg["phase11b_manifest_sha256"] or prior["identity"]!=identity
        or cfg["dataset_id"]!=identity["dataset_id"] or prior["git"]!={"commit":cfg["phase11b_commit"],"tracked_worktree_dirty":False}
        or prior["phase"]!="11B" or prior["stage"]!="summary" or not prior["complete"]
        or prior["heldout_model_predictions_generated"] or prior["original_validation_predictions_generated"] or prior["calibration_performed"]):
        raise ValueError("Accepted Phase 11B evidence changed")
    verify_inventory(summary,"run_manifest.json",prior)
    s=read_json(summary/"summary.json")
    if not s["complete"] or s["trial_fits"]!=576 or s["refits"]!=48 or s["outer_prediction_runs"]!=96:raise ValueError("Incomplete Phase 11B")
    if read_json(summary/"roster.json")!=prior_roster():raise ValueError("Prior roster changed")
    with np.load(summary/"oof_scores.npz",allow_pickle=False) as z:
        for k,v in (("labels",part.y),("storm_id",part.storm_id.astype(str)),("snapshot_id",part.snapshot_id.astype(str)),("bus_id",bus),("fold_id",fold_id)):
            if not np.array_equal(z[k],v):raise ValueError("Prior OOF alignment mismatch")
        prior_scores=z["scores"]
    if prior_scores.shape!=(len(prior_roster()),*part.y.shape) or not np.isfinite(prior_scores).all():raise ValueError("Invalid prior scores")
    derived=[];inners=[];old_selected=[]
    for f,(tr,va) in enumerate(folds):
        p=a.phase11b/"runs-v1"/f"fold{f}";m=read_json(p/"run_manifest.json")
        verify_inventory(p,"run_manifest.json",m)
        if (m["git"]!=prior["git"] or m["identity"]!=identity or m["phase"]!="11B" or m["stage"]!="outer_fold"
            or not m["complete"] or m["fold"]!=f or m["trial_fits"]!=144 or m["refits"]!=12 or m["prediction_runs"]!=24
            or m["heldout_model_predictions_generated"] or m["original_validation_predictions_generated"] or m["calibration_performed"]
            or prior["fold_provenance"][f]!={"fold":f,"manifest_sha256":sha256_file(p/"run_manifest.json")}):
            raise ValueError("Phase 11B worker provenance mismatch")
        inner=archived_inner(part,tr,read_json(p/"inner_folds.json"))
        selected,_=verify_selection(p,old,part,tr,inner)
        old_selected.extend(dict(outer_fold=f,model=k,**v) for k,v in selected.items())
        derived.append(configs(selected));inners.append(inner)
    if old_selected!=read_json(summary/"selected.json"):raise ValueError("Prior selection summary mismatch")
    identity={**identity,"gate11c_sha256":sha256_file(GATE),"phase11b_manifest_sha256":cfg["phase11b_manifest_sha256"]}
    return cfg,part,e,bus,folds,fold_id,identity,derived,inners,prior_scores

def maps_for(model,x,e,tr,p):
    if model=="q_anchor_plain":return plain_maps(x,e)
    if model=="q_anchor_rbf_full":return rbf_maps(x,e,tr,1/32)
    return exact_maps(x,e,map_config(p))

def shot_for_anchor(maps,seed,f,rep,anchor):
    # Independent shot domains between anchors; common draw within a condition only.
    if anchor not in (0,1):raise ValueError("Invalid shot anchor")
    return tuple((np.random.default_rng(np.random.SeedSequence([11301,seed,f,rep,anchor,i,SHOTS]))
                .binomial(SHOTS,p)/SHOTS).astype(np.float32) for i,p in enumerate(maps))

def manifest(out,identity,git,stage,**extra):
    return dict(phase="11C",stage=stage,complete=True,git=git,identity=identity,
        created_utc=datetime.now(timezone.utc).isoformat(),packages=versions(),
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),prediction_partitions=["training_nested_grouped_oof"],
        heldout_model_predictions_generated=False,original_validation_predictions_generated=False,
        calibration_performed=False,hyperparameter_search_performed=False,threshold_policy="inner_OOF_only",**extra,
        file_sha256=inventory(out,"run_manifest.json"))

def check(root,identity,git,stage):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="11C" or m["stage"]!=stage or m["identity"]!=identity or m["git"]!=git or not m["complete"]
        or m["heldout_model_predictions_generated"] or m["original_validation_predictions_generated"] or
        m["calibration_performed"] or m["hyperparameter_search_performed"]):
        raise ValueError("Phase 11C provenance mismatch")
    return m

def check_matched(frame,group):
    if "initial_state_sha256" not in frame or not frame.initial_state_sha256.astype("string").str.fullmatch("[0-9a-f]{64}",na=False).all():
        raise ValueError("Initialization checksum missing")
    for _,d in frame.groupby(group):
        if d.parameter_count.nunique()!=1 or d.initial_state_sha256.nunique()!=1:raise ValueError("Matched capacity or initialization mismatch")

def fit_outer(a,git,cfg,part,e,bus,folds,fold_id,identity,derived,inners,prior_scores,reporter):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase11b_graph import fit
    tr,va=folds[a.fold];inner=inners[a.fold];params=derived[a.fold];x=part.X_angle;y=part.y
    inner_rows=[];final=[];inner_scores=[];selected={};pred={};noise_info={}
    def stage(s):
        if reporter:reporter.set_stage(s)
    def callback(label):
        return (lambda ep:reporter.update(1,f"{label} e{ep}/{EPOCHS}")) if reporter else None
    with staged_directory(a.output_dir) as out,threadpool_limits(limits=a.threads):
        (out/"checkpoints").mkdir()
        write_json(out/"inner_folds.json",inner_evidence(part,inner));write_json(out/"fixed_configs.json",params)
        for model in VARIANTS:
            p=params[model];stage(f"{model} maps")
            pre=None if model=="q_anchor_rbf_full" else maps_for(model,x,e,tr,p)
            oof=np.full(y.shape,np.nan,np.float32)
            for k,(it,iv) in enumerate(inner):
                m=maps_for(model,x,e,it,p) if pre is None else pre
                label=f"{model} in{k}";stage(label)
                q,info,_=fit(x,y,it,iv,e,m,p,cfg["threshold_seed"],a.threads,a.device,EPOCHS,
                             epoch_callback=callback(label),record_initial=True)
                oof[iv]=q["ideal"]
                inner_rows.append(dict(model=model,anchor=ANCHOR[model],inner_fold=k,seed=cfg["threshold_seed"],
                    AP=float(average_precision_score(y[iv].ravel(),q["ideal"].ravel())),
                    fit_seconds=info["fit_seconds"],parameter_count=info["parameter_count"],
                    initial_state_sha256=info["initial_state_sha256"],history_json=json.dumps(info["history"])))
                print(f"outer {a.fold} {model} inner {k} done",flush=True)
            if not np.isfinite(oof[tr]).all() or np.isfinite(oof[va]).any():raise ValueError("Bad inner OOF coverage")
            t,f=threshold(y[tr],oof[tr]);selected[model]=dict(config=p,inner_threshold=t,inner_F2=f)
            inner_scores.append(oof[tr].copy())
        td=pd.DataFrame(inner_rows);check_matched(td,["anchor","inner_fold","seed"]);td.to_csv(out/"inner_fits.csv",index=False)
        write_json(out/"selected.json",selected)
        np.savez_compressed(out/"inner_scores.npz",scores=np.stack(inner_scores),snapshot_id=part.snapshot_id[tr].astype(str),labels=y[tr])
        # All thresholds frozen before any outer prediction.
        for model in VARIANTS:
            p=params[model];stage(f"{model} refit maps")
            m=maps_for(model,x,e,tr,p);moderate=None
            if model in NOISE_MODELS:
                qc=map_config(p);stage(f"{model} noise parity");probe=parity(x[tr],e,qc)
                start=perf_counter()
                moderate=noisy_maps(x[va],e,qc,on_chunk=lambda done,total:stage(f"{model} noise {done}/{total}"))
                noise_info[model]=dict(parity=probe,seconds=perf_counter()-start,
                    ideal_spatial_nonself_mean=float(m[0][va][...,e[0]!=e[1]].mean()),
                    ideal_temporal_nonself_mean=float(m[1][va][...,:-1].mean()),
                    logical_pairs=int(sum(v.size for v in moderate)),shots_per_replicate=int(sum(v.size for v in moderate)*SHOTS))
                np.savez_compressed(out/f"noise_{model}.npz",spatial=moderate[0],temporal=moderate[1])
            for seed in SEEDS:
                scenarios={}
                if moderate is not None:
                    anchor=0 if model==NOISE_MODELS[0] else 1
                    scenarios={"moderate":moderate,**{f"moderate_shots8192_r{r}":shot_for_anchor(moderate,seed,a.fold,r,anchor) for r in REPLICATES}}
                label=f"{model} s{seed}";stage(label)
                q,info,art=fit(x,y,tr,va,e,m,p,seed,a.threads,a.device,EPOCHS,scenarios,save=True,
                               record_initial=True,epoch_callback=callback(label))
                for k,v in q.items():pred[seed,model,k]=v
                art.update(model=model,anchor=ANCHOR[model],outer_fold=a.fold,fit_snapshot_ids=list(map(str,part.snapshot_id[tr])),
                           inner_threshold=selected[model]["inner_threshold"],initial_state_sha256=info["initial_state_sha256"])
                torch.save(art,out/"checkpoints"/f"{model}_s{seed}.pt")
                final.append(dict(model=model,anchor=ANCHOR[model],seed=seed,**{k:v for k,v in info.items() if k not in ("inference_seconds","history")},
                            inference_seconds_json=json.dumps(info["inference_seconds"]),history_json=json.dumps(info["history"])))
                print(f"outer {a.fold} {model} seed {seed} frozen refit complete",flush=True)
        stage("verify and save")
        fr=pd.DataFrame(final);check_matched(fr,["anchor","seed"]);fr.to_csv(out/"runtime.csv",index=False)
        rr=roster();scores=np.stack([pred[r["seed"],r["model"],r["id"]] for r in rr])
        np.savez_compressed(out/"oof_scores.npz",scores=scores,labels=y[va],storm_id=part.storm_id[va].astype(str),
              snapshot_id=part.snapshot_id[va].astype(str),bus_id=bus)
        write_json(out/"noise.json",noise_info)
        if len(inner_rows)!=24 or len(final)!=24 or (reporter is not None and reporter.state.done!=EPOCHS_PER_FOLD):raise ValueError("Incomplete fits or epochs")
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"outer_fold",fold=a.fold,inner_fits=24,refits=24,
                      prediction_runs=len(rr),epochs=EPOCHS_PER_FOLD,model_fit_performed=True))
    stage("done")
    print(f"Phase 11C outer fold {a.fold}: all {FITS_PER_FOLD} fits complete",flush=True)

def verify_fold(root,cfg,part,tr,va,inner,params):
    if read_json(root/"fixed_configs.json")!=params or read_json(root/"inner_folds.json")!=inner_evidence(part,inner):
        raise ValueError("Frozen matched configs or inner folds changed")
    selected=read_json(root/"selected.json")
    if set(selected)!=set(VARIANTS):raise ValueError("Threshold roster mismatch")
    with np.load(root/"inner_scores.npz",allow_pickle=False) as z:
        if not np.array_equal(z["snapshot_id"],part.snapshot_id[tr].astype(str)) or not np.array_equal(z["labels"],part.y[tr]):raise ValueError("Inner score alignment mismatch")
        scores=z["scores"]
    if scores.shape!=(len(VARIANTS),*part.y[tr].shape) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():raise ValueError("Inner score invalid")
    td=pd.read_csv(root/"inner_fits.csv",dtype={"initial_state_sha256":str});r=pd.read_csv(root/"runtime.csv",dtype={"initial_state_sha256":str})
    if (len(td)!=24 or set(zip(td.model,td.inner_fold))!={(m,i) for m in VARIANTS for i in range(3)} or set(td.seed)!={cfg["threshold_seed"]}
        or len(r)!=24 or set(zip(r.model,r.seed))!={(m,s) for m in VARIANTS for s in SEEDS} or len(list((root/"checkpoints").glob("*.pt")))!=24):
        raise ValueError("Incomplete fit roster")
    for frame in (td,r):
        if any(a!=ANCHOR[m] for m,a in zip(frame.model,frame.anchor)) or not all(len(json.loads(h))==EPOCHS for h in frame.history_json):raise ValueError("Fit history mismatch")
    check_matched(td,["anchor","inner_fold","seed"]);check_matched(r,["anchor","seed"])
    index={k:i for i,k in enumerate(tr)}
    for i,m in enumerate(VARIANTS):
        p=selected[m];t,f=threshold(part.y[tr],scores[i])
        if p["config"]!=params[m] or abs(t-p["inner_threshold"])>1e-12 or abs(f-p["inner_F2"])>1e-12:raise ValueError("Frozen threshold mismatch")
        ap=[float(average_precision_score(part.y[v].ravel(),scores[i,[index[k] for k in v]].ravel())) for _,v in inner]
        np.testing.assert_allclose(ap,td[td.model==m].sort_values("inner_fold").AP,atol=1e-12,rtol=0)
    noise=read_json(root/"noise.json")
    if set(noise)!=set(NOISE_MODELS):raise ValueError("Noise roster mismatch")
    for m,v in noise.items():
        if not v["parity"]["passed"]:raise ValueError("Parity failed")
        with np.load(root/f"noise_{m}.npz",allow_pickle=False) as z:
            if z["spatial"].shape!=(len(va),4,97) or z["temporal"].shape!=(len(va),33,4) or sum(z[k].size for k in z.files)!=v["logical_pairs"]:raise ValueError("Noise cache mismatch")
            if any(not np.isfinite(z[k]).all() or (z[k]<0).any() or (z[k]>1).any() for k in z.files):raise ValueError("Invalid noise probability")
    return selected,td,r,noise

def replay(scores,prior_scores,part,fold_id):
    rr=roster();old=prior_roster();rows=[]
    for m,oldm in ((VARIANTS[0],MODELS[-1]),(VARIANTS[6],MODELS[2])):
        for seed in SEEDS:
            i=next(i for i,r in enumerate(rr) if r["model"]==m and r["seed"]==seed and r["id"]=="ideal")
            j=next(i for i,r in enumerate(old) if r["model"]==oldm and r["seed"]==seed and r["id"]=="ideal")
            for f in range(4):
                ix=fold_id==f;diff=abs(scores[i,ix]-prior_scores[j,ix])
                rows.append(dict(model=m,prior_model=oldm,seed=seed,fold=f,mean_abs_score_diff=float(diff.mean()),
                                 max_abs_score_diff=float(diff.max()),AP_delta=float(average_precision_score(part.y[ix].ravel(),scores[i,ix].ravel())-average_precision_score(part.y[ix].ravel(),prior_scores[j,ix].ravel()))))
    return pd.DataFrame(rows)

def compute_tables(a,scores,part,fold_id,thresholds):
    n=len(roster())
    with LiveProgress({"bootstrap":n},"Phase 11C statistics",unit="score set",enabled=not a.no_progress) as live:
        with threadpool_limits(limits=a.threads):
            return tables(scores,part,fold_id,thresholds,on_progress=lambda d,t:live.refresh({"bootstrap":ProgressState(d,t,"paired bootstrap")}))

def summarize(a,git,cfg,part,bus,folds,fold_id,identity,derived,inners,prior_scores):
    rr=roster();scores=np.full((len(rr),*part.y.shape),np.nan,np.float32);thresholds=np.full((len(rr),4),np.nan)
    selected=[];td=[];runtime=[];noise=[];provenance=[]
    for f,(tr,va) in enumerate(folds):
        root=a.runs_root/f"fold{f}";m=check(root,identity,git,"outer_fold")
        if m["fold"]!=f or m["inner_fits"]!=24 or m["refits"]!=24 or m["prediction_runs"]!=len(rr) or m["epochs"]!=EPOCHS_PER_FOLD:raise ValueError("Incomplete outer fold")
        s,t,r,n=verify_fold(root,cfg,part,tr,va,inners[f],derived[f])
        selected.extend(dict(outer_fold=f,model=k,anchor=ANCHOR[k],**v) for k,v in s.items())
        td.append(t.assign(outer_fold=f));runtime.append(r.assign(outer_fold=f));noise.append(dict(outer_fold=f,models=n))
        provenance.append(dict(fold=f,manifest_sha256=sha256_file(root/"run_manifest.json")))
        with np.load(root/"oof_scores.npz",allow_pickle=False) as z:
            for k,v in (("labels",part.y[va]),("storm_id",part.storm_id[va].astype(str)),("snapshot_id",part.snapshot_id[va].astype(str)),("bus_id",bus)):
                if not np.array_equal(z[k],v):raise ValueError("Outer alignment mismatch")
            if z["scores"].shape!=(len(rr),*part.y[va].shape):raise ValueError("Outer score shape mismatch")
            scores[:,va]=z["scores"]
        for i,row in enumerate(rr):thresholds[i,f]=s[row["model"]]["inner_threshold"]
        print(f"Verified outer fold {f}, matched capacity and initialization",flush=True)
    result=compute_tables(a,scores,part,fold_id,thresholds)
    result["phase11b_replay"]=replay(scores,prior_scores,part,fold_id)
    with staged_directory(a.output_dir) as out:
        np.savez_compressed(out/"oof_scores.npz",scores=scores,thresholds=thresholds,labels=part.y,storm_id=part.storm_id.astype(str),
                            snapshot_id=part.snapshot_id.astype(str),bus_id=bus,fold_id=fold_id)
        for name,v in result.items():v.to_csv(out/f"{name}.csv",index=False)
        pd.concat(td,ignore_index=True).to_csv(out/"inner_fits.csv",index=False);pd.concat(runtime,ignore_index=True).to_csv(out/"runtime.csv",index=False)
        write_json(out/"selected.json",selected);write_json(out/"noise.json",noise);write_json(out/"roster.json",rr)
        info=dict(complete=True,outer_folds=4,inner_folds=3,variants=8,threshold_fits=96,refits=96,total_fits=192,
                  outer_prediction_runs=4*len(rr),oof_runs=len(rr),epochs=4*EPOCHS_PER_FOLD,
                  bootstrap_draws=BOOTSTRAP_DRAWS,independent_test_authorized=False)
        write_json(out/"summary.json",info)
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"summary",model_fit_performed=False,fold_provenance=provenance))
    print(json.dumps(info,indent=2))

def verify(a,git,part,bus,fold_id,identity,prior_scores):
    check(a.run,identity,git,"summary")
    if read_json(a.run/"roster.json")!=roster():raise ValueError("Roster mismatch")
    with np.load(a.run/"oof_scores.npz",allow_pickle=False) as z:
        for k,v in (("labels",part.y),("storm_id",part.storm_id.astype(str)),("snapshot_id",part.snapshot_id.astype(str)),("bus_id",bus),("fold_id",fold_id)):
            if not np.array_equal(z[k],v):raise ValueError("Alignment mismatch")
        scores=z["scores"];thresholds=z["thresholds"]
    result=compute_tables(a,scores,part,fold_id,thresholds);result["phase11b_replay"]=replay(scores,prior_scores,part,fold_id)
    for name,v in result.items():pd.testing.assert_frame_equal(pd.read_csv(a.run/f"{name}.csv",float_precision="round_trip"),v,check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    print(json.dumps(dict(verified=True,summary_tables=len(result),independent_test_authorized=False),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["audit","fold","summarize","verify"])
    p.add_argument("--dataset",type=Path,default=DATASET);p.add_argument("--phase10",type=Path,required=True)
    p.add_argument("--phase11a",type=Path,required=True);p.add_argument("--phase11b",type=Path,required=True)
    p.add_argument("--fold",type=int,choices=range(4));p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--threads",type=int,default=2);p.add_argument("--output-dir",type=Path);p.add_argument("--runs-root",type=Path);p.add_argument("--run",type=Path)
    p.add_argument("--progress-file",type=Path);p.add_argument("--no-progress",action="store_true")
    a=p.parse_args();reporter=None
    try:
        if a.threads<1:raise ValueError("Positive threads required")
        if a.stage in ("fold","summarize") and (a.output_dir is None or a.output_dir.exists()):raise ValueError("Fresh output required")
        if a.stage=="fold" and a.fold is None:raise ValueError("Specify --fold")
        if a.stage=="summarize" and a.runs_root is None:raise ValueError("Specify --runs-root")
        if a.stage=="verify" and a.run is None:raise ValueError("Specify --run")
        if a.stage=="fold" and a.progress_file is not None:
            if a.progress_file.exists():raise ValueError("Fresh progress file required")
            if a.output_dir.resolve() in a.progress_file.resolve().parents:raise ValueError("Progress file must be outside staged scientific output")
            reporter=ProgressReporter(a.progress_file,EPOCHS_PER_FOLD,"audit")
        git=clean_commit();cfg,part,e,bus,folds,fold_id,identity,derived,inners,prior_scores=scope(a)
        if a.stage=="audit":
            print(json.dumps({"passed":True,"training_storms":len(set(part.storm_id)),"frozen_anchors":[dict(fold=f,quantum_hidden=derived[f][VARIANTS[0]]["hidden"],separable_hidden=derived[f][VARIANTS[6]]["hidden"]) for f in range(4)],"fits":192,"epochs":4*EPOCHS_PER_FOLD},indent=2))
        elif a.stage=="fold":fit_outer(a,git,cfg,part,e,bus,folds,fold_id,identity,derived,inners,prior_scores,reporter)
        elif a.stage=="summarize":summarize(a,git,cfg,part,bus,folds,fold_id,identity,derived,inners,prior_scores)
        else:verify(a,git,part,bus,fold_id,identity,prior_scores)
        return 0
    except Exception as e:
        if reporter:reporter.set_stage("failed")
        print(f"Phase 11C failed: {type(e).__name__}: {e}",flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
