"""Integrated Phase 12: training-only dual-branch physics fidelity experiment."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from scripts.run_phase11d import scope as scope11d, DATASET
from scripts.run_phase11b import inner_evidence
from scripts.run_phase11c import check_matched
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,inventory,verify_inventory,versions
from src.phase2_data import sha256_file
from src.phase11b_analysis import threshold
from src.phase12_kernel import prepare,noise_maps,noisy_shots,LANDMARKS,A_WIDTH,TRIALS,ALIGN_PER_CLASS,RIDGE
from src.phase12_analysis import (MODELS,LOW,PRIMARY,FRACTIONS,SEEDS,SHOTS,REPLICATES,EPOCHS,FITS_PER_FOLD,
    EPOCHS_PER_FOLD,BOOTSTRAP_DRAWS,BOOTSTRAP_SEED,model_list,roster,storm_subset,tables,curve)
from src.progress import ProgressReporter,LiveProgress,ProgressState

ROOT=Path(__file__).resolve().parents[1];GATE=ROOT/"configs/approved_phase12.json"

def scope(a):
    cfg=read_json(GATE)
    expected=dict(gate="12",status="approved_integrated_development",risk_threshold=.43,fractions=list(FRACTIONS),
        seeds=list(SEEDS),epochs=EPOCHS,outer_folds=4,inner_folds=3,alignment_trials=TRIALS,
        alignment_max_per_class=ALIGN_PER_CLASS,landmarks=LANDMARKS,ridge=RIDGE,production_qubits=4,
        scaling_diagnostic_qubits=[4,6,8],noise_profile="moderate",shots=SHOTS,replicates=list(REPLICATES),
        bootstrap_draws=BOOTSTRAP_DRAWS,bootstrap_seed=BOOTSTRAP_SEED,models={k:list(v) for k,v in MODELS.items()},
        reduced_data_models=list(LOW),graph_anchor="phase11b_plain_selected",primary_metric="equal_outer_fold_AP",practical_delta_AP=.02)
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError("Unapproved Phase12 config")
    _,part,e,bus,folds,fold_id,identity,anchors,inners=scope11d(a)
    summary=a.phase11d/"summary-v1";m=read_json(summary/"run_manifest.json")
    prior_git={"commit":cfg["phase11d_commit"],"tracked_worktree_dirty":False}
    if (sha256_file(summary/"run_manifest.json")!=cfg["phase11d_manifest_sha256"] or m["identity"]!=identity or
        m["git"]!=prior_git or m["phase"]!="11D" or m["stage"]!="summary" or not m["complete"] or
        m["heldout_model_predictions_generated"] or m["original_validation_predictions_generated"] or
        cfg["dataset_id"]!=identity["dataset_id"]):raise ValueError("Accepted Phase11D summary changed")
    verify_inventory(summary,"run_manifest.json",m)
    for f in range(4):
        p=a.phase11d/"runs-v1"/f"fold{f}";old=read_json(p/"run_manifest.json");verify_inventory(p,"run_manifest.json",old)
        if (old["identity"]!=identity or old["git"]!=prior_git or old["fold"]!=f or not old["complete"] or
            m["fold_provenance"][f]!={"fold":f,"manifest_sha256":sha256_file(p/"run_manifest.json")}):
            raise ValueError("Prior worker lineage changed")
    with np.load(summary/"oof_scores.npz",allow_pickle=False) as z:
        for k,v in (("labels",part.y),("snapshot_id",part.snapshot_id.astype(str)),("storm_id",part.storm_id.astype(str)),("bus_id",bus),("fold_id",fold_id)):
            if not np.array_equal(z[k],v):raise ValueError("Phase11D OOF alignment changed")
    return cfg,part,e,bus,folds,fold_id,{**identity,"gate12_sha256":sha256_file(GATE),"phase11d_manifest_sha256":cfg["phase11d_manifest_sha256"]},anchors,inners

def manifest(root,identity,git,stage,**kwargs):
    return dict(phase="12",stage=stage,complete=True,git=git,identity=identity,packages=versions(),
        created_utc=datetime.now(timezone.utc).isoformat(),cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        prediction_partitions=["training_nested_grouped_oof"],heldout_model_predictions_generated=False,
        original_validation_predictions_generated=False,calibration_performed=False,
        independent_confirmation="blocked_new_storms_required",**kwargs,file_sha256=inventory(root,"run_manifest.json"))

def check(root,identity,git,stage):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="12" or m["stage"]!=stage or m["git"]!=git or m["identity"]!=identity or not m["complete"] or
        m["heldout_model_predictions_generated"] or m["original_validation_predictions_generated"] or m["calibration_performed"]):
        raise ValueError("Phase12 provenance mismatch")
    return m

def maps_seed(fold,k,frac):return int(np.random.SeedSequence([12031,fold,k,frac]).generate_state(1)[0])
def features(a,b,model):
    aa,bb,_=MODELS[model];return np.concatenate([a[aa],b[bb]],axis=-1)
def conf(p,m):return {**p,"adaptive":MODELS[m][2]}
def bank_record(bank,part,bus,tr,va):
    ix=np.array(bank["landmark_indices"]);q=np.array(bank["alignment_indices"])
    return {**bank,"fit_snapshot_ids":part.snapshot_id[tr].astype(str).tolist(),
        "assessment_snapshot_ids":part.snapshot_id[va].astype(str).tolist(),
        "landmark_snapshot_ids":part.snapshot_id[ix[:,0]].astype(str).tolist(),
        "landmark_bus_ids":bus[ix[:,1]].tolist(),"alignment_snapshot_ids":part.snapshot_id[q[:,0]].astype(str).tolist(),
        "alignment_bus_ids":bus[q[:,1]].tolist()}

def scenarios(a,b,ma,mb,ap,raw,bank,part,va,fold,seed,model):
    wanted=[r for r in roster(100) if r["seed"]==seed and r["model"]==model and r["id"]!="ideal"]
    out={};aa,bb,_=MODELS[model];ai=a[aa][va];bi=b[bb][va]
    # Only noisy branches replaced. Sample each replicate once, common across
    # a/b/joint conditions, and identically seeded across model comparisons.
    sampled={r:noisy_shots(ap,raw,bank,seed,fold,r,part.y[va].shape) for r in REPLICATES} if wanted else {}
    for r in wanted:
        na,nb=(ma,mb) if not r["shots"] else sampled[r["replicate"]]
        use_a=r["profile"] in ("a_moderate","ab_moderate")
        use_b=r["profile"] in ("b_moderate","ab_moderate")
        out[r["id"]]=np.concatenate([na if use_a else ai,nb if use_b else bi],axis=-1)
    return out

def fit_outer(a,git,cfg,part,e,bus,folds,fold_id,identity,anchors,inners,reporter):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase12_graph import fit
    f=a.fold;tr,va=folds[f];p=anchors[f];x=part.X_angle;y=part.y
    def stage(s):
        if reporter:reporter.set_stage(s)
        else:print(s,flush=True)
    def callback(label):
        return (lambda ep:reporter.update(1,f"{label} e{ep}/{EPOCHS}")) if reporter else None
    with staged_directory(a.output_dir) as out,threadpool_limits(limits=a.threads):
        write_json(out/"graph_config.json",p)
        for frac in FRACTIONS:
            dest=out/f"p{frac}";dest.mkdir();(dest/"checkpoints").mkdir()
            models=model_list(frac);selected_tr,inner=storm_subset(part,tr,inners[f],frac,f)
            write_json(dest/"inner_folds.json",inner_evidence(part,inner))
            write_json(dest/"subset.json",dict(fraction=frac,fit_snapshot_ids=part.snapshot_id[selected_tr].astype(str).tolist(),
                fit_storm_ids=sorted(set(map(str,part.storm_id[selected_tr]))),available_storms=len(set(part.storm_id[tr]))))
            score={m:np.full(y.shape,np.nan,np.float32) for m in models};rows=[];runtime=[];banks=[];selected={};pred={}
            for k,(it,iv) in enumerate(inner):
                stage(f"p{frac} i{k} fit kernels");am,bm,bank=prepare(part,it,iv,maps_seed(f,k,frac),lambda s:stage(f"p{frac} i{k} {s}"))
                banks.append(bank_record(bank,part,bus,it,iv))
                for m in models:
                    label=f"p{frac} i{k} {m}";stage(label)
                    q,info,_=fit(x,y,it,iv,e,features(am,bm,m),conf(p,m),42,a.threads,a.device,EPOCHS,epoch_callback=callback(label))
                    score[m][iv]=q["ideal"]
                    rows.append(dict(model=m,seed=42,inner_fold=k,AP=float(average_precision_score(y[iv].ravel(),q["ideal"].ravel())),
                        fit_seconds=info["fit_seconds"],parameter_count=info["parameter_count"],initial_state_sha256=info["initial_state_sha256"],history_json=json.dumps(info["history"])))
            for m in models:
                if not np.isfinite(score[m][selected_tr]).all() or np.isfinite(score[m][np.setdiff1d(np.arange(len(y)),selected_tr)]).any():
                    raise ValueError("Invalid inner OOF coverage")
                t,q=threshold(y[selected_tr],score[m][selected_tr]);selected[m]=dict(config=conf(p,m),inner_threshold=t,inner_F2=q)
            td=pd.DataFrame(rows);check_matched(td,["inner_fold","seed"]);td.to_csv(dest/"inner_fits.csv",index=False)
            write_json(dest/"selected.json",selected)
            np.savez_compressed(dest/"inner_scores.npz",scores=np.stack([score[m][selected_tr] for m in models]),labels=y[selected_tr],
                snapshot_id=part.snapshot_id[selected_tr].astype(str))
            # All inner thresholds frozen before outer prediction.
            stage(f"p{frac} outer fit kernels");am,bm,bank=prepare(part,selected_tr,va,maps_seed(f,3,frac),lambda s:stage(f"p{frac} outer {s}"),scaling=frac==100)
            banks.append(bank_record(bank,part,bus,selected_tr,va));write_json(dest/"banks.json",banks)
            noise=None
            if frac==100:
                noise=noise_maps(part,va,bank,f,stage);ma,mb,ap,raw,meta=noise
                np.savez_compressed(dest/"noise.npz",a_probabilities=ap,b_survival=raw);write_json(dest/"noise.json",meta)
            for m in models:
                feat=features(am,bm,m)
                for seed in SEEDS:
                    sc=scenarios(am,bm,*noise[:4],bank,part,va,f,seed,m) if noise else {}
                    label=f"p{frac} {m} s{seed}";stage(label)
                    q,info,art=fit(x,y,selected_tr,va,e,feat,conf(p,m),seed,a.threads,a.device,EPOCHS,sc,save=True,epoch_callback=callback(label))
                    for k,v in q.items():pred[seed,m,k]=v
                    art.update(model=m,fraction=frac,outer_fold=f,bank=banks[-1],fit_snapshot_ids=part.snapshot_id[selected_tr].astype(str).tolist(),
                        inner_threshold=selected[m]["inner_threshold"],initial_state_sha256=info["initial_state_sha256"])
                    torch.save(art,dest/"checkpoints"/f"{m}_s{seed}.pt")
                    runtime.append(dict(model=m,seed=seed,**{k:v for k,v in info.items() if k not in ("inference_seconds","history")},
                        inference_seconds_json=json.dumps(info["inference_seconds"]),history_json=json.dumps(info["history"])))
                    print(f"fold {f} p{frac} {m} seed {seed} complete",flush=True)
            fr=pd.DataFrame(runtime);check_matched(fr,["seed"]);fr.to_csv(dest/"runtime.csv",index=False)
            rr=roster(frac);scores=np.stack([pred[r["seed"],r["model"],r["id"]] for r in rr])
            np.savez_compressed(dest/"oof_scores.npz",scores=scores,labels=y[va],snapshot_id=part.snapshot_id[va].astype(str),
                storm_id=part.storm_id[va].astype(str),bus_id=bus)
            if len(rows)!=len(models)*3 or len(runtime)!=len(models)*3:raise ValueError("Incomplete fraction")
        if reporter and reporter.state.done!=EPOCHS_PER_FOLD:raise ValueError("Incomplete epoch progress")
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"outer_fold",fold=f,fits=FITS_PER_FOLD,epochs=EPOCHS_PER_FOLD,
                   prediction_runs=sum(len(roster(i)) for i in FRACTIONS)))
    stage("done")

def compare_meta(a,b,key=""):
    # Timing fields measured on replay differ; everything else must agree.
    if isinstance(a,dict):
        if not isinstance(b,dict) or set(a)!=set(b):raise ValueError("Metadata keys changed "+key)
        for k in a:
            if k!="seconds":compare_meta(a[k],b[k],key+"/"+k)
    elif isinstance(a,list):
        if not isinstance(b,list) or len(a)!=len(b):raise ValueError("Metadata list changed "+key)
        for i,(x,y) in enumerate(zip(a,b)):compare_meta(x,y,key+f"/{i}")
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        if not np.isclose(a,b,rtol=1e-7,atol=1e-8):raise ValueError("Metadata numeric change "+key)
    elif a!=b:raise ValueError("Metadata changed "+key)

def verify_fraction(dest,part,bus,tr,va,inner,p,f,frac,rebuild=True):
    models=model_list(frac);fit,inn=storm_subset(part,tr,inner,frac,f)
    if read_json(dest/"inner_folds.json")!=inner_evidence(part,inn):raise ValueError("Inner fold mismatch")
    sub=read_json(dest/"subset.json")
    if sub!=dict(fraction=frac,fit_snapshot_ids=part.snapshot_id[fit].astype(str).tolist(),
        fit_storm_ids=sorted(set(map(str,part.storm_id[fit]))),available_storms=len(set(part.storm_id[tr]))):raise ValueError("Subset mismatch")
    banks=read_json(dest/"banks.json")
    if len(banks)!=4:raise ValueError("Bank count")
    for k,(a,b) in enumerate([*inn,(fit,va)]):
        if rebuild:
            _,_,bank=prepare(part,a,b,maps_seed(f,k,frac),scaling=frac==100 and k==3)
            compare_meta(banks[k],bank_record(bank,part,bus,a,b))
    sel=read_json(dest/"selected.json")
    with np.load(dest/"inner_scores.npz",allow_pickle=False) as z:
        if not np.array_equal(z["labels"],part.y[fit]) or not np.array_equal(z["snapshot_id"],part.snapshot_id[fit].astype(str)):raise ValueError("Inner score alignment")
        pred=z["scores"]
    if pred.shape!=(len(models),*part.y[fit].shape) or not np.isfinite(pred).all() or (pred<0).any() or (pred>1).any() or set(sel)!=set(models):raise ValueError("Inner score roster")
    td=pd.read_csv(dest/"inner_fits.csv",dtype={"initial_state_sha256":str});rt=pd.read_csv(dest/"runtime.csv",dtype={"initial_state_sha256":str})
    if (len(td)!=3*len(models) or set(zip(td.model,td.inner_fold,td.seed))!={(m,k,42) for m in models for k in range(3)} or
        len(rt)!=3*len(models) or set(zip(rt.model,rt.seed))!={(m,s) for m in models for s in SEEDS} or
        {p.name for p in (dest/"checkpoints").glob("*.pt")}!={f"{m}_s{s}.pt" for m in models for s in SEEDS}):
        raise ValueError("Fit roster mismatch")
    for frame in (td,rt):
        if not all(len(json.loads(v))==EPOCHS and np.isfinite(json.loads(v)).all() for v in frame.history_json):raise ValueError("Fit history mismatch")
    check_matched(td,["inner_fold","seed"]);check_matched(rt,["seed"])
    index={v:i for i,v in enumerate(fit)}
    for j,m in enumerate(models):
        t,q=threshold(part.y[fit],pred[j])
        compare_meta(sel[m],dict(config=conf(p,m),inner_threshold=t,inner_F2=q))
        aps=[average_precision_score(part.y[b].ravel(),pred[j,[index[i] for i in b]].ravel()) for a,b in inn]
        np.testing.assert_allclose(aps,td[td.model==m].sort_values("inner_fold").AP,atol=1e-12,rtol=0)
    rr=roster(frac)
    for _,row in rt.iterrows():
        timers=json.loads(row.inference_seconds_json)
        if set(timers)!={r["id"] for r in rr if r["model"]==row.model and r["seed"]==row.seed} or any(not np.isfinite(v) or v<0 for v in timers.values()):
            raise ValueError("Inference condition roster")
    with np.load(dest/"oof_scores.npz",allow_pickle=False) as z:
        for key,val in (("labels",part.y[va]),("snapshot_id",part.snapshot_id[va].astype(str)),("storm_id",part.storm_id[va].astype(str)),("bus_id",bus)):
            if not np.array_equal(z[key],val):raise ValueError("OOF alignment")
        scores=z["scores"]
    if scores.shape!=(len(rr),*part.y[va].shape) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():raise ValueError("Invalid OOF")
    if frac==100:
        note=read_json(dest/"noise.json")
        with np.load(dest/"noise.npz",allow_pickle=False) as z:
            ap=z["a_probabilities"];b=z["b_survival"]
        n=part.y[va].size
        if ap.shape!=(n*4,16) or b.shape!=(n,LANDMARKS) or not np.isfinite(ap).all() or not np.isfinite(b).all() or (ap<0).any() or (b<0).any() or (b>1).any() or not np.allclose(ap.sum(1),1):
            raise ValueError("Invalid noise probabilities")
        if not note["parity"]["passed"] or note["a_circuits"]!=len(ap) or note["b_pairs"]!=b.size or note["a_shots_per_replicate"]!=len(ap)*SHOTS or note["b_shots_per_replicate"]!=b.size*SHOTS:
            raise ValueError("Noise evidence incomplete")
    else:note={}
    return scores,np.array([sel[r["model"]]["inner_threshold"] for r in rr]),td,rt,banks,sub,note

def collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners,rebuild=True):
    scores={i:np.full((len(roster(i)),*part.y.shape),np.nan,np.float32) for i in FRACTIONS}
    th={i:np.full((len(roster(i)),4),np.nan) for i in FRACTIONS}
    td=[];rt=[];diag=[];subsets=[];noise=[];provenance=[]
    with threadpool_limits(limits=a.threads):
        for f,(tr,va) in enumerate(folds):
            root=a.runs_root/f"fold{f}";m=check(root,identity,git,"outer_fold")
            if (m["fold"],m["fits"],m["epochs"])!=(f,FITS_PER_FOLD,EPOCHS_PER_FOLD):raise ValueError("Fold roster")
            if read_json(root/"graph_config.json")!=anchors[f]:raise ValueError("Graph anchor")
            provenance.append(dict(fold=f,manifest_sha256=sha256_file(root/"run_manifest.json")))
            for frac in FRACTIONS:
                s,t,u,v,banks,sub,n=verify_fraction(root/f"p{frac}",part,bus,tr,va,inners[f],anchors[f],f,frac,rebuild)
                scores[frac][:,va]=s;th[frac][:,f]=t;td.append(u.assign(outer_fold=f,fraction=frac));rt.append(v.assign(outer_fold=f,fraction=frac))
                subsets.append(dict(outer_fold=f,**sub));noise.append(dict(outer_fold=f,fraction=frac,**n))
                for k,bank in enumerate(banks):
                    for family,meta in bank["models"].items():diag.append(dict(outer_fold=f,fraction=frac,fit_group=k,family=family,
                        params_json=json.dumps(meta["params"]),kernel_seconds=meta["seconds"],fit_pairs=meta["fit_pairs"],assessment_pairs=meta["assessment_pairs"],gram_pairs=meta["gram_pairs"],alignment_pair_evaluations=meta["alignment_pair_evaluations"],**meta["diagnostic"]))
                    for family,val in bank["a_diagnostics"].items():diag.append(dict(outer_fold=f,fraction=frac,fit_group=k,family="A_"+family,**val))
                    diag.append(dict(outer_fold=f,fraction=frac,fit_group=k,family="fixed_11d",**bank["fixed_11d"]))
                    for probe in bank["scaling"]:diag.append(dict(outer_fold=f,fraction=frac,fit_group=k,family=f"scale_{probe['qubits']}q",**probe))
                print(f"verified fold {f} fraction {frac}",flush=True)
    return scores,th,pd.concat(td,ignore_index=True),pd.concat(rt,ignore_index=True),pd.DataFrame(diag),subsets,noise,provenance

def compute(a,scores,part,fold,th):
    result={};frames=[]
    total=sum(len(roster(i)) for i in FRACTIONS)+len(FRACTIONS)*len(LOW)*len(SEEDS)
    done=0
    with threadpool_limits(limits=a.threads),LiveProgress({"statistics":total},"Phase 12 statistics",unit="score set",enabled=not a.no_progress) as live:
        for frac in FRACTIONS:
            data=tables(scores[frac],part,fold,th[frac],frac,on_progress=lambda d,t:live.refresh({"statistics":ProgressState(done+d,total,f"p{frac} bootstrap")}))
            for k,v in data.items():result.setdefault(k,[]).append(v.assign(fraction=frac))
            done+=len(roster(frac))
        cr=curve(scores,th,part,fold,on_progress=lambda d,t:live.refresh({"statistics":ProgressState(done+d,total,"learning curves")}))
    return {**{k:pd.concat(v,ignore_index=True) for k,v in result.items()},"learning_curve_paired":cr}

def decision(result,cfg):
    b=result["paired_storm_bootstrap"]
    b=b[(b.fraction==100)&(b.model==PRIMARY)&(b.profile=="ideal")&(b.control_profile=="ideal")&(b.metric=="equal_fold_AP")]
    required=("plain","quantum_a","quantum_b","classical_ab","classical_a_poly","quantum_a_rbf","quantum_a_sep","classical_a_quantum_b")
    ix=b.set_index("control").loc[list(required)]
    primary=bool((ix.ci95_low>0).all() and (ix.delta>=cfg["practical_delta_AP"]).all())
    c=result["learning_curve_paired"];c=c[c.availability=="mean_low_three"]
    sample=bool((c.ci95_low>0).all() and (c.delta>=cfg["practical_delta_AP"]).all())
    return dict(full_data_development_signal=primary,sample_efficiency_development_signal=sample,
        practical_delta_AP=cfg["practical_delta_AP"],required_full_controls=list(required),
        predictive_quantum_advantage_established=False,computational_quantum_advantage_established=False,
        independent_confirmation="blocked_new_storms_required",scope="conditional exploratory development, not independent confirmation")

def summarize(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners):
    s,t,td,rt,diag,subs,noise,prov=collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
    result=compute(a,s,part,fold_id,t)
    with staged_directory(a.output_dir) as out:
        for frac in FRACTIONS:
            np.savez_compressed(out/f"oof_p{frac}.npz",scores=s[frac],thresholds=t[frac],labels=part.y,storm_id=part.storm_id.astype(str),
                snapshot_id=part.snapshot_id.astype(str),bus_id=bus,fold_id=fold_id)
        for k,v in {**result,"inner_fits":td,"runtime":rt,"kernel_diagnostics":diag}.items():v.to_csv(out/f"{k}.csv",index=False)
        write_json(out/"roster.json",{str(i):roster(i) for i in FRACTIONS});write_json(out/"subsets.json",subs);write_json(out/"noise.json",noise)
        info=dict(complete=True,total_fits=4*FITS_PER_FOLD,epochs=4*EPOCHS_PER_FOLD,oof_runs=sum(len(roster(i)) for i in FRACTIONS),
            outer_prediction_runs=4*sum(len(roster(i)) for i in FRACTIONS),**decision(result,cfg))
        if clean_commit()!=git:raise ValueError("Source changed during summary")
        write_json(out/"summary.json",info);write_json(out/"run_manifest.json",manifest(out,identity,git,"summary",fold_provenance=prov))
    print(json.dumps(info,indent=2))

def verify(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners):
    m=check(a.run,identity,git,"summary")
    # Full bank reconstruction was already required in summarize; recheck all
    # hashed bank evidence and fit/threshold/score consistency, then replay stats.
    s,t,td,rt,diag,subs,noise,prov=collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners,rebuild=False)
    if m["fold_provenance"]!=prov or read_json(a.run/"subsets.json")!=subs or read_json(a.run/"noise.json")!=noise or read_json(a.run/"roster.json")!={str(i):roster(i) for i in FRACTIONS}:raise ValueError("Summary provenance mismatch")
    for f in FRACTIONS:
        with np.load(a.run/f"oof_p{f}.npz",allow_pickle=False) as z:
            for k,v in (("scores",s[f]),("thresholds",t[f]),("labels",part.y),("snapshot_id",part.snapshot_id.astype(str)),("storm_id",part.storm_id.astype(str)),("bus_id",bus),("fold_id",fold_id)):
                if not np.array_equal(z[k],v):raise ValueError("Summary score mismatch")
    result=compute(a,s,part,fold_id,t)
    for k,v in {**result,"inner_fits":td,"runtime":rt,"kernel_diagnostics":diag}.items():
        z=pd.read_csv(a.run/f"{k}.csv",float_precision="round_trip")
        # mixed integer/string availability column serializes as text
        if k=="learning_curve_paired":v=v.assign(availability=v.availability.astype(str))
        pd.testing.assert_frame_equal(z,v,check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    if any(read_json(a.run/"summary.json")[k]!=v for k,v in decision(result,cfg).items()):raise ValueError("Decision mismatch")
    print(json.dumps(dict(verified=True,summary_tables=len(result),independent_confirmation="blocked_new_storms_required"),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=["audit","fold","summarize","verify"]);p.add_argument("--dataset",type=Path,default=DATASET)
    for phase in ("phase10","phase11a","phase11b","phase11c","phase11d"):p.add_argument("--"+phase,type=Path,required=True)
    p.add_argument("--fold",type=int,choices=range(4));p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--threads",type=int,default=2);p.add_argument("--output-dir",type=Path);p.add_argument("--runs-root",type=Path)
    p.add_argument("--run",type=Path);p.add_argument("--progress-file",type=Path);p.add_argument("--no-progress",action="store_true")
    a=p.parse_args();reporter=None
    try:
        if a.threads<1:raise ValueError("Positive threads required")
        if a.stage in ("fold","summarize") and (a.output_dir is None or a.output_dir.exists()):raise ValueError("Fresh output required")
        if a.stage=="fold" and a.fold is None:raise ValueError("Specify fold")
        if a.stage in ("summarize","verify") and a.runs_root is None:raise ValueError("Specify runs root")
        if a.stage=="verify" and a.run is None:raise ValueError("Specify summary run")
        if a.stage=="fold" and a.progress_file:
            if a.progress_file.exists() or a.output_dir.resolve() in a.progress_file.resolve().parents:raise ValueError("Fresh progress path required")
            reporter=ProgressReporter(a.progress_file,EPOCHS_PER_FOLD,"audit")
        git=clean_commit()
        with threadpool_limits(limits=a.threads):cfg,part,e,bus,folds,fold_id,identity,anchors,inners=scope(a)
        if a.stage=="audit":
            sizes=[]
            for f,(tr,va) in enumerate(folds):
                for frac in FRACTIONS:
                    fit,inn=storm_subset(part,tr,inners[f],frac,f)
                    sizes.append(dict(fold=f,fraction=frac,storms=len(set(part.storm_id[fit])),snapshots=len(fit)))
            print(json.dumps(dict(passed=True,fits=4*FITS_PER_FOLD,epochs=4*EPOCHS_PER_FOLD,subsets=sizes),indent=2))
        elif a.stage=="fold":fit_outer(a,git,cfg,part,e,bus,folds,fold_id,identity,anchors,inners,reporter)
        elif a.stage=="summarize":summarize(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
        else:verify(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
        return 0
    except Exception as exc:
        if reporter:reporter.set_stage("failed")
        print(f"Phase 12 failed: {type(exc).__name__}: {exc}",flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
