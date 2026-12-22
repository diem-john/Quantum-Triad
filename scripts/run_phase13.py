"""Phase 13: nested cross-fitted residual quantum kernel, immutable evaluation."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.run_phase12 import scope as scope12,check as check12,compare_meta,bank_record,DATASET
from scripts.run_phase11b import inner_evidence
from scripts.run_phase11c import check_matched
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,inventory,verify_inventory,versions
from src.phase2_data import sha256_file
from src.phase11b_analysis import threshold
from src.phase12_kernel import a_feature,noise_maps,noisy_shots,LANDMARKS,A_WIDTH,TRIALS
from src.phase13_kernel import GRID,RIDGES,SCALES,prepare,grid_predict,selected_head,predict
from src.phase13_analysis import (MODELS,PRIMARY,REQUIRED,NOISE,FRACTIONS,SEEDS,SHOTS,REPLICATES,EPOCHS,FITS_PER_FOLD,
    EPOCHS_PER_FOLD,BOOTSTRAP_DRAWS,BOOTSTRAP_SEED,roster,storm_subset,select_grid,tables,curve,decision)
from src.progress import ProgressReporter,LiveProgress,ProgressState

ROOT=Path(__file__).resolve().parents[1];GATE=ROOT/"configs/approved_phase13.json"
BASES=("q","c")

def scope(a):
    cfg=read_json(GATE)
    expected=dict(gate="13",status="approved_residual_development",risk_threshold=.43,fractions=list(FRACTIONS),seeds=list(SEEDS),
        epochs=EPOCHS,outer_folds=4,inner_folds=3,deep_crossfit_groups=3,alignment_trials=TRIALS,landmarks=LANDMARKS,
        models={k:list(v) for k,v in MODELS.items()},grid=[list(v) for v in GRID],bootstrap_draws=BOOTSTRAP_DRAWS,bootstrap_seed=BOOTSTRAP_SEED,
        practical_delta_AP=.02,primary_model=PRIMARY,required_controls=list(REQUIRED),noise_profile="moderate",shots=SHOTS,replicates=list(REPLICATES))
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError("Unapproved Phase13 protocol")
    _,part,e,bus,folds,fold_id,identity,anchors,inners=scope12(a)
    root=a.phase12;summary=root/"summary";pm=read_json(summary/"run_manifest.json")
    pg=dict(commit=cfg["phase12_commit"],tracked_worktree_dirty=False)
    if sha256_file(summary/"run_manifest.json")!=cfg["phase12_manifest_sha256"] or cfg["dataset_id"]!=identity["dataset_id"]:
        raise ValueError("Accepted Phase12 provenance changed")
    check12(summary,identity,pg,"summary")
    for f in range(4):
        path=root/"runs"/f"fold{f}";m=check12(path,identity,pg,"outer_fold")
        if m["fold"]!=f or pm["fold_provenance"][f]!=dict(fold=f,manifest_sha256=sha256_file(path/"run_manifest.json")):
            raise ValueError("Prior fold provenance changed")
    for frac in FRACTIONS:
        with np.load(summary/f"oof_p{frac}.npz",allow_pickle=False) as z:
            for k,v in (("labels",part.y),("snapshot_id",part.snapshot_id.astype(str)),("storm_id",part.storm_id.astype(str)),("bus_id",bus),("fold_id",fold_id)):
                if not np.array_equal(z[k],v):raise ValueError("Prior OOF alignment changed")
    return cfg,part,e,bus,folds,fold_id,{**identity,"gate13_sha256":sha256_file(GATE),"phase12_manifest_sha256":cfg["phase12_manifest_sha256"]},anchors,inners

def manifest(root,identity,git,stage,**extra):
    return dict(phase="13",stage=stage,complete=True,git=git,identity=identity,packages=versions(),
        created_utc=datetime.now(timezone.utc).isoformat(),cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        prediction_partitions=["training_nested_grouped_oof"],heldout_model_predictions_generated=False,
        original_validation_predictions_generated=False,calibration_performed=False,
        independent_confirmation="blocked_new_storms_required",**extra,file_sha256=inventory(root,"run_manifest.json"))

def check(root,identity,git,stage):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"],m["stage"],m["git"],m["identity"],m["complete"])!=("13",stage,git,identity,True) or any(m[k] for k in
        ("heldout_model_predictions_generated","original_validation_predictions_generated","calibration_performed")):raise ValueError("Phase13 provenance mismatch")
    return m

def split_groups(part,tr,inner,frac,fold):
    fit,inn=storm_subset(part,tr,inner,frac,fold)
    # Three archived groups; one model trained on group j predicts both others.
    # The inner correction uses only predictions of group j from the OTHER fit
    # group, never from the inner assessment group.
    groups=[v for _,v in inn]
    for j,g in enumerate(groups):
        if not len(g) or len(np.unique(part.y[g]))!=2:raise ValueError("Deep crossfit group lacks class")
        other=np.setdiff1d(fit,g)
        if set(part.storm_id[g])&set(part.storm_id[other]):raise ValueError("Deep group leakage")
    return fit,inn,groups

def position(fit):
    return {int(v):i for i,v in enumerate(fit)}
def pos(index,rows):
    return np.array([index[int(v)] for v in rows],int)
def map_seed(f,frac,k):
    return int(np.random.SeedSequence([13031,f,frac,k]).generate_state(1)[0])

def crossfit_for_inner(deep,fit,groups,k,it):
    index=position(fit);out={}
    for ai,a in enumerate(BASES):
        pred=np.full(deep.shape[2:],np.nan,np.float32)
        j,l=[j for j in range(3) if j!=k]
        pred[pos(index,groups[j])]=deep[ai,l,pos(index,groups[j])]
        pred[pos(index,groups[l])]=deep[ai,j,pos(index,groups[l])]
        v=pred[pos(index,it)]
        if not np.isfinite(v).all() or np.isfinite(pred[pos(index,groups[k])]).any():raise ValueError("Invalid inner crossfit")
        out[a]=v
    return out

def a_maps(part,fit,va):
    x=part.X_angle;n=x.shape[1];ix=np.r_[fit,va];raw=x[ix].reshape(-1,4,4);out={}
    for a,kind in (("q","quantum"),("c","classical")):
        out[a]=np.full((*x.shape[:2],A_WIDTH+LANDMARKS),np.nan,np.float32)
        out[a][ix]=np.concatenate([a_feature(raw,kind).reshape(len(ix),n,A_WIDTH),np.zeros((len(ix),n,LANDMARKS),np.float32)],axis=-1)
    return out

def base_scenarios(noise,bank,part,va,f,seed):
    ma,mb,ap,raw,_=noise;z=np.zeros((*part.y[va].shape,LANDMARKS),np.float32)
    ans={"a_moderate":np.concatenate([ma,z],axis=-1)};bs={"b_moderate":mb}
    for rep in REPLICATES:
        a,b=noisy_shots(ap,raw,bank,seed,f,rep,part.y[va].shape)
        ans[f"a_moderate_shots8192_r{rep}"]=np.concatenate([a,z],axis=-1);bs[f"b_moderate_shots8192_r{rep}"]=b
    return ans,bs

def noise_bank(bank):
    return {**bank,"models":{"quantum":bank["models"][PRIMARY]}}

def model_grid(m,maps,base,heads):
    a,fam,_=MODELS[m]
    if fam is None:return base[a][None,...]
    return grid_predict(maps[m],base[a],heads[m])

def select_all(grid,part,fit,groups):
    selected={};ix=position(fit);gg=[pos(ix,g) for g in groups]
    for m,(_,fam,_) in MODELS.items():
        if fam is None:
            choice=0;trace=[];p=grid[m][0];ridge=None;alpha=0.
        else:
            choice,trace=select_grid(grid[m],part.y[fit],gg);p=grid[m][choice];ridge,alpha=GRID[choice]
        t,f2=threshold(part.y[fit],p)
        selected[m]=dict(choice=choice,ridge=ridge,alpha=alpha,inner_AP_grid=trace,inner_threshold=t,inner_F2=f2)
    return selected

def outer_predictions(base,noise_base,bnoise,maps,heads,selected,frac):
    out={}
    for m,(a,fam,_) in MODELS.items():
        p=base[a]
        if fam is None:out[m,"ideal"]=p
        else:
            head,alpha=selected_head(heads[m],selected[m]["choice"])
            out[m,"ideal"]=predict(maps[m],p,head,alpha)
        if frac!=100 or m not in NOISE:continue
        for prof in NOISE[m]:
            for suffix in ("",*(f"_shots8192_r{r}" for r in REPLICATES)):
                pp=noise_base["a_moderate"+suffix] if prof.startswith("a") else p
                if fam is None:out[m,prof+suffix]=pp
                else:
                    z=bnoise["b_moderate"+suffix] if prof in ("b_moderate","ab_moderate") else maps[m]
                    out[m,prof+suffix]=predict(z,pp,head,alpha)
    return out

def fit_outer(a,git,cfg,part,e,bus,folds,identity,anchors,inners,reporter):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase12_graph import fit as fit_graph
    f=a.fold;tr,va=folds[f];p={**anchors[f],"adaptive":True};x=part.X_angle;y=part.y
    def stage(s):
        if reporter:reporter.set_stage(s)
        else:print(s,flush=True)
    with staged_directory(a.output_dir) as out,threadpool_limits(limits=a.threads):
        write_json(out/"graph_config.json",p)
        for frac in FRACTIONS:
            dest=out/f"p{frac}";dest.mkdir();(dest/"checkpoints").mkdir()
            ft,inn,groups=split_groups(part,tr,inners[f],frac,f);index=position(ft)
            write_json(dest/"inner_folds.json",inner_evidence(part,inn))
            write_json(dest/"deep_folds.json",inner_evidence(part,[(g,np.setdiff1d(ft,g)) for g in groups]))
            feats=a_maps(part,ft,va);deep=np.full((2,3,len(ft),y.shape[1]),np.nan,np.float32)
            ib=np.full((2,len(ft),y.shape[1]),np.nan,np.float32)
            rows=[]
            def train(kind,a0,group,fit,assess,seed,sc=None,save=False):
                label=f"p{frac} {kind} {a0} g{group} s{seed}";stage(label)
                q,info,state=fit_graph(x,y,fit,assess,e,feats[a0],p,seed,a.threads,a.device,EPOCHS,sc,save=save,
                    epoch_callback=(lambda ep:reporter.update(1,f"{label} e{ep}/{EPOCHS}")) if reporter else None)
                rows.append(dict(kind=kind,base=a0,group=group,seed=seed,**{k:v for k,v in info.items() if k not in ("history","inference_seconds")},
                    history_json=json.dumps(info["history"]),inference_seconds_json=json.dumps(info["inference_seconds"])))
                if save:
                    state.update(fit_snapshot_ids=part.snapshot_id[fit].astype(str).tolist(),base=a0,fraction=frac,outer_fold=f)
                    torch.save(state,dest/"checkpoints"/f"{a0}_s{seed}.pt")
                return q
            for k,g in enumerate(groups):
                other=np.setdiff1d(ft,g)
                for ai,a0 in enumerate(BASES):
                    deep[ai,k,pos(index,other)]=train("deep",a0,k,g,other,42)["ideal"]
            for k,(it,iv) in enumerate(inn):
                for ai,a0 in enumerate(BASES):
                    ib[ai,pos(index,iv)]=train("inner",a0,k,it,iv,42)["ideal"]
            if not np.isfinite(ib).all():raise ValueError("Incomplete inner base")
            np.savez_compressed(dest/"base_crossfit.npz",deep=deep,inner=ib,snapshot_id=part.snapshot_id[ft].astype(str),labels=y[ft])
            grids={m:np.full((1 if fam is None else len(GRID),len(ft),y.shape[1]),np.nan,np.float32) for m,(_,fam,_) in MODELS.items()}
            banks=[];allheads=[]
            for k,(it,iv) in enumerate(inn):
                cross=crossfit_for_inner(deep,ft,groups,k,it)
                maps,bk,hh=prepare(part,it,iv,cross,map_seed(f,frac,k),MODELS,lambda s:stage(f"p{frac} i{k} {s}"))
                banks.append(bank_record(bk,part,bus,it,iv));allheads.append(hh)
                bp={a0:ib[ai,pos(index,iv)] for ai,a0 in enumerate(BASES)}
                for m in MODELS:grids[m][:,pos(index,iv)]=model_grid(m,maps,bp,hh)
            if any(not np.isfinite(v).all() for v in grids.values()):raise ValueError("Incomplete inner grid")
            selected=select_all(grids,part,ft,groups);write_json(dest/"selected.json",selected)
            np.savez_compressed(dest/"inner_grid.npz",**grids)
            cross={a0:ib[ai] for ai,a0 in enumerate(BASES)}
            maps,bk,hh=prepare(part,ft,va,cross,map_seed(f,frac,3),MODELS,lambda s:stage(f"p{frac} outer {s}"))
            banks.append(bank_record(bk,part,bus,ft,va));allheads.append(hh)
            write_json(dest/"banks.json",banks);write_json(dest/"heads.json",allheads)
            nb=noise_bank(bk);noise=None
            if frac==100:
                noise=noise_maps(part,va,nb,f,stage)
                np.savez_compressed(dest/"noise.npz",a_probabilities=noise[2],b_survival=noise[3]);write_json(dest/"noise.json",noise[4])
            outer={};base_store={}
            for seed in SEEDS:
                sc,bs=base_scenarios(noise,nb,part,va,f,seed) if noise else ({},{})
                bp={};nbase={}
                for a0 in BASES:
                    q=train("outer",a0,3,ft,va,seed,sc if a0=="q" else None,True);bp[a0]=q["ideal"]
                    if a0=="q":nbase={k:v for k,v in q.items() if k!="ideal"}
                    for k,v in q.items():base_store[f"{a0}_{seed}_{k}"]=v
                for (m,k),v in outer_predictions(bp,nbase,bs,maps,hh,selected,frac).items():outer[seed,m,k]=v
            frame=pd.DataFrame(rows);check_matched(frame,["kind","group","seed"]);frame.to_csv(dest/"base_fits.csv",index=False)
            np.savez_compressed(dest/"base_outer.npz",**base_store)
            rr=roster(frac);score=np.stack([outer[r["seed"],r["model"],r["id"]] for r in rr])
            np.savez_compressed(dest/"oof_scores.npz",scores=score,labels=y[va],snapshot_id=part.snapshot_id[va].astype(str),
                storm_id=part.storm_id[va].astype(str),bus_id=bus)
        if reporter and reporter.state.done!=EPOCHS_PER_FOLD:raise ValueError("Incomplete epoch progress")
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"outer_fold",fold=f,fits=FITS_PER_FOLD,epochs=EPOCHS_PER_FOLD))
    stage("done")

def assert_prob(v,shape):
    if v.shape!=shape or not np.isfinite(v).all() or (v<0).any() or (v>1).any():raise ValueError("Invalid score array")

def verify_fraction(dest,part,bus,tr,va,inner,p,f,frac,rebuild=True):
    ft,inn,groups=split_groups(part,tr,inner,frac,f);index=position(ft);y=part.y
    if read_json(dest/"inner_folds.json")!=inner_evidence(part,inn) or read_json(dest/"deep_folds.json")!=inner_evidence(part,[(g,np.setdiff1d(ft,g)) for g in groups]):raise ValueError("Crossfit membership changed")
    with np.load(dest/"base_crossfit.npz",allow_pickle=False) as z:
        if not np.array_equal(z["snapshot_id"],part.snapshot_id[ft].astype(str)) or not np.array_equal(z["labels"],y[ft]):raise ValueError("Crossfit alignment changed")
        deep=z["deep"];ib=z["inner"]
    if deep.shape!=(2,3,*y[ft].shape):raise ValueError("Deep shape")
    for k,g in enumerate(groups):
        if not np.isnan(deep[:,k,pos(index,g)]).all():raise ValueError("In-sample deep score")
        other=np.setdiff1d(ft,g);assert_prob(deep[:,k,pos(index,other)],(2,*y[other].shape))
    assert_prob(ib,(2,*y[ft].shape))
    frame=pd.read_csv(dest/"base_fits.csv",dtype={"initial_state_sha256":str})
    want={(kind,a0,k,42) for kind in ("deep","inner") for a0 in BASES for k in range(3)}|{("outer",a0,3,s) for a0 in BASES for s in SEEDS}
    if len(frame)!=len(want) or set(zip(frame.kind,frame.base,frame.group,frame.seed))!=want:raise ValueError("Base fit roster")
    check_matched(frame,["kind","group","seed"])
    if not all(len(json.loads(v))==EPOCHS and np.isfinite(json.loads(v)).all() for v in frame.history_json):raise ValueError("Epoch history")
    if {z.name for z in (dest/"checkpoints").glob("*.pt")}!={f"{a0}_s{s}.pt" for a0 in BASES for s in SEEDS}:raise ValueError("Checkpoint roster")
    banks=read_json(dest/"banks.json");heads=read_json(dest/"heads.json")
    if len(banks)!=4 or len(heads)!=4:raise ValueError("Four fit groups required")
    with np.load(dest/"inner_grid.npz",allow_pickle=False) as z:grids={m:z[m] for m in MODELS}
    for m,(_,fam,_) in MODELS.items():assert_prob(grids[m],(1 if fam is None else len(GRID),*y[ft].shape))
    selected=select_all(grids,part,ft,groups);compare_meta(selected,read_json(dest/"selected.json"))
    if rebuild:
        for k,(it,iv) in enumerate(inn):
            cross=crossfit_for_inner(deep,ft,groups,k,it)
            maps,bk,hh=prepare(part,it,iv,cross,map_seed(f,frac,k),MODELS)
            compare_meta(banks[k],bank_record(bk,part,bus,it,iv));compare_meta(heads[k],hh)
            bp={a0:ib[ai,pos(index,iv)] for ai,a0 in enumerate(BASES)}
            for m in MODELS:np.testing.assert_allclose(grids[m][:,pos(index,iv)],model_grid(m,maps,bp,hh),rtol=0,atol=2e-6)
        maps,bk,hh=prepare(part,ft,va,{a0:ib[i] for i,a0 in enumerate(BASES)},map_seed(f,frac,3),MODELS)
        compare_meta(banks[3],bank_record(bk,part,bus,ft,va));compare_meta(heads[3],hh)
    else:bk=banks[3]
    noise=None;note={}
    if frac==100:
        note=read_json(dest/"noise.json")
        with np.load(dest/"noise.npz",allow_pickle=False) as z:ap=z["a_probabilities"];raw=z["b_survival"]
        n=y[va].size
        assert_prob(ap,(n*4,16));assert_prob(raw,(n,LANDMARKS))
        if not np.allclose(ap.sum(1),1) or not note["parity"]["passed"] or note["a_circuits"]!=n*4 or note["b_pairs"]!=raw.size:raise ValueError("Noise evidence")
        if rebuild:
            noise=noise_maps(part,va,noise_bank(bk),f)
            np.testing.assert_allclose(ap,noise[2],atol=1e-10,rtol=1e-8);np.testing.assert_allclose(raw,noise[3],atol=1e-10,rtol=1e-8)
            compare_meta(note,noise[4])
    rr=roster(frac)
    with np.load(dest/"oof_scores.npz",allow_pickle=False) as z:
        for k,v in (("labels",y[va]),("snapshot_id",part.snapshot_id[va].astype(str)),("storm_id",part.storm_id[va].astype(str)),("bus_id",bus)):
            if not np.array_equal(z[k],v):raise ValueError("Outer score alignment")
        scores=z["scores"]
    assert_prob(scores,(len(rr),*y[va].shape))
    with np.load(dest/"base_outer.npz",allow_pickle=False) as z:base_store={k:z[k] for k in z.files}
    wanted={f"{a0}_{s}_ideal" for a0 in BASES for s in SEEDS}
    if frac==100:wanted|={f"q_{s}_{r['id']}" for s in SEEDS for r in rr if r["model"]=="q_a" and r["seed"]==s and r["id"]!="ideal"}
    if set(base_store)!=wanted:raise ValueError("Outer base prediction roster")
    if rebuild:
        replay={}
        for s in SEEDS:
            bp={a0:base_store[f"{a0}_{s}_ideal"] for a0 in BASES}
            nbase={k.split(f"q_{s}_",1)[1]:v for k,v in base_store.items() if k.startswith(f"q_{s}_") and not k.endswith("_ideal")}
            _,bs=base_scenarios(noise,noise_bank(bk),part,va,f,s) if noise else ({},{})
            for (m,k),v in outer_predictions(bp,nbase,bs,maps,hh,selected,frac).items():replay[s,m,k]=v
        np.testing.assert_allclose(scores,np.stack([replay[r["seed"],r["model"],r["id"]] for r in rr]),atol=2e-6,rtol=0)
    for v in base_store.values():assert_prob(v,y[va].shape)
    return scores,np.array([selected[r["model"]]["inner_threshold"] for r in rr]),frame,banks,heads,selected,note

def collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners,rebuild=True):
    scores={frac:np.full((len(roster(frac)),*part.y.shape),np.nan,np.float32) for frac in FRACTIONS}
    thresholds={frac:np.full((len(roster(frac)),4),np.nan) for frac in FRACTIONS};rt=[];choices=[];diags=[];notes=[];prov=[]
    with threadpool_limits(limits=a.threads):
        for f,(tr,va) in enumerate(folds):
            root=a.runs_root/f"fold{f}";m=check(root,identity,git,"outer_fold")
            if (m["fold"],m["fits"],m["epochs"])!=(f,FITS_PER_FOLD,EPOCHS_PER_FOLD) or read_json(root/"graph_config.json")!={**anchors[f],"adaptive":True}:raise ValueError("Fold configuration")
            prov.append(dict(fold=f,manifest_sha256=sha256_file(root/"run_manifest.json")))
            for frac in FRACTIONS:
                sc,th,frame,banks,heads,selected,note=verify_fraction(root/f"p{frac}",part,bus,tr,va,inners[f],anchors[f],f,frac,rebuild)
                scores[frac][:,va]=sc;thresholds[frac][:,f]=th
                rt.append(frame.assign(outer_fold=f,fraction=frac));notes.append(dict(outer_fold=f,fraction=frac,**note))
                for model,v in selected.items():
                    h=None if MODELS[model][1] is None else selected_head(heads[3][model],v["choice"])[0]
                    choices.append(dict(outer_fold=f,fraction=frac,model=model,choice=v["choice"],ridge=v["ridge"],alpha=v["alpha"],
                        threshold=v["inner_threshold"],inner_F2=v["inner_F2"],coef_norm=None if h is None else h["coef_norm"],
                        inner_AP_grid_json=json.dumps(v["inner_AP_grid"])))
                for k,bk in enumerate(banks):
                    for model,met in bk["models"].items():
                        diags.append(dict(outer_fold=f,fraction=frac,fit_group=k,model=model,family=met["family"],target=met["target"],
                            initial_alignment=met["trace"][0]["alignment"],**met["diagnostic"],seconds=met["seconds"],
                            fit_pairs=met["fit_pairs"],assessment_pairs=met["assessment_pairs"],alignment_pair_evaluations=met["alignment_pair_evaluations"]))
                print(f"Verified fold {f} fraction {frac}",flush=True)
    return scores,thresholds,pd.concat(rt,ignore_index=True),pd.DataFrame(choices),pd.DataFrame(diags),notes,prov

def compute(a,scores,part,fold,th):
    result={};done=0;total=sum(len(roster(i)) for i in FRACTIONS)+len(FRACTIONS)*(1+len(REQUIRED))*len(SEEDS)
    with threadpool_limits(limits=a.threads),LiveProgress({"statistics":total},"Phase 13 statistics",unit="score set",enabled=not a.no_progress) as live:
        for frac in FRACTIONS:
            data=tables(scores[frac],part,fold,th[frac],frac,on_progress=lambda d,t:live.refresh({"statistics":ProgressState(done+d,total,f"p{frac} bootstrap")}))
            for k,v in data.items():result.setdefault(k,[]).append(v.assign(fraction=frac))
            done+=len(roster(frac))
        cr=curve(scores,th,part,fold,on_progress=lambda d,t:live.refresh({"statistics":ProgressState(done+d,total,"learning curves")}))
    return {**{k:pd.concat(v,ignore_index=True) for k,v in result.items()},"learning_curve_paired":cr}

def summary_info(result,choice,cfg):
    return dict(complete=True,total_graph_fits=4*FITS_PER_FOLD,epochs=4*EPOCHS_PER_FOLD,
        oof_runs=sum(len(roster(i)) for i in FRACTIONS),outer_prediction_runs=4*sum(len(roster(i)) for i in FRACTIONS),
        **decision(result,choice,cfg))

def summarize(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners):
    s,t,rt,ch,di,notes,prov=collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
    result=compute(a,s,part,fold_id,t)
    with staged_directory(a.output_dir) as out:
        for frac in FRACTIONS:
            np.savez_compressed(out/f"oof_p{frac}.npz",scores=s[frac],thresholds=t[frac],labels=part.y,storm_id=part.storm_id.astype(str),
                snapshot_id=part.snapshot_id.astype(str),bus_id=bus,fold_id=fold_id)
        for k,v in {**result,"runtime":rt,"choices":ch,"kernel_diagnostics":di}.items():v.to_csv(out/f"{k}.csv",index=False)
        write_json(out/"noise.json",notes);write_json(out/"roster.json",{str(i):roster(i) for i in FRACTIONS})
        info=summary_info(result,ch,cfg);write_json(out/"summary.json",info)
        if clean_commit()!=git:raise ValueError("Source changed during summary")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"summary",fold_provenance=prov))
    print(json.dumps(info,indent=2))

def verify(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners):
    m=check(a.run,identity,git,"summary")
    s,t,rt,ch,di,notes,prov=collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners,rebuild=False)
    if m["fold_provenance"]!=prov or read_json(a.run/"noise.json")!=notes or read_json(a.run/"roster.json")!={str(i):roster(i) for i in FRACTIONS}:raise ValueError("Summary provenance")
    for frac in FRACTIONS:
        with np.load(a.run/f"oof_p{frac}.npz",allow_pickle=False) as z:
            for k,v in (("scores",s[frac]),("thresholds",t[frac]),("labels",part.y),("snapshot_id",part.snapshot_id.astype(str)),("storm_id",part.storm_id.astype(str)),("bus_id",bus),("fold_id",fold_id)):
                if not np.array_equal(z[k],v):raise ValueError("Summary score alignment")
    result=compute(a,s,part,fold_id,t)
    for k,v in {**result,"runtime":rt,"choices":ch,"kernel_diagnostics":di}.items():
        z=pd.read_csv(a.run/f"{k}.csv",float_precision="round_trip")
        pd.testing.assert_frame_equal(z,v,check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    if read_json(a.run/"summary.json")!=summary_info(result,ch,cfg):raise ValueError("Decision mismatch")
    print(json.dumps(dict(verified=True,summary_tables=len(result),independent_confirmation="blocked_new_storms_required"),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=["audit","fold","summarize","verify"]);p.add_argument("--dataset",type=Path,default=DATASET)
    for ph in ("phase10","phase11a","phase11b","phase11c","phase11d","phase12"):p.add_argument("--"+ph,type=Path,required=True)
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
                    ft,inn,groups=split_groups(part,tr,inners[f],frac,f)
                    sizes.append(dict(fold=f,fraction=frac,storms=len(set(part.storm_id[ft])),group_storms=[len(set(part.storm_id[g])) for g in groups]))
            print(json.dumps(dict(passed=True,graph_fits=4*FITS_PER_FOLD,epochs=4*EPOCHS_PER_FOLD,subsets=sizes),indent=2))
        elif a.stage=="fold":fit_outer(a,git,cfg,part,e,bus,folds,identity,anchors,inners,reporter)
        elif a.stage=="summarize":summarize(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
        else:verify(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
        return 0
    except Exception as exc:
        if reporter:reporter.set_stage("failed")
        print(f"Phase 13 failed: {type(exc).__name__}: {exc}",flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
