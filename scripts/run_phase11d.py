"""Gate 11D: fixed whole-history fidelity residual; original TRAIN storms only."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from scripts.run_phase11c import scope as scope11c,verify_fold as verify11c,check_matched,DATASET
from scripts.run_phase11b import inner_evidence
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,inventory,verify_inventory,versions
from src.phase2_data import sha256_file
from src.phase11_kernel import MODELS as PRIOR_MODELS
from src.phase11b_analysis import threshold
from src.phase8b_noise import profiles
from src.phase11d_kernel import (MODELS,SEEDS,SHOTS,REPLICATES,LANDMARKS,RIDGE,COUPLING,GAMMA,
    maps,parity,noisy_kernel,transform,shot)
from src.phase11d_analysis import (ANCHOR,EPOCHS,EPOCHS_PER_FOLD,FITS_PER_FOLD,
    BOOTSTRAP_DRAWS,BOOTSTRAP_SEED,roster,tables)
from src.progress import ProgressReporter,LiveProgress,ProgressState

ROOT=Path(__file__).resolve().parents[1];GATE=ROOT/"configs/approved_phase11d.json"
GRAPH_KEYS=("hidden","dropout","lr","weight_power")
N_MODELS=len(MODELS);N_FITS=N_MODELS*3

def scope(a):
    cfg=read_json(GATE)
    expected=dict(gate="11D",status="approved_development_only",outer_folds=4,inner_folds=3,threshold_seed=42,
        seeds=list(SEEDS),epochs=EPOCHS,models=list(MODELS),graph_anchor=ANCHOR,coupling=COUPLING,landmarks=LANDMARKS,
        ridge=RIDGE,rbf_gamma=GAMMA,noise_profile="moderate",shots=SHOTS,replicates=list(REPLICATES),
        bootstrap_draws=BOOTSTRAP_DRAWS,bootstrap_seed=BOOTSTRAP_SEED,primary_metric="equal_outer_fold_AP",
        circuit="four ordered RY-RZ-ZZ uploads; 4 qubits; RY full span; RZ pi*u/2",
        landmark_selection="maximin_fit_only_standardized_trajectory",threshold_policy="max_inner_OOF_F2")
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError("Unapproved Phase 11D protocol")
    c,part,e,bus,folds,fold_id,identity,derived,inners,_=scope11c(a)
    summary=a.phase11c/"summary-v1";prior=read_json(summary/"run_manifest.json")
    git={"commit":cfg["phase11c_commit"],"tracked_worktree_dirty":False}
    if (sha256_file(summary/"run_manifest.json")!=cfg["phase11c_manifest_sha256"] or prior["identity"]!=identity or
        prior["git"]!=git or prior["phase"]!="11C" or prior["stage"]!="summary" or not prior["complete"] or
        prior["heldout_model_predictions_generated"] or prior["original_validation_predictions_generated"] or
        prior["calibration_performed"] or cfg["dataset_id"]!=identity["dataset_id"]):
        raise ValueError("Accepted Phase 11C summary changed")
    verify_inventory(summary,"run_manifest.json",prior)
    s=read_json(summary/"summary.json")
    if not s["complete"] or s["total_fits"]!=192 or s["independent_test_authorized"]:raise ValueError("Incomplete prior ablation")
    for f,(tr,va) in enumerate(folds):
        p=a.phase11c/"runs-v1"/f"fold{f}";m=read_json(p/"run_manifest.json")
        verify_inventory(p,"run_manifest.json",m)
        if (m["phase"]!="11C" or m["stage"]!="outer_fold" or not m["complete"] or m["git"]!=git or
            m["identity"]!=identity or m["fold"]!=f or m["epochs"]!=1440 or
            m["heldout_model_predictions_generated"] or m["original_validation_predictions_generated"] or m["calibration_performed"] or
            prior["fold_provenance"][f]!={"fold":f,"manifest_sha256":sha256_file(p/"run_manifest.json")}):
            raise ValueError("Phase 11C worker provenance mismatch")
        verify11c(p,c,part,tr,va,inners[f],derived[f])
    anchors=[]
    for f in range(4):
        selected=read_json(a.phase11b/"runs-v1"/f"fold{f}"/"selected.json")[PRIOR_MODELS[0]]["config"]
        anchors.append({k:selected[k] for k in GRAPH_KEYS})
    return cfg,part,e,bus,folds,fold_id,{**identity,"gate11d_sha256":sha256_file(GATE),
        "phase11c_manifest_sha256":cfg["phase11c_manifest_sha256"]},anchors,inners

def manifest(out,identity,git,stage,**extra):
    return dict(phase="11D",stage=stage,complete=True,git=git,identity=identity,created_utc=datetime.now(timezone.utc).isoformat(),
        packages=versions(),cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),prediction_partitions=["training_nested_grouped_oof"],
        heldout_model_predictions_generated=False,original_validation_predictions_generated=False,calibration_performed=False,
        hyperparameter_search_performed=False,threshold_policy="inner_OOF_only",**extra,file_sha256=inventory(out,"run_manifest.json"))

def check(root,identity,git,stage):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="11D" or m["stage"]!=stage or m["identity"]!=identity or m["git"]!=git or not m["complete"] or
        m["heldout_model_predictions_generated"] or m["original_validation_predictions_generated"] or
        m["calibration_performed"] or m["hyperparameter_search_performed"]):raise ValueError("Phase 11D provenance mismatch")
    return m

def bank_evidence(meta,part,bus,tr,va):
    ids=np.asarray(meta["landmark_indices"],int)
    return {**meta,"fit_snapshot_ids":part.snapshot_id[tr].astype(str).tolist(),
        "assessment_snapshot_ids":part.snapshot_id[va].astype(str).tolist(),
        "landmark_snapshot_ids":part.snapshot_id[ids[:,0]].astype(str).tolist(),
        "landmark_bus_ids":bus[ids[:,1]].tolist()}

def fit_outer(a,git,cfg,part,e,bus,folds,fold_id,identity,anchors,inners,reporter):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase11d_graph import fit
    tr,va=folds[a.fold];inner=inners[a.fold];p=anchors[a.fold];x=part.X_angle;y=part.y
    oof={m:np.full(y.shape,np.nan,np.float32) for m in MODELS};inner_rows=[];final=[];selected={};pred={};banks=[]
    def stage(s):
        if reporter:reporter.set_stage(s)
        else:print(s,flush=True)
    def callback(label):
        return (lambda ep:reporter.update(1,f"{label} e{ep}/{EPOCHS}")) if reporter else None
    with staged_directory(a.output_dir) as out,threadpool_limits(limits=a.threads):
        (out/"checkpoints").mkdir()
        write_json(out/"inner_folds.json",inner_evidence(part,inner));write_json(out/"graph_config.json",p)
        for k,(it,iv) in enumerate(inner):
            stage(f"inner {k} fit-only landmarks")
            feats,meta=maps(x,it,iv,lambda m:stage(f"inner {k} map {m}"))
            banks.append(bank_evidence(meta,part,bus,it,iv))
            for m in MODELS:
                label=f"in{k} {m}";stage(label)
                q,info,_=fit(x,y,it,iv,e,feats[m],p,cfg["threshold_seed"],a.threads,a.device,EPOCHS,epoch_callback=callback(label))
                oof[m][iv]=q["ideal"]
                inner_rows.append(dict(model=m,inner_fold=k,seed=cfg["threshold_seed"],
                    AP=float(average_precision_score(y[iv].ravel(),q["ideal"].ravel())),fit_seconds=info["fit_seconds"],
                    parameter_count=info["parameter_count"],initial_state_sha256=info["initial_state_sha256"],history_json=json.dumps(info["history"])))
        for m in MODELS:
            if not np.isfinite(oof[m][tr]).all() or np.isfinite(oof[m][va]).any():raise ValueError("Bad inner OOF coverage")
            t,f=threshold(y[tr],oof[m][tr]);selected[m]=dict(config=p,inner_threshold=t,inner_F2=f)
        td=pd.DataFrame(inner_rows);check_matched(td,["inner_fold","seed"]);td.to_csv(out/"inner_fits.csv",index=False)
        write_json(out/"selected.json",selected)
        np.savez_compressed(out/"inner_scores.npz",scores=np.stack([oof[m][tr] for m in MODELS]),labels=y[tr],
                            snapshot_id=part.snapshot_id[tr].astype(str))
        # Thresholds are frozen. Outer assessment is not involved in bank fitting.
        stage("outer fit landmarks")
        feats,meta=maps(x,tr,va,lambda m:stage(f"outer map {m}"));banks.append(bank_evidence(meta,part,bus,tr,va))
        write_json(out/"banks.json",banks)
        l=np.asarray(meta["landmark_histories"]);white=np.asarray(meta["models"][MODELS[-1]]["whitening"])
        stage("trajectory circuit parity");probe=parity(x[tr].reshape(-1,4,4)[:4],l[:4])
        stage("moderate survival map");start=perf_counter()
        def noise_progress(d,t):
            eta=(perf_counter()-start)*(t-d)/d
            stage(f"noise rows {d}/{t}, ETA {eta:.0f}s")
        raw=noisy_kernel(x[va].reshape(-1,4,4),l,on_chunk=noise_progress)
        raw=raw.reshape(len(va),x.shape[1],LANDMARKS)
        moderate=transform(raw,white);noise=dict(parity=probe,seconds=perf_counter()-start,
            logical_pairs=int(raw.size),shots_per_replicate=int(raw.size*SHOTS),mean_survival=float(raw.mean()),
            ideal_gram_frozen=True,noise_model="directed_compute_uncompute_survival",
            channel_rates=list(profiles()["moderate"]),logical_single_qubit_gates_per_pair=64,
            logical_two_qubit_gates_per_pair=32)
        np.savez_compressed(out/"noise.npz",survival=raw);write_json(out/"noise.json",noise)
        for m in MODELS:
            for seed in SEEDS:
                scenarios={} if m!=MODELS[-1] else {"moderate":moderate,**{
                    f"moderate_shots8192_r{r}":transform(shot(raw,seed,a.fold,r),white) for r in REPLICATES}}
                label=f"{m} s{seed}";stage(label)
                q,info,art=fit(x,y,tr,va,e,feats[m],p,seed,a.threads,a.device,EPOCHS,scenarios,save=True,epoch_callback=callback(label))
                for k,v in q.items():pred[seed,m,k]=v
                art.update(model=m,outer_fold=a.fold,fit_snapshot_ids=part.snapshot_id[tr].astype(str).tolist(),
                           bank=banks[-1],inner_threshold=selected[m]["inner_threshold"],initial_state_sha256=info["initial_state_sha256"])
                torch.save(art,out/"checkpoints"/f"{m}_s{seed}.pt")
                final.append(dict(model=m,seed=seed,**{k:v for k,v in info.items() if k not in ("inference_seconds","history")},
                    inference_seconds_json=json.dumps(info["inference_seconds"]),history_json=json.dumps(info["history"])))
                print(f"outer {a.fold} {m} seed {seed} frozen refit complete",flush=True)
        stage("verify and save")
        fr=pd.DataFrame(final);check_matched(fr,["seed"]);fr.to_csv(out/"runtime.csv",index=False)
        rr=roster();scores=np.stack([pred[r["seed"],r["model"],r["id"]] for r in rr])
        np.savez_compressed(out/"oof_scores.npz",scores=scores,labels=y[va],storm_id=part.storm_id[va].astype(str),
                           snapshot_id=part.snapshot_id[va].astype(str),bus_id=bus)
        if len(inner_rows)!=N_FITS or len(final)!=N_FITS or (reporter and reporter.state.done!=EPOCHS_PER_FOLD):raise ValueError("Incomplete fits or epochs")
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"outer_fold",fold=a.fold,inner_fits=N_FITS,refits=N_FITS,
                       prediction_runs=len(rr),epochs=EPOCHS_PER_FOLD,model_fit_performed=True))
    stage("done");print(f"Phase 11D fold {a.fold}: all {FITS_PER_FOLD} fits complete",flush=True)

def verify_bank(saved,part,bus,tr,va):
    # Rebuild the fit-only landmark bank and transforms; never use labels.
    _,meta=maps(part.X_angle,tr,va)
    expected=bank_evidence(meta,part,bus,tr,va)
    for k in ("landmark_indices","fit_snapshot_ids","assessment_snapshot_ids","landmark_snapshot_ids","landmark_bus_ids"):
        if saved[k]!=expected[k]:raise ValueError("Landmark provenance mismatch")
    for k in ("landmark_histories","rbf_mean","rbf_scale"):
        np.testing.assert_allclose(saved[k],expected[k],rtol=1e-9,atol=1e-10)
    if set(saved["models"])!=set(MODELS):raise ValueError("Bank model roster mismatch")
    for m in MODELS:
        if set(saved["models"][m])!=set(expected["models"][m]):raise ValueError("Bank metadata mismatch")
        for k,v in expected["models"][m].items():
            if v is None:
                if saved["models"][m][k] is not None:raise ValueError("Unexpected plain whitening")
            else:np.testing.assert_allclose(saved["models"][m][k],v,rtol=1e-7,atol=1e-8)

def verify_fold(root,cfg,part,bus,tr,va,inner,p):
    if read_json(root/"graph_config.json")!=p or read_json(root/"inner_folds.json")!=inner_evidence(part,inner):raise ValueError("Fixed graph or inner split changed")
    banks=read_json(root/"banks.json")
    if len(banks)!=4:raise ValueError("Incomplete landmark provenance")
    for bank,(it,iv) in zip(banks,[*inner,(tr,va)]):verify_bank(bank,part,bus,it,iv)
    selected=read_json(root/"selected.json")
    if set(selected)!=set(MODELS):raise ValueError("Threshold roster mismatch")
    with np.load(root/"inner_scores.npz",allow_pickle=False) as z:
        if not np.array_equal(z["snapshot_id"],part.snapshot_id[tr].astype(str)) or not np.array_equal(z["labels"],part.y[tr]):raise ValueError("Inner alignment mismatch")
        scores=z["scores"]
    if scores.shape!=(N_MODELS,*part.y[tr].shape) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():raise ValueError("Invalid inner scores")
    td=pd.read_csv(root/"inner_fits.csv",dtype={"initial_state_sha256":str});r=pd.read_csv(root/"runtime.csv",dtype={"initial_state_sha256":str})
    if (len(td)!=N_FITS or set(zip(td.model,td.inner_fold))!={(m,i) for m in MODELS for i in range(3)} or set(td.seed)!={cfg["threshold_seed"]}
        or len(r)!=N_FITS or set(zip(r.model,r.seed))!={(m,s) for m in MODELS for s in SEEDS}
        or {v.name for v in (root/"checkpoints").glob("*.pt")}!={f"{m}_s{s}.pt" for m in MODELS for s in SEEDS}):
        raise ValueError("Incomplete fit roster")
    for frame in (td,r):
        if not all(len(json.loads(h))==EPOCHS and np.isfinite(json.loads(h)).all() for h in frame.history_json):raise ValueError("Fit history mismatch")
    check_matched(td,["inner_fold","seed"]);check_matched(r,["seed"])
    for _,row in r.iterrows():
        timings=json.loads(row.inference_seconds_json)
        wanted={c["id"] for c in roster() if c["model"]==row.model and c["seed"]==row.seed}
        if set(timings)!=wanted or not all(np.isfinite(v) and v>=0 for v in timings.values()):raise ValueError("Inference condition roster mismatch")
    index={k:i for i,k in enumerate(tr)}
    for i,m in enumerate(MODELS):
        t,f=threshold(part.y[tr],scores[i]);s=selected[m]
        if s["config"]!=p or abs(t-s["inner_threshold"])>1e-12 or abs(f-s["inner_F2"])>1e-12:raise ValueError("Frozen threshold mismatch")
        ap=[float(average_precision_score(part.y[v].ravel(),scores[i,[index[k] for k in v]].ravel())) for _,v in inner]
        np.testing.assert_allclose(ap,td[td.model==m].sort_values("inner_fold").AP,atol=1e-12,rtol=0)
    noise=read_json(root/"noise.json")
    with np.load(root/"noise.npz",allow_pickle=False) as z:
        raw=z["survival"]
        if (raw.shape!=(len(va),part.X_angle.shape[1],LANDMARKS) or not np.isfinite(raw).all() or (raw<0).any() or (raw>1).any()
            or raw.size!=noise["logical_pairs"] or raw.size*SHOTS!=noise["shots_per_replicate"] or not noise["parity"]["passed"]
            or not noise["ideal_gram_frozen"] or noise["channel_rates"]!=list(profiles()["moderate"])
            or noise["logical_single_qubit_gates_per_pair"]!=64 or noise["logical_two_qubit_gates_per_pair"]!=32
            or abs(raw.mean()-noise["mean_survival"])>1e-12):
            raise ValueError("Noise score provenance mismatch")
    return selected,td,r,noise

def compute_tables(a,scores,part,fold_id,thresholds):
    with LiveProgress({"bootstrap":len(roster())},"Phase 11D statistics",unit="score set",enabled=not a.no_progress) as live:
        with threadpool_limits(limits=a.threads):
            return tables(scores,part,fold_id,thresholds,on_progress=lambda d,t:live.refresh({"bootstrap":ProgressState(d,t,"paired bootstrap")}))

def collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners):
    rr=roster();scores=np.full((len(rr),*part.y.shape),np.nan,np.float32);thresholds=np.full((len(rr),4),np.nan)
    selected=[];td=[];runtime=[];noise=[];provenance=[]
    for f,(tr,va) in enumerate(folds):
        root=a.runs_root/f"fold{f}";m=check(root,identity,git,"outer_fold")
        if m["fold"]!=f or m["inner_fits"]!=N_FITS or m["refits"]!=N_FITS or m["prediction_runs"]!=len(rr) or m["epochs"]!=EPOCHS_PER_FOLD:raise ValueError("Incomplete outer fold")
        s,t,r,n=verify_fold(root,cfg,part,bus,tr,va,inners[f],anchors[f])
        selected.extend(dict(outer_fold=f,model=k,**v) for k,v in s.items())
        td.append(t.assign(outer_fold=f));runtime.append(r.assign(outer_fold=f));noise.append(dict(outer_fold=f,**n))
        provenance.append(dict(fold=f,manifest_sha256=sha256_file(root/"run_manifest.json")))
        with np.load(root/"oof_scores.npz",allow_pickle=False) as z:
            for k,v in (("labels",part.y[va]),("storm_id",part.storm_id[va].astype(str)),("snapshot_id",part.snapshot_id[va].astype(str)),("bus_id",bus)):
                if not np.array_equal(z[k],v):raise ValueError("Outer alignment mismatch")
            if z["scores"].shape!=(len(rr),*part.y[va].shape):raise ValueError("Outer score shape mismatch")
            scores[:,va]=z["scores"]
        for i,row in enumerate(rr):thresholds[i,f]=s[row["model"]]["inner_threshold"]
        print(f"Verified outer fold {f}: fit-only landmarks, matched fits and thresholds",flush=True)
    return scores,thresholds,selected,pd.concat(td,ignore_index=True),pd.concat(runtime,ignore_index=True),noise,provenance

def summarize(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners):
    scores,thresholds,selected,td,rt,noise,provenance=collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
    result=compute_tables(a,scores,part,fold_id,thresholds);rr=roster()
    with staged_directory(a.output_dir) as out:
        np.savez_compressed(out/"oof_scores.npz",scores=scores,thresholds=thresholds,labels=part.y,storm_id=part.storm_id.astype(str),
                           snapshot_id=part.snapshot_id.astype(str),bus_id=bus,fold_id=fold_id)
        for k,v in result.items():v.to_csv(out/f"{k}.csv",index=False)
        td.to_csv(out/"inner_fits.csv",index=False);rt.to_csv(out/"runtime.csv",index=False)
        write_json(out/"selected.json",selected);write_json(out/"noise.json",noise);write_json(out/"roster.json",rr)
        info=dict(complete=True,outer_folds=4,inner_folds=3,models=N_MODELS,threshold_fits=4*N_FITS,refits=4*N_FITS,
            total_fits=4*FITS_PER_FOLD,outer_prediction_runs=4*len(rr),oof_runs=len(rr),epochs=4*EPOCHS_PER_FOLD,
            bootstrap_draws=BOOTSTRAP_DRAWS,independent_test_authorized=False)
        write_json(out/"summary.json",info)
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"summary",model_fit_performed=False,fold_provenance=provenance))
    print(json.dumps(info,indent=2))

def verify(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners):
    m=check(a.run,identity,git,"summary")
    scores,thresholds,selected,td,rt,noise,provenance=collect(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
    if m["fold_provenance"]!=provenance or read_json(a.run/"roster.json")!=roster() or read_json(a.run/"selected.json")!=selected or read_json(a.run/"noise.json")!=noise:
        raise ValueError("Summary provenance mismatch")
    with np.load(a.run/"oof_scores.npz",allow_pickle=False) as z:
        for k,v in (("labels",part.y),("storm_id",part.storm_id.astype(str)),("snapshot_id",part.snapshot_id.astype(str)),
                    ("bus_id",bus),("fold_id",fold_id),("scores",scores),("thresholds",thresholds)):
            if not np.array_equal(z[k],v):raise ValueError("Summary alignment mismatch")
    result=compute_tables(a,scores,part,fold_id,thresholds)
    for k,v in {**result,"inner_fits":td,"runtime":rt}.items():
        pd.testing.assert_frame_equal(pd.read_csv(a.run/f"{k}.csv",float_precision="round_trip"),v,
                                      check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    print(json.dumps(dict(verified=True,summary_tables=len(result),independent_test_authorized=False),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["audit","fold","summarize","verify"])
    p.add_argument("--dataset",type=Path,default=DATASET)
    for phase in ("phase10","phase11a","phase11b","phase11c"):p.add_argument("--"+phase,type=Path,required=True)
    p.add_argument("--fold",type=int,choices=range(4));p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--threads",type=int,default=2);p.add_argument("--output-dir",type=Path);p.add_argument("--runs-root",type=Path);p.add_argument("--run",type=Path)
    p.add_argument("--progress-file",type=Path);p.add_argument("--no-progress",action="store_true")
    a=p.parse_args();reporter=None
    try:
        if a.threads<1:raise ValueError("Positive thread count required")
        if a.stage in ("fold","summarize") and (a.output_dir is None or a.output_dir.exists()):raise ValueError("Fresh output required")
        if a.stage=="fold" and a.fold is None:raise ValueError("Specify --fold")
        if a.stage in ("summarize","verify") and a.runs_root is None:raise ValueError("Specify --runs-root")
        if a.stage=="verify" and a.run is None:raise ValueError("Specify --run")
        if a.stage=="fold" and a.progress_file is not None:
            if a.progress_file.exists() or a.output_dir.resolve() in a.progress_file.resolve().parents:raise ValueError("Fresh progress file outside scientific output required")
            reporter=ProgressReporter(a.progress_file,EPOCHS_PER_FOLD,"audit")
        git=clean_commit()
        with threadpool_limits(limits=a.threads):cfg,part,e,bus,folds,fold_id,identity,anchors,inners=scope(a)
        if a.stage=="audit":
            tr=folds[0][0];x=part.X_angle[tr].reshape(-1,4,4)
            print(json.dumps(dict(passed=True,training_storms=len(set(part.storm_id)),anchors=anchors,parity=parity(x[:4],x[4:8]),
                        fits=4*FITS_PER_FOLD,epochs=4*EPOCHS_PER_FOLD),indent=2))
        elif a.stage=="fold":fit_outer(a,git,cfg,part,e,bus,folds,fold_id,identity,anchors,inners,reporter)
        elif a.stage=="summarize":summarize(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
        else:verify(a,git,cfg,part,bus,folds,fold_id,identity,anchors,inners)
        return 0
    except Exception as ex:
        if reporter:reporter.set_stage("failed")
        print(f"Phase 11D failed: {type(ex).__name__}: {ex}",flush=True);return 1
if __name__=="__main__":raise SystemExit(main())
