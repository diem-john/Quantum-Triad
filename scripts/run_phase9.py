"""Gate 9: frozen validation replay and calibration-only conformal parameter fitting."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.run_phase4_quantum import clean_commit,verify_inventory,read_json
from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase8b import ROOT,context as context8b,checked,check_ideal,manifest,DATASET
from src.classical_baselines import Partition,evaluate_scores
from src.phase2_data import sha256_file,FEATURE_NAMES
from src.phase4_features import rows_of
from src.phase5b_screen import classical_a,rbf_match,a_exact
from src.phase5c_features import A,SINE,RBF32
from src.phase5d_optimization import check_feature_meta
from src.phase8a_noise import probabilities,expectation,shot_expectation,profiles
from src.phase9_conformal import *

GATE=ROOT/"configs/approved_phase9.json"
ARCHIVE=ROOT/"docs/validation/phase8c/workstation-consolidation-v1"
PRIOR=ROOT/"configs/approved_phase8a.json"

def accepted(gate,full=None):
    a=checked(ARCHIVE/"archive_index.json",gate["phase8c_archive_index_sha256"])
    verify_inventory(ARCHIVE,"archive_index.json",a)
    p=ARCHIVE/"summary-v1";m=checked(p/"run_manifest.json",gate["phase8c_summary_manifest_sha256"])
    for f in p.iterdir():
        if f.name!="run_manifest.json" and sha256_file(f)!=m["file_sha256"][f.name]:
            raise ValueError("Archived Phase 8C evidence changed")
    if full is not None:
        mm=checked(full/"run_manifest.json",gate["phase8c_summary_manifest_sha256"]);verify_inventory(full,"run_manifest.json",mm)
    s=read_json(p/"summary.json");selection=checked(p/"selection.json",gate["phase8c_selection_sha256"])
    if (m["phase"]!="8C" or not m["complete"] or not m["raw_score_bootstrap_verified"]
        or m["prediction_partitions"]!=["validation"] or m["heldout_model_predictions_generated"]
        or m["model_fit_performed"] or m["threshold_selection_performed"] or m["calibration_performed"]
        or not s["complete"] or s["expected_noise_evaluations"]!=465 or s["macro_comparisons"]!=180
        or s["pooled_comparisons"]!=120 or s["bootstrap_draws"]!=2000 or s["selection"]!=selection
        or selection["retained_candidates"]!=list(MODELS) or set(selection["sources"])!=set(map(str,SEEDS))
        or selection["calibration_authorized"] or selection["heldout_authorized"]):
        raise ValueError("Phase 8C handoff incomplete")
    for seed in SEEDS:
        if set(selection["sources"][str(seed)])!=set(MODELS):raise ValueError("Frozen roster changed")
    return m,selection

def scope(dataset,phase8c=None):
    gate=read_json(GATE)
    if (gate["gate"]!="9" or gate["status"]!="approved" or gate["risk_threshold"]!=.43
        or gate["alpha"]!=ALPHA or gate["expected_score_runs"]!=48 or gate["expected_calibrators"]!=96):
        raise ValueError("Phase 9 approval missing or changed")
    m,selection=accepted(gate,phase8c)
    parts,edges,bus,identity,_,_,_=context8b(dataset)
    old={**identity,"gate8c_sha256":sha256_file(ROOT/"configs/approved_phase8c.json")}
    if m["identity"]!=old or gate["dataset_id"]!=old["dataset_id"]:raise ValueError("8C dataset lineage mismatch")
    # Earlier approved context checks full dataset integrity. Expose ONLY calibration
    # model inputs here, with original train/val used only for provenance/replay.
    approved=read_json(ROOT/"configs/approved_dataset.json")
    if sha256_file(dataset/"historical.npz")!=approved["historical_npz_sha256"]:raise ValueError("Historical tensor changed")
    with np.load(dataset/"historical.npz",allow_pickle=False) as z:
        mask=z["partition"]=="calibration"
        cal=Partition(*(z[k][mask] for k in ("X_raw","X_angle","y","storm_id","snapshot_id")))
        if not np.array_equal(z["edge_index"],edges) or not np.array_equal(z["bus_id"],bus) or list(z["feature_names"])!=list(FEATURE_NAMES):
            raise ValueError("Calibration graph or feature ordering mismatch")
    split=read_json(dataset/"partition_manifest.json")["historical_storms"]
    groups=sorted(set(map(str,cal.storm_id)))
    if (groups!=sorted(split["calibration"]) or any(set(groups)&set(split[k]) for k in ("train","validation","test"))
        or set(cal.snapshot_id)&(set(parts["train"].snapshot_id)|set(parts["validation"].snapshot_id))
        or len(groups)!=gate["calibration_storms"] or len(cal.y)!=gate["calibration_snapshots"]
        or cal.y.size!=gate["calibration_labels"] or int(cal.y.sum())!=gate["calibration_positive_labels"]
        or cal.X_angle.shape!=(83,33,4,4) or not np.isfinite(cal.X_angle).all()
        or not np.isin(cal.y,[0,1]).all() or len(set(cal.snapshot_id))!=len(cal.y)):
        raise ValueError("Calibration partition integrity or isolation failure")
    return parts,cal,edges,bus,{**old,"gate9_sha256":sha256_file(GATE)},gate,selection

def feature_map(angles,meta,seed,case,partition="calibration",joint=None):
    """Apply original feature transformation, never fit on calibration."""
    if partition not in ("validation_replay","calibration"):
        raise ValueError("Unauthorized Phase 9 feature scope")
    return _frozen_feature_map(angles,meta,seed,case,partition,joint)

def _frozen_feature_map(angles,meta,seed,case,partition,joint=None):
    """Internal transform; callers must enforce their approved partition scope."""
    base=meta["model"]
    if partition not in ("validation_replay",*DOMAINS) or (base!="qstgnn_angle_a" and case!=CASES[0]):
        raise ValueError("Unauthorized feature scope")
    if meta["mask"]!=[1,1,1,1] or meta["seed"]!=seed:raise ValueError("Unsupported frozen representation")
    x=np.asarray(angles).copy();r=rows_of(x)
    if base=="stgnn_angle":out=x
    elif base=="stgnn_angle_sine":
        z=classical_a(r,SINE,seed).reshape(x.shape);out=np.concatenate([x,z],axis=-1)
    elif base=="stgnn_rbf32":
        from sklearn.preprocessing import StandardScaler
        sc=StandardScaler()
        sc.mean_=np.asarray(meta["rbf_mean"],float);sc.scale_=np.asarray(meta["rbf_scale"],float);sc.n_features_in_=4
        l=np.asarray(meta["landmarks"],dtype=x.dtype)
        if l.shape!=(32,4) or sc.mean_.shape!=(4,) or sc.scale_.shape!=(4,) or not np.isfinite(l).all() or not np.isfinite(sc.mean_).all() or not np.isfinite(sc.scale_).all() or (sc.scale_<=0).any():
            raise ValueError("Frozen RBF metadata invalid")
        out=rbf_match(r,l,sc,RBF32["gamma"]).reshape(*x.shape[:-1],32)
    elif base=="qstgnn_angle_a":
        if partition=="validation_replay":
            if case!=CASES[0]:raise ValueError("Replay is ideal only")
            z=a_exact(r,A,seed)
        elif partition in DOMAINS:
            if joint is None:
                unique,inv=np.unique(r,axis=0,return_inverse=True);inv=inv.reshape(-1)
                joint=probabilities(unique,seed,profiles()[case["profile"]])[inv]
            z=expectation(joint) if not case["shots"] else shot_expectation(joint,shot_seed(seed,partition),case["profile"],case["shots"],case["replicate"])
        else:raise ValueError("Unauthorized model input partition")
        out=np.concatenate([x,z.reshape(x.shape)],axis=-1)
    else:raise ValueError("Unknown frozen feature transform")
    if not np.isfinite(out).all():raise ValueError("Nonfinite frozen features")
    return np.ascontiguousarray(out,dtype=np.float32)

def frozen_graph(root,result,record,device):
    import torch
    from src.stgnn import SpatiotemporalGNN
    name=result["model"];p=root/"models"/name/"model.pt"
    if sha256_file(p)!=record["checkpoint_sha256"] or result["validation_selected"]["threshold"]!=record["threshold"]:
        raise ValueError("Original checkpoint/threshold binding mismatch")
    art=torch.load(p,map_location="cpu",weights_only=True);w=result["input_channels"]
    if (art["seed"]!=result["seed"] or art["phase5d_case"]!=result["case"] or art["feature_transform"]!=result["feature_transform"]
        or art["representation"]!=name or art["architecture"]["in_channels"]!=w
        or art["best_epoch"]!=result["graph_runtime"]["best_epoch"]):
        raise ValueError("Frozen graph metadata mismatch")
    model=SpatiotemporalGNN(**art["architecture"]).to(device)
    model.load_state_dict(art["state_dict"],strict=True);model.eval()
    mean=art["scaler_mean"].numpy();scale=art["scaler_scale"].numpy()
    if mean.shape!=(w,) or scale.shape!=(w,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("Invalid frozen graph scaler")
    if sum(p.numel() for p in model.parameters())!=result["graph_runtime"]["parameter_count"]:raise ValueError("Parameter count mismatch")
    return model,mean,scale,result["case"]["params"]["batch_size"]

def predict(frozen,features,edges,device):
    """No labels are supplied to the graph model."""
    import torch
    model,mean,scale,batch=frozen;x=features.copy().reshape(-1,len(mean));x-=mean;x/=scale
    x=torch.from_numpy(np.ascontiguousarray(x.reshape(features.shape).transpose(0,1,3,2),dtype=np.float32))
    with torch.no_grad():
        p=torch.cat([model(x[i:i+batch].to(device),edges).detach().cpu() for i in range(0,len(x),batch)]).numpy()
    if p.shape!=features.shape[:2] or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError("Frozen score contract")
    return p

def score_roster(selection):
    return [dict(model=n,seed=s,**c,checkpoint_sha256=selection["sources"][str(s)][n]["checkpoint_sha256"],
        original_threshold=selection["sources"][str(s)][n]["threshold"],
        shot_sampling_seed=shot_seed(s,"calibration") if c["shots"] else None)
        for s in SEEDS for n in MODELS for c in cases_for(n)]

def score_all(parts,cal,edges,bus,selection,root,device,threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase3_graph import _seed
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
    device=torch.device("cuda:0" if device=="cuda" else "cpu")
    edge=torch.tensor(edges,dtype=torch.long,device=device)
    prior=read_json(PRIOR);records=[];replay=[];times=[]
    tr,va=parts["train"],parts["validation"]
    with threadpool_limits(limits=threads):
        all_frozen={}
        # Complete every replay before accessing calibration features for model inference.
        for seed in SEEDS:
            _seed(seed,threads);p=root/"runs"/f"s{seed}"
            m=checked(p/"run_manifest.json",prior["phase5d_run_manifest_sha256"][str(seed)]);verify_inventory(p,"run_manifest.json",m)
            results={v["model"]:v for v in m["results"]}
            if not m["complete"] or m["heldout_model_predictions_generated"] or set(results)!=set(MODELS):raise ValueError("Original 5D run roster mismatch")
            vacache={};metacache={}
            for name in MODELS:
                res=results[name];record=selection["sources"][str(seed)][name];meta=res["feature_transform"];base=meta["model"]
                check_feature_meta(meta,base,tr,va,res["case"]["mask"],seed)
                frozen=frozen_graph(p,res,record,device)
                if base in metacache and meta!=metacache[base]:raise ValueError("Shared transform changed across variants")
                metacache[base]=meta
                if base not in vacache:vacache[base]=feature_map(va.X_angle,meta,seed,CASES[0],"validation_replay")
                pred=predict(frozen,vacache[base],edge,device)
                replay.append(dict(model=name,seed=seed,**check_ideal(p,res,pred,va,bus)))
                all_frozen[seed,name]=(frozen,meta)
            print(f"Original validation replay verified: seed {seed}",flush=True)
        for seed in SEEDS:
            _seed(seed,threads)
            r=rows_of(cal.X_angle);unique,inv=np.unique(r,axis=0,return_inverse=True);inv=inv.reshape(-1)
            joint={prof:probabilities(unique,seed,profiles()[prof])[inv] for prof in ("ideal","moderate")}
            calcache={}
            for name in MODELS:
                frozen,meta=all_frozen[seed,name];base=meta["model"]
                for c in cases_for(name):
                    t=perf_counter();key=(base,c["id"])
                    if key not in calcache:
                        calcache[key]=feature_map(cal.X_angle,meta,seed,c,joint=joint[c["profile"]] if name in QUANTUM else None)
                    score=predict(frozen,calcache[key],edge,device);records.append(score)
                    times.append(dict(model=name,seed=seed,case=c["id"],elapsed_seconds=perf_counter()-t))
                print(f"Calibration-only scores: seed {seed} {name}",flush=True)
    return np.asarray(records),replay,pd.DataFrame(times)

def analyze(scores,cal,roster):
    if scores.shape!=(len(roster),*cal.y.shape) or len(roster)!=48:raise ValueError("Incomplete calibration scores")
    fits=[];diagnostic=[];storm=[];base=[]
    for p,key in zip(scores,roster):
        k={k:key[k] for k in ("model","seed","id","profile","shots","replicate")}
        base.append({**k,**evaluate_scores(cal.y,p,key["original_threshold"],"probability")})
        for method in METHODS:
            fitted=calibrate(p,cal.y,cal.storm_id,method)
            fits.append({**key,**fitted})
            diagnostic.append({**k,**fitted,"diagnostic":"calibration_in_sample",**diagnostics(p,cal.y,cal.storm_id,fitted["q_hat"])})
            loo,rows=leave_one_storm_out(p,cal.y,cal.storm_id,method)
            diagnostic.append({**k,"method":method,"alpha":ALPHA,"diagnostic":"leave_one_calibration_storm_out",**loo})
            storm.extend({**k,**row} for row in rows)
    return fits,pd.DataFrame(diagnostic),pd.DataFrame(storm),pd.DataFrame(base)

def save(args,git,cal,bus,identity,gate,selection,scores,replay,times):
    roster=score_roster(selection);fits,diag,storm,base=analyze(scores,cal,roster)
    with staged_directory(args.output_dir) as out:
        np.savez_compressed(out/"calibration_scores.npz",scores=scores,labels=cal.y,
            snapshot_id=cal.snapshot_id.astype(str),storm_id=cal.storm_id.astype(str),bus_id=bus)
        write_json(out/"score_roster.json",roster);write_json(out/"calibrators.json",fits)
        write_json(out/"validation_replay.json",replay)
        for name,frame in (("calibration_diagnostics",diag),("leave_one_storm_out",storm),("calibration_point_metrics",base),("runtime",times)):
            frame.to_csv(out/f"{name}.csv",index=False)
        s=dict(complete=True,dataset_id=gate["dataset_id"],calibration_storms=14,calibration_labels=2739,score_runs=len(roster),
            calibrators=len(fits),diagnostic_rows=len(diag),leave_one_storm_out_rows=len(storm),validation_replays=len(replay),
            target_coverage=.9,heldout_model_predictions_generated=False,test_authorized=False,
            diagnostic_scope="calibration only; no independent coverage estimate")
        write_json(out/"summary.json",s)
        m=manifest(out,"calibration_freeze",identity,git,complete=True,calibration_performed=True,prediction_partitions=["validation_replay","calibration"],
            test_authorized=False,phase8c_manifest_sha256=gate["phase8c_summary_manifest_sha256"]);m["phase"]="9"
        if clean_commit()!=git:raise ValueError("Source changed during calibration")
        write_json(out/"run_manifest.json",m)
    print(json.dumps(s,indent=2))

def verify_run(root,cal,bus,identity,selection):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="9" or m["identity"]!=identity or not m["complete"] or m["model_fit_performed"] or m["threshold_selection_performed"]
        or m["heldout_model_predictions_generated"] or not m["calibration_performed"] or m["test_authorized"]
        or m["prediction_partitions"]!=["validation_replay","calibration"]):
        raise ValueError("Calibration manifest scope mismatch")
    roster=score_roster(selection)
    if read_json(root/"score_roster.json")!=roster:raise ValueError("Calibration roster changed")
    with np.load(root/"calibration_scores.npz",allow_pickle=False) as z:
        for key,x in (("labels",cal.y),("snapshot_id",cal.snapshot_id.astype(str)),("storm_id",cal.storm_id.astype(str)),("bus_id",bus)):
            if not np.array_equal(z[key],x):raise ValueError("Calibration alignment mismatch")
        scores=z["scores"]
    fits,diag,storm,base=analyze(scores,cal,roster)
    if fits!=read_json(root/"calibrators.json"):raise ValueError("Frozen conformal parameters differ")
    for filename,actual in (("calibration_diagnostics",diag),("leave_one_storm_out",storm),("calibration_point_metrics",base)):
        pd.testing.assert_frame_equal(pd.read_csv(root/f"{filename}.csv",float_precision="round_trip"),actual,check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    replay=read_json(root/"validation_replay.json")
    if len(replay)!=24 or {(p["model"],p["seed"]) for p in replay}!={(n,s) for n in MODELS for s in SEEDS}:
        raise ValueError("Frozen replay roster mismatch")
    if any(not 0<=p["score_max_abs_error"]<=1e-5 or not 0<=p["ap_max_abs_error"]<=1e-4
        or set(p["boundary_disagreements"])!={"default","validation_selected"}
        or any(not 0<=v<=2 for v in p["boundary_disagreements"].values()) for p in replay):
        raise ValueError("Frozen replay numerical parity mismatch")
    spec=read_json(root/"summary.json")
    if (not spec["complete"] or spec["dataset_id"]!=identity["dataset_id"] or spec["score_runs"]!=len(roster)
        or spec["calibrators"]!=len(fits) or spec["diagnostic_rows"]!=len(diag) or spec["leave_one_storm_out_rows"]!=len(storm)
        or spec["validation_replays"]!=len(replay) or spec["heldout_model_predictions_generated"] or spec["test_authorized"]):
        raise ValueError("Calibration summary mismatch")
    print(json.dumps(dict(verified=True,score_runs=len(roster),calibrators=len(fits),calibration_storms=len(set(cal.storm_id)),
        heldout_model_predictions_generated=False),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audit","calibrate","verify"))
    p.add_argument("--dataset",type=Path,default=DATASET);p.add_argument("--phase8c",type=Path)
    p.add_argument("--phase5d",type=Path,default=Path("artifacts/phase5d"))
    p.add_argument("--output-dir",type=Path);p.add_argument("--run",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda");p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    try:
        if a.threads<1:raise ValueError("Positive thread count required")
        git=clean_commit()
        if a.stage=="calibrate" and (a.output_dir is None or a.output_dir.exists() or a.phase8c is None):
            raise ValueError("Fresh output directory and original Phase 8C summary required")
        if a.stage=="verify" and a.run is None:raise ValueError("Specify --run")
        parts,cal,edges,bus,identity,gate,selection=scope(a.dataset,a.phase8c)
        if a.stage=="audit":
            print(json.dumps(dict(passed=True,storms=len(set(cal.storm_id)),snapshots=len(cal.y),labels=cal.y.size,
                calibration_roster=len(score_roster(selection)),positive_labels=int(cal.y.sum()),heldout_model_predictions_generated=False),indent=2))
        elif a.stage=="verify":verify_run(a.run,cal,bus,identity,selection)
        else:
            scores,replay,times=score_all(parts,cal,edges,bus,selection,a.phase5d,a.device,a.threads)
            save(a,git,cal,bus,identity,gate,selection,scores,replay,times)
        return 0
    except Exception as exc:
        print(f"Phase 9 failed: {type(exc).__name__}: {exc}");return 1
if __name__=="__main__":raise SystemExit(main())
