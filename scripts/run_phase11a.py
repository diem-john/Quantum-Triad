"""Gate 11A: train-only direct quantum fidelity graph attention benchmark."""
from __future__ import annotations
import argparse,json,os
from datetime import datetime,timezone
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts.prepare_phase2 import verify,staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,inventory,verify_inventory,versions
from src.phase2_data import sha256_file,FEATURE_NAMES
from src.classical_baselines import Partition
from src.phase5_diagnostics import group_folds
from src.phase5d_optimization import fold_evidence
from src.phase11_kernel import *
from src.phase11_analysis import roster,analysis,validate_scores

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase11a.json"
DATASET=Path("artifacts/phase2/candidate-v3")

def scope(dataset,phase10):
    gate=read_json(GATE)
    if (gate["gate"]!="11A" or gate["status"]!="approved_development_only" or gate["risk_threshold"]!=.43
        or gate["seeds"]!=list(SEEDS) or gate["models"]!=list(MODELS) or gate["folds"]!=4
        or gate["fold_seed"]!=42 or gate["threshold"]!=.5 or gate["kernel_strength"]!=STRENGTH
        or gate["kernel_log_floor"]!=FLOOR or gate["kernel_gamma"]!=GAMMA
        or gate["kernel_span"]!=B["span"] or gate["kernel_coupling"]!=B["coupling"]
        or gate["shots"]!=SHOTS or gate["shot_replicates"]!=list(REPLICATES)
        or gate["moderate_rates"]!=list(profiles()["moderate"])
        or gate["bootstrap_draws"]!=BOOTSTRAP_DRAWS or gate["bootstrap_seed"]!=BOOTSTRAP_SEED
        or gate["graph"]!={"conv_out":16,"gat_heads":2,"lstm_hidden":32,"dropout":.2,
                        "batch_size":32,"learning_rate":.001,"weight_decay":.0001,"epochs":30}):
        raise ValueError("Unapproved Phase 11A protocol")
    p=phase10/"run_manifest.json";prior=read_json(p)
    if (sha256_file(p)!=gate["phase10_manifest_sha256"] or prior["git"]["commit"]!=gate["parent_commit"]
        or prior["identity"]["dataset_id"]!=gate["dataset_id"] or prior["phase"]!="10"
        or not prior["complete"] or not prior["heldout_model_predictions_generated"]
        or prior["model_fit_performed"] or prior["calibration_performed"] or prior["threshold_selection_performed"]):
        raise ValueError("Phase 10 evidence changed")
    # Hash check only for prior results; no Phase 10 scores enter any model.
    verify_inventory(phase10,"run_manifest.json",prior)
    approved=read_json(ROOT/"configs/approved_dataset.json");meta=verify(dataset)
    if (meta["dataset_id"]!=gate["dataset_id"] or approved["dataset_id"]!=gate["dataset_id"]
        or meta["risk_threshold"]!=gate["risk_threshold"] or not meta["candidate_checks_passed"]
        or sha256_file(dataset/"historical.npz")!=approved["historical_npz_sha256"]
        or sha256_file(dataset/"partition_manifest.json")!=approved["partition_manifest_sha256"]):
        raise ValueError("Approved dataset mismatch")
    # Dataset integrity verification reads all files; model workflow exposes TRAIN only.
    with np.load(dataset/"historical.npz",allow_pickle=False) as z:
        mask=z["partition"]=="train"
        part=Partition(*(z[k][mask] for k in ("X_raw","X_angle","y","storm_id","snapshot_id")))
        bus=z["bus_id"];edges=canonical_edges(z["edge_index"],len(bus))
        if list(z["feature_names"])!=list(FEATURE_NAMES):raise ValueError("Feature names changed")
    split=read_json(dataset/"partition_manifest.json")["historical_storms"]
    if (set(part.storm_id)!=set(split["train"]) or any(set(part.storm_id)&set(split[k]) for k in ("validation","calibration","test"))
        or (len(set(part.storm_id)),len(part.y),part.y.size,int(part.y.sum()))
          !=(gate["training_storms"],gate["training_snapshots"],gate["training_labels"],gate["training_positive_labels"])
        or part.X_angle.shape!=(665,33,4,4) or len(set(part.snapshot_id))!=665 or edges.shape!=(2,97)):
        raise ValueError("Original training geometry or split mismatch")
    folds=group_folds(part,gate)
    # Keep the original 5B/5D grouped training folds exactly.
    evidence=read_json(ROOT/"docs/validation/phase5b/workstation-screen-parity-v1/screen-v1/fold_landmark_evidence.json")
    for i,(_,b) in enumerate(folds):
        es=[r for r in evidence if r["fold"]==i]
        if not es or any(r["overlap"] or r["assessment_storm_ids"]!=sorted(set(map(str,part.storm_id[b]))) for r in es):
            raise ValueError("Original training fold definition changed")
    fold_id=np.empty(len(part.y),np.int64)
    for i,(_,b) in enumerate(folds):fold_id[b]=i
    identity={"dataset_id":meta["dataset_id"],"gate11a_sha256":sha256_file(GATE),
              "phase10_manifest_sha256":gate["phase10_manifest_sha256"],
              "dataset_approval_sha256":sha256_file(ROOT/"configs/approved_dataset.json")}
    return gate,part,edges,bus,folds,fold_id,identity

def manifest(out,stage,identity,git,**extra):
    return dict(phase="11A",stage=stage,identity=identity,git=git,complete=True,
        created_utc=datetime.now(timezone.utc).isoformat(),packages=versions(),cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        prediction_partitions=["training_grouped_oof"] if stage!="cache" else [],
        heldout_model_predictions_generated=False,original_validation_predictions_generated=False,
        calibration_performed=False,threshold_selection_performed=False,
        **extra,file_sha256=inventory(out,"run_manifest.json"))

def check(root,stage,identity,git):
    m=read_json(root/"run_manifest.json");verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="11A" or m["stage"]!=stage or m["identity"]!=identity or m["git"]!=git or not m["complete"]
        or m["heldout_model_predictions_generated"] or m["original_validation_predictions_generated"]
        or m["calibration_performed"] or m["threshold_selection_performed"]):
        raise ValueError("Invalid Phase 11A artifact lineage")
    return m

def cache(a,git,gate,part,edges,bus,folds,fold_id,identity):
    x=part.X_angle;arr={};timings={};scalers={}
    with threadpool_limits(limits=a.threads):
        parity=parity_probe(x,edges)
        for name,fun in (("quantum",ideal_edges),("separable",separable_edges),("moderate",noisy_edges)):
            t=perf_counter();arr[name]=fun(x,edges);timings[name]=perf_counter()-t
            print(f"{name}: {arr[name].shape}, {timings[name]:.3f}s",flush=True)
        for i,(tr,_) in enumerate(folds):
            t=perf_counter();arr[f"rbf_{i}"],scalers[str(i)]=fold_rbf(x,edges,tr)
            timings[f"rbf_{i}"]=perf_counter()-t
    nlinks=int((edges[0]!=edges[1]).sum());stats=[]
    for name,p in arr.items():
        q=p[...,edges[0]!=edges[1]]
        stats.append(dict(map=name,mean=float(q.mean()),std=float(q.std()),min=float(q.min()),max=float(q.max()),
                          p01=float(np.quantile(q,.01)),p99=float(np.quantile(q,.99))))
    with staged_directory(a.output_dir) as out:
        np.savez_compressed(out/"kernel_edges.npz",**arr,edges=edges,bus_id=bus,fold_id=fold_id,
            snapshot_id=part.snapshot_id.astype(str))
        write_json(out/"folds.json",fold_evidence(part,folds));write_json(out/"rbf_scalers.json",scalers)
        write_json(out/"parity.json",parity);write_json(out/"kernel_runtime.json",timings)
        pd.DataFrame(stats).to_csv(out/"kernel_statistics.csv",index=False)
        write_json(out/"resources.json",dict(nonself_directed_edges=nlinks,self_loops=len(bus),
            occurrences=int(len(x)*x.shape[2]*nlinks),logical_shots_8192_per_replicate=int(len(x)*x.shape[2]*nlinks*SHOTS),
            former_landmark_pairs_per_input=32,note="Directed physical edge/time pairs; self-loop priors fixed to 1; logical shot budget, not QPU wall time"))
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,"cache",identity,git,model_fit_performed=False))
    print(json.dumps({"passed":True,"parity":parity,"timings":timings},indent=2))

def load_cache(root,git,part,edges,bus,folds,fold_id,identity,threads):
    check(root,"cache",identity,git)
    ev=read_json(root/"folds.json")
    if ev!=fold_evidence(part,folds):raise ValueError("Fold evidence changed")
    with np.load(root/"kernel_edges.npz",allow_pickle=False) as z:
        for k,v in (("edges",edges),("bus_id",bus),("fold_id",fold_id),("snapshot_id",part.snapshot_id.astype(str))):
            if not np.array_equal(z[k],v):raise ValueError("Cache alignment mismatch")
        arr={k:z[k] for k in ("quantum","separable","moderate",*(f"rbf_{i}" for i in range(4)))}
    for p in arr.values():
        if p.shape!=(len(part.y),part.X_angle.shape[2],edges.shape[1]) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.all(p[...,edges[0]==edges[1]]==1):
            raise ValueError("Bad cache probability")
    with threadpool_limits(limits=threads):
        for name,fun in (("quantum",ideal_edges),("separable",separable_edges)):
            np.testing.assert_allclose(arr[name],fun(part.X_angle,edges),atol=1e-6,rtol=0)
        ids=np.array([0,len(part.y)//2,len(part.y)-1])
        np.testing.assert_allclose(arr["moderate"][ids],noisy_edges(part.X_angle[ids],edges),atol=1e-6,rtol=0)
        scale=read_json(root/"rbf_scalers.json")
        for i,(tr,_) in enumerate(folds):
            expect,meta=fold_rbf(part.X_angle,edges,tr)
            np.testing.assert_allclose(arr[f"rbf_{i}"],expect,atol=1e-6,rtol=0)
            if meta!=scale[str(i)]:raise ValueError("Fit-fold RBF metadata changed")
    if not read_json(root/"parity.json")["passed"]:raise ValueError("Kernel parity incomplete")
    return arr

def train(a,git,gate,part,edges,bus,folds,fold_id,identity):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    from src.phase11_graph import fit_fold
    import torch
    arr=load_cache(a.cache,git,part,edges,bus,folds,fold_id,identity,a.threads)
    arrays={c["model"]+"|"+c["id"]:np.full(part.y.shape,np.nan,np.float32) for c in CONDITIONS}
    noise={"moderate":arr["moderate"],**{f"moderate_shots8192_r{r}":shot_edges(arr["moderate"],edges,a.seed,r) for r in REPLICATES}}
    times=[];history=[]
    with staged_directory(a.output_dir) as out,threadpool_limits(limits=a.threads):
        (out/"checkpoints").mkdir()
        for i,(tr,va) in enumerate(folds):
            for model,k in zip(MODELS,(np.ones_like(arr["quantum"]),arr[f"rbf_{i}"],arr["separable"],arr["quantum"])):
                scenarios=noise if model==MODELS[-1] else {}
                predictions,inf,h,art,info=fit_fold(part.X_angle,part.y,tr,va,edges,k,scenarios,gate["graph"],a.seed,a.threads,a.device)
                for name,p in predictions.items():arrays[model+"|"+name][va]=p
                art.update(model=model,fold=i,fit_snapshot_ids=list(map(str,part.snapshot_id[tr])))
                torch.save(art,out/"checkpoints"/f"fold{i}_{model}.pt")
                times.append(dict(seed=a.seed,fold=i,model=model,**info,**{f"infer_{k}_seconds":v for k,v in inf.items()}))
                history.extend(dict(seed=a.seed,fold=i,model=model,**r) for r in h)
                print(f"seed {a.seed}, fold {i}, {model}: completed fixed epochs",flush=True)
        scores=np.stack([arrays[c["model"]+"|"+c["id"]] for c in CONDITIONS])
        if not np.isfinite(scores).all():raise ValueError("Incomplete OOF scoring")
        np.savez_compressed(out/"oof_scores.npz",scores=scores,labels=part.y,storm_id=part.storm_id.astype(str),
             snapshot_id=part.snapshot_id.astype(str),bus_id=bus,fold_id=fold_id)
        write_json(out/"roster.json",[{**c,"seed":a.seed} for c in CONDITIONS])
        pd.DataFrame(times).to_csv(out/"runtime.csv",index=False);pd.DataFrame(history).to_csv(out/"training_history.csv",index=False)
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,"seed_oof",identity,git,seed=a.seed,model_fit_performed=True,
            fold_fits=16,fold_prediction_runs=32,cache_manifest_sha256=sha256_file(a.cache/"run_manifest.json")))

def aligned(root,part,bus,fold_id,num):
    with np.load(root/"oof_scores.npz",allow_pickle=False) as z:
        for k,v in (("labels",part.y),("storm_id",part.storm_id.astype(str)),("snapshot_id",part.snapshot_id.astype(str)),
                    ("bus_id",bus),("fold_id",fold_id)):
            if not np.array_equal(z[k],v):raise ValueError("OOF alignment mismatch")
        scores=z["scores"]
    if scores.shape!=(num,*part.y.shape) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():
        raise ValueError("OOF score contract")
    return scores

def summarize(a,git,part,bus,fold_id,identity):
    check(a.cache,"cache",identity,git)
    scores=[];runtime=[];worker=[]
    for seed in SEEDS:
        root=a.runs_root/f"s{seed}";m=check(root,"seed_oof",identity,git)
        if (m["seed"]!=seed or m["fold_fits"]!=16 or m["fold_prediction_runs"]!=32
            or not m["model_fit_performed"] or m["cache_manifest_sha256"]!=sha256_file(a.cache/"run_manifest.json")
            or read_json(root/"roster.json")!=[{**c,"seed":seed} for c in CONDITIONS]):
            raise ValueError("Incomplete seed protocol")
        r=pd.read_csv(root/"runtime.csv")
        if len(r)!=16 or r.parameter_count.nunique()!=1 or set(r.model)!=set(MODELS):raise ValueError("Missing or unequal-capacity fits")
        runtime.append(r);scores.append(aligned(root,part,bus,fold_id,len(CONDITIONS)))
        worker.append(dict(seed=seed,manifest_sha256=sha256_file(root/"run_manifest.json")))
    scores=np.concatenate(scores)
    with threadpool_limits(limits=a.threads):tables=analysis(scores,part,fold_id)
    info=dict(complete=True,training_storms=len(set(part.storm_id)),folds=4,fold_fits=48,fold_prediction_runs=96,
        oof_runs=len(roster()),bootstrap_comparisons=len(tables["paired_storm_bootstrap"]),
        bootstrap_draws=BOOTSTRAP_DRAWS,independent_test_authorized=False,scope="development-only grouped OOF")
    with staged_directory(a.output_dir) as out:
        np.savez_compressed(out/"oof_scores.npz",scores=scores,labels=part.y,storm_id=part.storm_id.astype(str),
            snapshot_id=part.snapshot_id.astype(str),bus_id=bus,fold_id=fold_id)
        for name,frame in tables.items():frame.to_csv(out/f"{name}.csv",index=False)
        pd.concat(runtime,ignore_index=True).to_csv(out/"runtime.csv",index=False)
        write_json(out/"roster.json",roster());write_json(out/"summary.json",info);write_json(out/"seed_provenance.json",worker)
        if clean_commit()!=git:raise ValueError("Source changed")
        write_json(out/"run_manifest.json",manifest(out,"oof_summary",identity,git,model_fit_performed=False,
            cache_manifest_sha256=sha256_file(a.cache/"run_manifest.json"),seed_provenance=worker))
    print(json.dumps(info,indent=2))

def verify_summary(a,git,part,bus,fold_id,identity):
    check(a.run,"oof_summary",identity,git)
    if read_json(a.run/"roster.json")!=roster():raise ValueError("OOF roster mismatch")
    scores=aligned(a.run,part,bus,fold_id,len(roster()))
    with threadpool_limits(limits=a.threads):tables=analysis(scores,part,fold_id)
    for name,frame in tables.items():
        pd.testing.assert_frame_equal(pd.read_csv(a.run/f"{name}.csv",float_precision="round_trip"),frame,
                      check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    print(json.dumps(dict(verified=True,oof_runs=len(roster()),bootstrap_comparisons=len(tables["paired_storm_bootstrap"]),
                          independent_test_authorized=False),indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audit","cache","train","summarize","verify"))
    p.add_argument("--dataset",type=Path,default=DATASET);p.add_argument("--phase10",type=Path,required=True)
    p.add_argument("--cache",type=Path);p.add_argument("--runs-root",type=Path);p.add_argument("--run",type=Path)
    p.add_argument("--output-dir",type=Path);p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    try:
        if a.threads<1:raise ValueError("Positive threads required")
        if a.stage in ("cache","train","summarize") and (a.output_dir is None or a.output_dir.exists()):raise ValueError("Fresh output required")
        if a.stage in ("train","summarize") and a.cache is None:raise ValueError("Specify --cache")
        if a.stage=="train" and a.seed is None:raise ValueError("Specify --seed")
        if a.stage=="summarize" and a.runs_root is None:raise ValueError("Specify --runs-root")
        if a.stage=="verify" and a.run is None:raise ValueError("Specify --run")
        git=clean_commit();gate,part,edges,bus,folds,fold_id,identity=scope(a.dataset,a.phase10)
        if a.stage=="audit":print(json.dumps(dict(passed=True,training_storms=82,training_snapshots=665,folds=4,edges=edges.shape[1],heldout_authorized=False),indent=2))
        elif a.stage=="cache":cache(a,git,gate,part,edges,bus,folds,fold_id,identity)
        elif a.stage=="train":train(a,git,gate,part,edges,bus,folds,fold_id,identity)
        elif a.stage=="summarize":summarize(a,git,part,bus,fold_id,identity)
        else:verify_summary(a,git,part,bus,fold_id,identity)
        return 0
    except Exception as e:
        print(f"Phase 11A failed: {type(e).__name__}: {e}",flush=True);return 1

if __name__=="__main__":raise SystemExit(main())
