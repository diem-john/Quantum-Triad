"""Gate 10: immutable held-out inference and reproducible evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import run_phase9 as p9
from scripts.run_phase4_quantum import clean_commit, verify_inventory, read_json
from scripts.prepare_phase2 import staged_directory, write_json
from src.classical_baselines import Partition
from src.phase2_data import sha256_file, FEATURE_NAMES
from src.phase4_features import rows_of
from src.phase5d_optimization import check_feature_meta
from src.phase8a_noise import probabilities, profiles
from src.phase9_conformal import MODELS, QUANTUM, SEEDS, CASES, DOMAINS, cases_for, prediction_sets
from src.phase10_analysis import (
    N_BOOT, BOOT_SEED, POINT, SET, key, roster_for, calibrator_index,
    run_metrics, summarize, paired_bootstrap,
)

GATE = p9.ROOT / "configs/approved_phase10.json"
PARTS = ("test", "danas")


def accepted_calibration(args):
    gate = read_json(GATE)
    if (gate["gate"] != "10" or gate["status"] != "approved" or gate["risk_threshold"] != .43
        or gate["alpha"] != .1 or gate["score_runs_per_partition"] != 48
        or gate["calibrators_per_partition"] != 96 or gate["bootstrap_draws"] != N_BOOT
        or gate["bootstrap_seed"] != BOOT_SEED or set(gate["partitions"]) != set(PARTS)
        or any(gate["partitions"][p]["shot_domain"] != DOMAINS[p] for p in PARTS)):
        raise ValueError("Gate 10 approval missing or changed")
    trainval, cal, edges, bus, identity, _, selection = p9.scope(args.dataset, args.phase8c)
    if identity["dataset_id"] != gate["dataset_id"]:
        raise ValueError("Approved dataset changed")
    m = p9.checked(args.phase9 / "run_manifest.json", gate["phase9_manifest_sha256"])
    if m["git"] != {"commit": gate["phase9_commit"], "tracked_worktree_dirty": False}:
        raise ValueError("Phase 9 source binding mismatch")
    p9.verify_run(args.phase9, cal, bus, identity, selection)
    roster = p9.score_roster(selection)
    fits = calibrator_index(read_json(args.phase9 / "calibrators.json"), roster)
    identity = {**identity, "gate10_sha256": sha256_file(GATE),
                "phase9_manifest_sha256": gate["phase9_manifest_sha256"]}
    return gate, trainval, cal, edges, bus, identity, selection, roster, fits


def heldout_parts(dataset, gate, seen, edges, bus):
    """Only called after accepted_calibration. No risk audit tensors enter model inputs."""
    split = read_json(dataset / "partition_manifest.json")
    parts, timestamps = {}, {}
    for name in PARTS:
        file = "historical" if name == "test" else "danas"
        with np.load(dataset / f"{file}.npz", allow_pickle=False) as z:
            mask = z["partition"] == ("test" if name == "test" else "case_study")
            part = Partition(*(z[k][mask] for k in ("X_raw", "X_angle", "y", "storm_id", "snapshot_id")))
            stamps = z["origin_utc_s"][mask].copy()
            if (not np.array_equal(z["edge_index"], edges) or not np.array_equal(z["bus_id"], bus)
                or list(z["feature_names"]) != list(FEATURE_NAMES)):
                raise ValueError("Held-out graph/feature alignment mismatch")
        groups = set(part.storm_id)
        expect = set(split["historical_storms"]["test"] if name == "test" else split["independent_case_study"])
        spec = gate["partitions"][name]
        n = spec["snapshots"]
        if (groups != expect or len(groups) != spec["storms"] or
            part.X_angle.shape != (n,33,4,4) or part.X_raw.shape != part.X_angle.shape
            or part.y.shape != (n,33) or part.y.size != spec["labels"] or int(part.y.sum()) != spec["positives"]
            or not np.isin(part.y,[0,1]).all() or not np.isfinite(part.X_angle).all()
            or not np.isfinite(part.X_raw).all() or len(set(part.snapshot_id)) != n
            or stamps.shape != (n,) or not np.isfinite(stamps).all()
            or any(groups & set(other.storm_id) or set(part.snapshot_id) & set(other.snapshot_id)
                   for other in seen + list(parts.values()))):
            raise ValueError("Held-out split isolation or count mismatch")
        parts[name], timestamps[name] = part, stamps
    return parts, timestamps


def original_results(root, seed):
    prior = read_json(p9.PRIOR)
    path = root / "runs" / f"s{seed}"
    m = p9.checked(path/"run_manifest.json", prior["phase5d_run_manifest_sha256"][str(seed)])
    verify_inventory(path, "run_manifest.json", m)
    results = {r["model"]: r for r in m["results"]}
    if (not m["complete"] or m["heldout_model_predictions_generated"]
        or set(results) != set(MODELS) or len(m["results"]) != len(MODELS)):
        raise ValueError("Frozen checkpoint roster mismatch")
    return path, results


def verify_checkpoint_bindings(root, selection):
    for seed in SEEDS:
        path, results = original_results(root, seed)
        for name, res in results.items():
            record = selection["sources"][str(seed)][name]
            if (sha256_file(path/"models"/name/"model.pt") != record["checkpoint_sha256"]
                or res["validation_selected"]["threshold"] != record["threshold"]):
                raise ValueError("Original checkpoint or threshold changed")


def score_seed(args, seed, trainval, parts, edges, bus, selection):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase3_graph import _seed
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    edge = torch.tensor(edges, dtype=torch.long, device=device)
    path, results = original_results(args.phase5d, seed)
    train, val = trainval["train"], trainval["validation"]
    scores, replay, timing, resource = {}, [], [], []
    with threadpool_limits(limits=args.threads):
        _seed(seed, args.threads)
        frozen, metas, valcache = {}, {}, {}
        for name in MODELS:
            res = results[name]; meta = res["feature_transform"]; base = meta["model"]
            check_feature_meta(meta, base, train, val, res["case"]["mask"], seed)
            if base in metas and metas[base] != meta:
                raise ValueError("Shared frozen transform mismatch")
            metas[base] = meta
            graph = p9.frozen_graph(path, res, selection["sources"][str(seed)][name], device)
            if base not in valcache:
                valcache[base] = p9.feature_map(val.X_angle, meta, seed, CASES[0], "validation_replay")
            pred = p9.predict(graph, valcache[base], edge, device)
            replay.append(dict(model=name,seed=seed,**p9.check_ideal(path,res,pred,val,bus)))
            frozen[name] = (graph,meta)
        print(f"Seed {seed}: all 8 validation replays verified", flush=True)
        for partition in PARTS:
            part = parts[partition]
            # No labels or identifiers are forwarded to any feature map or model.
            r = rows_of(part.X_angle)
            unique, inv = np.unique(r, axis=0, return_inverse=True); inv = inv.reshape(-1)
            joint = {}
            for profile in ("ideal", "moderate"):
                t = perf_counter()
                joint[profile] = probabilities(unique,seed,profiles()[profile])[inv]
                resource.append(dict(seed=seed,partition=partition,profile=profile,
                    occurrences=len(r),unique_rows=len(unique),joint_probability_seconds=perf_counter()-t,
                    backend="NumPy CPU exact state/density matrix"))
            cache = {}; vals = []
            for name in MODELS:
                graph, meta = frozen[name]; base = meta["model"]
                for c in cases_for(name):
                    k = (base,c["id"]); reused = k in cache
                    t = perf_counter()
                    if not reused:
                        cache[k] = p9._frozen_feature_map(part.X_angle,meta,seed,c,partition,
                            joint[c["profile"]] if name in QUANTUM else None)
                    feature_seconds = perf_counter()-t if not reused else 0.
                    t = perf_counter()
                    vals.append(p9.predict(graph,cache[k],edge,device))
                    timing.append(dict(seed=seed,partition=partition,model=name,id=c["id"],
                        feature_seconds=feature_seconds,shared_feature_reused=reused,
                        graph_inference_seconds=perf_counter()-t,graph_device=str(device),
                        logical_shots=len(r)*c["shots"] if name in QUANTUM else 0))
                print(f"Seed {seed} {partition}: {name}",flush=True)
            scores[partition] = np.asarray(vals)
    return scores, replay, pd.DataFrame(timing), pd.DataFrame(resource)


def score_file(out, name, arr, part, bus, timestamps):
    np.savez_compressed(out/f"{name}_scores.npz",scores=arr,labels=part.y,
        storm_id=part.storm_id.astype(str),snapshot_id=part.snapshot_id.astype(str),
        bus_id=bus,origin_utc_s=timestamps)


def read_scores(root, name, part, bus, timestamps, n):
    with np.load(root/f"{name}_scores.npz",allow_pickle=False) as z:
        for k, v in (("labels",part.y),("storm_id",part.storm_id.astype(str)),
                    ("snapshot_id",part.snapshot_id.astype(str)),("bus_id",bus),("origin_utc_s",timestamps)):
            if not np.array_equal(z[k],v):
                raise ValueError("Held-out score alignment mismatch")
        a = z["scores"]
    if a.shape != (n,*part.y.shape) or not np.isfinite(a).all() or (a<0).any() or (a>1).any():
        raise ValueError("Invalid held-out score tensor")
    return a


def manifest(out, stage, identity, git, **extra):
    m = p9.manifest(out,stage,identity,git,complete=True,calibration_performed=False,
                    test_authorized=True,prediction_partitions=list(PARTS),**extra)
    m.update(phase="10",heldout_model_predictions_generated=True)
    return m


def check_manifest(root, stage, identity):
    m = read_json(root/"run_manifest.json")
    verify_inventory(root,"run_manifest.json",m)
    if (m["phase"]!="10" or m["stage"]!=stage or m["identity"]!=identity
        or not m["complete"] or not m["test_authorized"] or not m["heldout_model_predictions_generated"]
        or m["model_fit_performed"] or m["threshold_selection_performed"] or m["calibration_performed"]
        or m["prediction_partitions"]!=list(PARTS) or m["git"]["tracked_worktree_dirty"] is not False):
        raise ValueError("Phase 10 manifest scope mismatch")
    return m


def check_replay(rows, seeds):
    if len(rows)!=8*len(seeds) or {(p["model"],p["seed"]) for p in rows}!={(m,s) for m in MODELS for s in seeds}:
        raise ValueError("Incomplete validation replay")
    if any(not 0<=p["score_max_abs_error"]<=1e-5 or not 0<=p["ap_max_abs_error"]<=1e-4
        or set(p["boundary_disagreements"])!={"default","validation_selected"}
        or any(not 0<=v<=2 for v in p["boundary_disagreements"].values()) for p in rows):
        raise ValueError("Replay parity failure")


def write_seed(args, git, identity, parts, timestamps, bus, roster, scores, replay, timing, resource):
    check_replay(replay,(args.seed,))
    with staged_directory(args.output_dir) as out:
        for name in PARTS:
            rr = roster_for(roster,name,args.seed)
            score_file(out,name,scores[name],parts[name],bus,timestamps[name])
            write_json(out/f"{name}_roster.json",rr)
            read_scores(out,name,parts[name],bus,timestamps[name],len(rr))
        write_json(out/"validation_replay.json",replay)
        timing.to_csv(out/"runtime.csv",index=False);resource.to_csv(out/"shared_quantum_runtime.csv",index=False)
        if clean_commit()!=git:raise ValueError("Source changed during held-out run")
        write_json(out/"run_manifest.json",manifest(out,"seed_inference",identity,git,seed=args.seed,
            score_runs_per_partition=16))


def collect(root, identity, parts, stamps, bus, roster):
    scores = {p:[] for p in PARTS}; replay=[]; runtime=[]; resource=[]; provenance=[]; commits=set()
    for seed in SEEDS:
        folder=root/f"s{seed}";m=check_manifest(folder,"seed_inference",identity)
        if m["seed"]!=seed or m["score_runs_per_partition"]!=16:
            raise ValueError("Seed manifest mismatch")
        commits.add(m["git"]["commit"])
        provenance.append(dict(seed=seed,manifest_sha256=sha256_file(folder/"run_manifest.json"),git=m["git"]))
        rr=read_json(folder/"validation_replay.json");check_replay(rr,(seed,));replay.extend(rr)
        for name in PARTS:
            expected=roster_for(roster,name,seed)
            if read_json(folder/f"{name}_roster.json")!=expected:
                raise ValueError("Held-out roster mismatch")
            scores[name].append(read_scores(folder,name,parts[name],bus,stamps[name],len(expected)))
        runtime.append(pd.read_csv(folder/"runtime.csv"))
        resource.append(pd.read_csv(folder/"shared_quantum_runtime.csv"))
    if len(commits)!=1 or commits!={clean_commit()["commit"]}:raise ValueError("Seed workers and summary must use the same clean commit")
    return {p:np.concatenate(scores[p]) for p in PARTS},replay,pd.concat(runtime,ignore_index=True),pd.concat(resource,ignore_index=True),provenance


def analysis_tables(scores, parts, roster, fits):
    point,sets,sp,ss=[],[],[],[]
    for name in PARTS:
        a,b,c,d=run_metrics(scores[name],parts[name],roster_for(roster,name),fits)
        point.append(a);sets.append(b);sp.append(c);ss.append(d)
    point,sets,sp,ss=(pd.concat(v,ignore_index=True) for v in (point,sets,sp,ss))
    base=["partition","model","profile","shots"]
    boot=paired_bootstrap(scores["test"],parts["test"],roster_for(roster,"test"),fits)
    return dict(point_metrics=point,conformal_metrics=sets,storm_point_metrics=sp,storm_conformal_metrics=ss,
        point_summary=summarize(point,POINT,[*base,"policy"]),conformal_summary=summarize(sets,SET,[*base,"method"]),
        historical_paired_bootstrap=boot)


def summary_info(parts, tables):
    return dict(complete=True,dataset_id=read_json(GATE)["dataset_id"],
        partitions={p:dict(storms=len(set(parts[p].storm_id)),snapshots=len(parts[p].y),
                          labels=parts[p].y.size,positive_labels=int(parts[p].y.sum())) for p in PARTS},
        score_runs_per_partition=48,conformal_evaluations_per_partition=96,
        validation_replays=24,bootstrap_draws=N_BOOT,bootstrap_comparisons=len(tables["historical_paired_bootstrap"]),
        heldout_model_predictions_generated=True,model_fit_performed=False,threshold_selection_performed=False,
        calibration_performed=False,case_study_scope="one storm; descriptive only",labels="synthetic vulnerability proxies")


def save_summary(args,git,identity,parts,stamps,bus,roster,fits):
    scores,replay,timing,resource,provenance=collect(args.runs_root,identity,parts,stamps,bus,roster)
    with threadpool_limits(limits=args.threads):
        tables=analysis_tables(scores,parts,roster,fits)
    with staged_directory(args.output_dir) as out:
        for name in PARTS:
            score_file(out,name,scores[name],parts[name],bus,stamps[name])
            write_json(out/f"{name}_roster.json",roster_for(roster,name))
        for name,frame in tables.items():frame.to_csv(out/f"{name}.csv",index=False)
        timing.to_csv(out/"runtime.csv",index=False);resource.to_csv(out/"shared_quantum_runtime.csv",index=False)
        write_json(out/"validation_replay.json",replay)
        write_json(out/"frozen_calibrators.json",list(fits.values()))
        write_json(out/"seed_provenance.json",provenance)
        from scripts.phase10_figures import case_figures
        case_figures(out,args.dataset,scores["danas"],parts["danas"],stamps["danas"],bus,roster_for(roster,"danas"),fits)
        info=summary_info(parts,tables)
        write_json(out/"summary.json",info)
        if clean_commit()!=git:raise ValueError("Source changed during summary")
        write_json(out/"run_manifest.json",manifest(out,"final_summary",identity,git,seed_provenance=provenance,
            bootstrap_draws=N_BOOT,score_runs_per_partition=48))
    print(json.dumps(info,indent=2))


def verify_summary(args,identity,parts,stamps,bus,roster,fits):
    m=check_manifest(args.run,"final_summary",identity)
    if (m["score_runs_per_partition"]!=48 or m["bootstrap_draws"]!=N_BOOT
        or m["seed_provenance"]!=read_json(args.run/"seed_provenance.json")
        or {x["seed"] for x in m["seed_provenance"]}!=set(SEEDS)):
        raise ValueError("Incomplete summary provenance")
    if read_json(args.run/"frozen_calibrators.json")!=list(fits.values()):
        raise ValueError("Calibration parameters changed")
    check_replay(read_json(args.run/"validation_replay.json"),SEEDS)
    scores={}
    for name in PARTS:
        expected=roster_for(roster,name)
        if read_json(args.run/f"{name}_roster.json")!=expected:raise ValueError("Summary roster mismatch")
        scores[name]=read_scores(args.run,name,parts[name],bus,stamps[name],48)
    with threadpool_limits(limits=args.threads):
        tables=analysis_tables(scores,parts,roster,fits)
    for name,frame in tables.items():
        pd.testing.assert_frame_equal(pd.read_csv(args.run/f"{name}.csv",float_precision="round_trip"),
            frame,check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    if read_json(args.run/"summary.json")!=summary_info(parts,tables):raise ValueError("Summary counts changed")
    print(json.dumps(dict(verified=True,score_runs=96,conformal_evaluations=192,
        historical_bootstrap_rows=len(tables["historical_paired_bootstrap"])),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("audit","infer","summarize","verify"))
    p.add_argument("--dataset",type=Path,default=p9.DATASET)
    p.add_argument("--phase8c",type=Path,required=True)
    p.add_argument("--phase9",type=Path,required=True)
    p.add_argument("--phase5d",type=Path,default=Path("artifacts/phase5d"))
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--runs-root",type=Path)
    p.add_argument("--output-dir",type=Path)
    p.add_argument("--run",type=Path)
    args=p.parse_args()
    try:
        if args.threads<1:raise ValueError("Positive thread count required")
        if args.stage in ("infer","summarize") and (args.output_dir is None or args.output_dir.exists()):
            raise ValueError("Fresh output directory required; never overwrite a run")
        if args.stage=="infer" and args.seed is None:raise ValueError("Specify --seed")
        if args.stage=="summarize" and args.runs_root is None:raise ValueError("Specify --runs-root")
        if args.stage=="verify" and args.run is None:raise ValueError("Specify --run")
        git=clean_commit()
        gate,trainval,cal,edges,bus,identity,selection,roster,fits=accepted_calibration(args)
        parts,stamps=heldout_parts(args.dataset,gate,[*trainval.values(),cal],edges,bus)
        if args.stage=="audit":
            verify_checkpoint_bindings(args.phase5d,selection)
            print(json.dumps(dict(passed=True,calibrators=len(fits),partitions=gate["partitions"],
                                  checkpoint_bindings_verified=24,heldout_model_predictions_generated=False),indent=2))
        elif args.stage=="infer":
            scores,replay,timing,resource=score_seed(args,args.seed,trainval,parts,edges,bus,selection)
            write_seed(args,git,identity,parts,stamps,bus,roster,scores,replay,timing,resource)
        elif args.stage=="summarize":
            save_summary(args,git,identity,parts,stamps,bus,roster,fits)
        else:
            verify_summary(args,identity,parts,stamps,bus,roster,fits)
        return 0
    except Exception as exc:
        print(f"Phase 10 failed: {type(exc).__name__}: {exc}",flush=True);return 1

if __name__=="__main__":raise SystemExit(main())
