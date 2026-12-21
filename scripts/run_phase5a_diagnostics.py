"""Verify all frozen Phase 4 artifacts and diagnose feature quality on TRAIN only."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.prepare_phase2 import staged_directory, write_json
from scripts.run_phase4_quantum import context, clean_commit, read_cache, read_json, inventory, versions
from scripts.summarize_phase4 import summarize as summarize_phase4
from src.phase2_data import FEATURE_NAMES, sha256_file
from src.phase4_features import rows_of, select_landmarks, train_rbf_scaler
from src.phase5_diagnostics import (PROBES, angle_audit, distribution_rows, geometry_diagnostics,
    group_folds, landmark_diagnostics, run_probes, sensitivity_diagnostics, validate_config, verify_cache, exact_features)

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase5a.json"
CONFIG=ROOT/"configs/phase5a.diagnostics.json"


def verify_gate(identity):
    gate=read_json(GATE);cfg=validate_config(read_json(CONFIG))
    if (gate.get("gate")!=5 or gate.get("status")!="approved" or gate.get("dataset_id")!=identity["dataset_id"] or
        gate.get("phase4_expected_model_seeds")!=15 or gate.get("phase4_observed_model_seeds")!=15):
        raise ValueError("Explicit Gate 5A approval required.")
    return cfg,{"gate5a_sha256":sha256_file(GATE),"phase5a_config_sha256":sha256_file(CONFIG)}


def phase4_verified(dataset,phase3,runs):
    with tempfile.TemporaryDirectory() as tmp:
        s=summarize_phase4(dataset,phase3,runs,Path(tmp)/"summary",require_complete=True)
    if not s["all_expected_model_seeds_complete"] or s["observed_model_seed_runs"]!=15:
        raise ValueError("Complete all Phase 4 runs first.")
    manifests={}
    for path in sorted(Path(runs).glob("*/run_manifest.json")):
        m=read_json(path)
        if m["seed"] in manifests: raise ValueError("Duplicate Phase 4 run seed.")
        manifests[m["seed"]]=(path,m)
    return s,manifests


def paired_cache(cache_root,run_path,run_manifest,identity,parts,qcfg,seed):
    """Require exact original cache, not just a replacement with a valid format."""
    path=Path(cache_root)/f"s{seed}"
    c,features=read_cache(path,identity,parts,qcfg,seed)
    cache_manifest_sha=sha256_file(path/"cache_manifest.json")
    if (cache_manifest_sha!=run_manifest["cache_manifest_sha256"] or
        c["file_sha256"]["features.npz"]!=run_manifest["cache_features_sha256"] or
        c!=read_json(run_path.parent/"cache_manifest.json")):
        raise ValueError(f"Phase 4 seed {seed} does not match original input feature cache.")
    return c,features["train"],{"seed":seed,"run_manifest_sha256":sha256_file(run_path),
                                 "cache_manifest_sha256":cache_manifest_sha,
                                 "features_sha256":c["file_sha256"]["features.npz"]}


def aggregate_probes(frame):
    # All folds share their exact held-in/out storm assignments across seed
    # and representation. Fold mean is descriptive, not an IID confidence interval.
    metrics=[]
    for name,g in frame.groupby("representation"):
        by_seed=g.groupby("seed")[["AP","AUROC"]].mean()
        metrics.append({"representation":name,"n_seeds":len(by_seed),"n_folds_per_seed":int(len(g)//len(by_seed)),
                        "mean_fold_AP":float(by_seed.AP.mean()),"seed_sd_fold_AP":float(by_seed.AP.std(ddof=1)),
                        "mean_fold_AUROC":float(by_seed.AUROC.mean())})
    return sorted(metrics,key=lambda x:(-x["mean_fold_AP"],x["representation"]))


def run(args):
    if args.threads<1: raise ValueError("Threads must be positive.")
    git=clean_commit()
    qcfg,_,parts,_,_,identity=context(args.dataset)
    cfg,gate_identity=verify_gate(identity)
    if args.output_dir.exists(): raise FileExistsError(f"Refusing to overwrite diagnostic run: {args.output_dir}")
    prior,manifests=phase4_verified(args.dataset,args.phase3_runs,args.phase4_runs)
    train=parts["train"];folds=group_folds(train,cfg)
    rows=rows_of(train.X_angle);raw=rows_of(train.X_raw)
    bounds=read_json(Path(args.dataset)/"config.json")["feature_bounds"]
    endpoints=angle_audit(train,bounds,FEATURE_NAMES)
    unique,first=np.unique(rows,axis=0,return_index=True)
    # Same distinct sample across all seeds for paired comparisons.
    indices=first[np.random.default_rng(cfg["fold_seed"]+20000).choice(len(unique),
        size=min(len(unique),cfg["geometry_max_unique_rows"]),replace=False)]
    sample=rows[indices]
    all_rows={"feature_distributions":[],"geometry":[],"sensitivity":[],"endpoint_alias":[],
              "jacobian_conditioning":[],"landmark_coverage":[],"probe_metrics":[],"angle_reconstruction":[]}
    checks=[];fold_evidence=[];provenance=[]
    start=perf_counter()
    for seed in cfg["seeds"]:
        print(f"Seed {seed}: validating original run/cache",flush=True)
        run_path,run_manifest=manifests[seed]
        cache,features,pro=paired_cache(args.cache_root,run_path,run_manifest,identity,parts,qcfg,seed)
        provenance.append(pro)
        with threadpool_limits(limits=args.threads):
            audit=verify_cache(train,features,seed,cfg["cache_parity_atol"])
            checks.append({"seed":seed,"backend":cache["backend"],"target":cache["target"],
                           **{k:v for k,v in audit.items() if k in ("rows","unique_rows","branch_errors","passed")}})
            print("  Independent full training cache parity passed:",json.dumps(checks[-1]["branch_errors"]),flush=True)
            flat={name:features[name].reshape(len(rows),-1) for name in ("a","b","rbf")}
            for name,x in {"raw":raw,"angle":rows,**flat}.items():
                all_rows["feature_distributions"].extend({"seed":seed,**r} for r in distribution_rows(name,x))
            geo=geometry_diagnostics(sample,{k:v[indices] for k,v in flat.items()},cfg,seed)
            sen,alias,rank=sensitivity_diagnostics(sample,audit["weights"],audit["landmarks"],audit["mean"],audit["scale"],cfg)
            land=landmark_diagnostics(rows,audit["landmarks"],audit["mean"],audit["scale"])
            for name,data in (("geometry",geo),("sensitivity",sen),("endpoint_alias",alias),("jacobian_conditioning",rank),("landmark_coverage",[land])):
                all_rows[name].extend({"seed":seed,**r} for r in data)
        probe,decode,folds_record=run_probes(train,folds,audit["weights"],cfg,seed,args.threads,
            progress=lambda s,k: print(f"  seed {s} storm fold {k+1}/{cfg['folds']} complete",flush=True))
        all_rows["probe_metrics"].extend(probe);all_rows["angle_reconstruction"].extend(decode)
        fold_evidence.append({"seed":seed,"folds":folds_record})
    frame=pd.DataFrame(all_rows["probe_metrics"])
    if len(frame)!=len(cfg["seeds"])*cfg["folds"]*len(PROBES): raise RuntimeError("Incomplete grouped probes.")
    probe_summary=aggregate_probes(frame)
    # Paired delta against the relevant fixed diagnostic comparator.
    delta=[]
    pivot=frame.pivot(index=["seed","fold"],columns="representation",values="AP")
    for q,c in (("a","angle"),("b","rbf"),("a_b","angle"),("angle_a","angle_cos"),
                ("angle_b","angle_rbf"),("angle_a_b","angle_cos_rbf"),("angle_a_b","angle_a_rbf")):
        d=(pivot[q]-pivot[c]).groupby("seed").mean()
        delta.append({"representation":q,"control":c,"mean_AP_delta":float(d.mean()),
                      "seed_sd_AP_delta":float(d.std(ddof=1))})
    # Only prior validation results are retained; no new outer predictions.
    result={"phase":"5A","dataset_id":identity["dataset_id"],"phase4_completed_model_seed_runs":15,
            "training_storms":int(len(set(train.storm_id))),"training_snapshots":len(train.y),
            "training_labels":int(train.y.size),"training_positive_labels":int(train.y.sum()),
            "scope":"train only; original Phase 4 validation reports were verified, not refit or used to select probes",
            "new_outer_validation_predictions":False,"calibration_test_danas_predictions":False,
            "cache_parity":checks,"angle_endpoint_audit":endpoints,"phase4_paired_AP_deltas":prior["paired_AP_deltas"],
            "geometry":all_rows["geometry"],"jacobian_conditioning":all_rows["jacobian_conditioning"],
            "endpoint_alias":all_rows["endpoint_alias"],"landmark_coverage":all_rows["landmark_coverage"],
            "grouped_probe_summary":probe_summary,"paired_probe_AP_deltas":delta,
            "notes":["Fold results are descriptive, not independent confidence intervals.",
                     "A/B reconstruction and AP probes use fixed linear models, not optimized STGNNs.",
                     "A's global-phase endpoint alias is structural; its task impact is not proved by diagnostics.",
                     "No model or circuit has been selected, no simulated noise or quantum advantage is claimed."],
            "elapsed_seconds":perf_counter()-start}
    with staged_directory(args.output_dir) as out:
        for key,data in all_rows.items():
            df=pd.DataFrame(data)
            if "input_index" in df: df["input_feature"]=df["input_index"].map(dict(enumerate(FEATURE_NAMES)))
            df.to_csv(out/f"{key}.csv",index=False)
        pd.DataFrame(endpoints).to_csv(out/"angle_endpoint_audit.csv",index=False)
        pd.DataFrame(probe_summary).to_csv(out/"probe_summary.csv",index=False)
        pd.DataFrame(delta).to_csv(out/"paired_probe_AP_deltas.csv",index=False)
        write_json(out/"phase4_verified_summary.json",prior)
        write_json(out/"grouped_folds.json",fold_evidence)
        write_json(out/"summary.json",result)
        write_json(out/"diagnostic_config.json",cfg)
        if clean_commit()!=git or context(args.dataset)[-1]!=identity or verify_gate(identity)[1]!=gate_identity:
            raise RuntimeError("Code or data identity changed during diagnostics.")
        for p in provenance:
            rp,_=manifests[p["seed"]];cp=Path(args.cache_root)/f"s{p['seed']}"
            if sha256_file(rp)!=p["run_manifest_sha256"] or sha256_file(cp/"cache_manifest.json")!=p["cache_manifest_sha256"] or sha256_file(cp/"features.npz")!=p["features_sha256"]:
                raise RuntimeError("Original Phase 4 run or cache changed during diagnostics.")
        manifest={"phase":"5A","identity":{**identity,**gate_identity},"git":git,"packages":versions(),
                  "created_utc":datetime.now(timezone.utc).isoformat(),"phase4_provenance":provenance,
                  "data_partitions_for_diagnostics":["train"],"new_outer_validation_predictions":False,
                  "calibration_test_danas_predictions":False,"file_sha256":inventory(out,"run_manifest.json")}
        write_json(out/"run_manifest.json",manifest)
    print(json.dumps({"dataset_id":result["dataset_id"],"verified_phase4_runs":15,
                      "all_cache_parity_passed":all(x["passed"] for x in checks),
                      "grouped_probe_fits":len(frame),"grouped_probe_summary":probe_summary,
                      "output":str(args.output_dir)},indent=2))
    return result


def training_preview(args):
    """CI-only structural preview; explicitly not a Gate 5A completed run."""
    git=clean_commit()
    _,_,parts,_,_,identity=context(args.dataset)
    cfg,gate_identity=verify_gate(identity)
    train=parts["train"]; rows=rows_of(train.X_angle)
    bounds=read_json(Path(args.dataset)/"config.json")["feature_bounds"]
    endpoint=angle_audit(train,bounds,FEATURE_NAMES)
    unique=np.unique(rows,axis=0)
    sample=unique[np.random.default_rng(cfg["fold_seed"]+20000).choice(len(unique),
        size=min(len(unique),cfg["geometry_max_unique_rows"]),replace=False)]
    geometry=[]
    with threadpool_limits(limits=args.threads):
        for seed in cfg["seeds"]:
            _,l=select_landmarks(train.X_angle,seed)
            scaler=train_rbf_scaler(train.X_angle)
            f=exact_features(sample,np.random.RandomState(seed).standard_normal((2,4,3)),l,scaler.mean_,scaler.scale_)
            geometry.extend({"seed":seed,**r} for r in geometry_diagnostics(sample,f,cfg,seed))
    result={"stage":"independent_training_geometry_preview_not_gate_completion",
            "dataset_id":identity["dataset_id"],"git":git,"gate_identity":gate_identity,
            "training_rows":len(rows),"training_unique_angle_rows":len(unique),
            "angle_endpoint_audit":endpoint,"geometry":geometry,
            "original_phase4_runs_verified":False,"original_phase4_caches_verified":False,
            "new_predictions_generated":False,"note":"Analytic ideal maps only; full original cache comparison and grouped probes require workstation run."}
    with staged_directory(args.output_dir) as out:write_json(out/"preview.json",result)
    print(json.dumps(result,indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("artifacts/phase2/candidate-v3"))
    p.add_argument("--phase3-runs",type=Path,default=Path("artifacts/phase3"))
    p.add_argument("--phase4-runs",type=Path,default=Path("artifacts/phase4/runs"))
    p.add_argument("--cache-root",type=Path,default=Path("artifacts/phase4/cache"))
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--training-preview",action="store_true",help="CI training geometry only; no review or run acceptance")
    args=p.parse_args()
    try:
        if args.threads<1:raise ValueError("Threads must be positive.")
        (training_preview if args.training_preview else run)(args)
    except (ValueError,RuntimeError,OSError,KeyError,ImportError) as exc:
        print(f"Phase 5A failed: {exc}",file=sys.stderr);return 1
    return 0

if __name__=="__main__":raise SystemExit(main())
