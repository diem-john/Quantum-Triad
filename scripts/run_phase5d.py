"""Gate 5D: mask audit, isolated inner-fold TPE, freeze, and validation refits."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,inventory,verify_inventory,versions
from scripts.run_phase5c_graph import context as prior_context,DATASET
from src.classical_baselines import score_outputs
from src.phase2_data import sha256_file,FEATURE_NAMES
from src.phase5_diagnostics import group_folds
from src.phase5d_optimization import (MODELS,SEEDS,MASKS,DEFAULT,validate_config,screen_masks,
    fold_evidence,mask_tuple,rank_key,regimes,sliced,feature_pair,graph_config,validate_params,
    tune_trials,winner,variants,check_feature_meta)

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase5d.json"
CONFIG=ROOT/"configs/phase5d.optimization.json"
REPORT=ROOT/"docs/validation/phase5c/workstation-graph-results-v1"


def context(dataset):
    cfg=validate_config(read_json(CONFIG));gate=read_json(GATE)
    _,base,parts,edges,bus_ids,old=prior_context(dataset)
    root=REPORT/"summary-v1"
    if gate["gate"]!="5D" or gate["status"]!="approved" or gate["dataset_id"]!=old["dataset_id"]:
        raise ValueError("Gate 5D approval required.")
    if sha256_file(root/"summary_manifest.json")!=gate["phase5c_summary_manifest_sha256"]:
        raise ValueError("Approved Phase 5C summary changed.")
    m=read_json(root/"summary_manifest.json");verify_inventory(root,"summary_manifest.json",m)
    s=read_json(root/"summary.json")
    if (m["identity"]!=old or s["identity"]!=old or not m["complete"] or
        not s["all_expected_model_seeds_complete"] or s["observed_model_seed_runs"]!=39 or
        s["failed_fits"] or s["heldout_model_predictions_generated"] or
        s["cache_manifest_sha256"]!=gate["phase5c_cache_manifest_sha256"] or
        sha256_file(root/"cache_manifest.json")!=gate["phase5c_cache_manifest_sha256"]):
        raise ValueError("Approved Phase 5C evidence incomplete.")
    for r in s["run_provenance"]:
        p=REPORT/"runs"/r["run"]/"run_manifest.json"
        if sha256_file(p)!=r["run_manifest_sha256"]:raise ValueError("Archived Phase 5C run changed.")
    folds=group_folds(parts["train"],cfg)
    # Training folds must be exactly those previously frozen in 5B.
    records=read_json(ROOT/"docs/validation/phase5b/workstation-screen-parity-v1/screen-v1/fold_landmark_evidence.json")
    for i,(_,b) in enumerate(folds):
        for row in (r for r in records if r["fold"]==i):
            if row["overlap"] or row["assessment_storm_ids"]!=sorted(set(map(str,parts["train"].storm_id[b]))):
                raise ValueError("Original training storm folds changed.")
    identity={**old,"gate5d_sha256":sha256_file(GATE),"phase5d_config_sha256":sha256_file(CONFIG),
              "phase5c_summary_manifest_sha256":gate["phase5c_summary_manifest_sha256"]}
    return cfg,base,parts,edges,bus_ids,folds,identity


def fresh(a):
    if a.output_dir.exists():raise FileExistsError(f"Refusing to overwrite: {a.output_dir}")
    return clean_commit()


def manifest(out,identity,git,stage,**extra):
    return {"phase":"5D","stage":stage,"identity":identity,"git":git,
            "created_utc":datetime.now(timezone.utc).isoformat(),"packages":versions(),
            "cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES"),"noise":"none","shots":None,
            "heldout_model_predictions_generated":False,**extra,
            "file_sha256":inventory(out,"run_manifest.json")}


def guard(m,identity,git,stage):
    if (m["phase"]!="5D" or m["stage"]!=stage or m["identity"]!=identity or m["git"]!=git or
        m["noise"]!="none" or m["shots"] is not None or m["heldout_model_predictions_generated"] is not False):
        raise ValueError("Phase 5D manifest lineage/protocol changed.")


def ensure_current(a,git,identity):
    if clean_commit()!=git or context(a.dataset)[-1]!=identity:raise RuntimeError("Source/data changed.")


def check_mask_report(s,train,folds):
    if s["feature_names"]!=list(FEATURE_NAMES) or s["fold_evidence"]!=fold_evidence(train,folds):raise ValueError("Mask fold evidence mismatch.")
    exact=s["exact"]
    if len(exact)!=11 or {tuple(r["mask"]) for r in exact}!=set(MASKS) or sorted(exact,key=rank_key)!=exact:
        raise ValueError("Exact mask inventory/ranking mismatch.")
    for r in exact:
        if len(r["folds"])!=4 or [f["fold"] for f in r["folds"]]!=list(range(4)):
            raise ValueError("Mask fold inventory mismatch.")
        for metric,key in (("AP","mean_AP"),("balanced_accuracy","mean_balanced_accuracy")):
            v=[f[metric] for f in r["folds"]]
            if not all(np.isfinite(x) and 0<=x<=1 for x in v) or not np.isclose(np.mean(v),r[key],atol=1e-12,rtol=0):
                raise ValueError("Mask fold objective mismatch.")
    if s["selected_mask"]!=exact[0]["mask"] or s["regimes"]!=regimes(exact[0]["mask"]):
        raise ValueError("Mask decision differs from common exact rule.")
    lookup={tuple(r["mask"]):r for r in exact}
    if [r["seed"] for r in s["cgwo"]]!=list(SEEDS):raise ValueError("CGWO seed mismatch.")
    for r in s["cgwo"]:
        e=r["evaluations"];trace=r["trace"];seen=set()
        if r["proposals"]!=250 or len(trace)!=250 or len(r["history"])!=50 or len(e)!=r["unique_mask_evaluations"]:
            raise ValueError("CGWO budget mismatch.")
        for i,x in enumerate(trace):
            k=mask_tuple(x["mask"]);new=k not in seen;seen.add(k)
            if x["iteration"]!=i//5+1 or x["wolf"]!=i%5 or x["new_objective_evaluation"]!=new:
                raise ValueError("Invalid CGWO trace.")
            if any(not np.isclose(x[q],lookup[k][q],rtol=0,atol=1e-10) for q in ("mean_AP","mean_balanced_accuracy")):
                raise ValueError("CGWO objective differs from exact reference.")
        if seen!={tuple(x["mask"]) for x in e} or r["best"]!=min(e,key=rank_key):
            raise ValueError("CGWO selected mask mismatch.")
        if not np.isclose(r["AP_gap_to_exact"],exact[0]["mean_AP"]-r["best"]["mean_AP"],atol=1e-12,rtol=0):
            raise ValueError("CGWO objective gap mismatch.")
    return s


def mask_stage(a):
    git=fresh(a);cfg,_,parts,_,_,folds,identity=context(a.dataset)
    s=screen_masks(parts["train"],folds,a.threads);check_mask_report(s,parts["train"],folds)
    with staged_directory(a.output_dir) as out:
        write_json(out/"mask_report.json",s)
        pd.DataFrame([{**{k:v for k,v in r.items() if k!="folds"},"rank":i+1} for i,r in enumerate(s["exact"])]).to_csv(out/"exact_masks.csv",index=False)
        pd.DataFrame([{"seed":r["seed"],**v} for r in s["cgwo"] for v in r["trace"]]).to_csv(out/"cgwo_trace.csv",index=False)
        write_json(out/"config.json",cfg);ensure_current(a,git,identity)
        write_json(out/"run_manifest.json",manifest(out,identity,git,"training_mask_audit",
            data_partitions=["train"],new_outer_validation_predictions=False,complete=True))
    print(json.dumps({"feature_names":s["feature_names"],"selected_mask":s["selected_mask"],"regimes":s["regimes"],
        "exact_best_AP":s["exact"][0]["mean_AP"],"all_feature_AP":next(r["mean_AP"] for r in s["exact"] if r["mask"]==[1]*4),
        "CGWO":[{k:r[k] for k in ("seed","unique_mask_evaluations","AP_gap_to_exact","same_mask_as_exact","elapsed_seconds")} for r in s["cgwo"]]},indent=2))


def read_mask(root,identity,git,train,folds):
    root=Path(root);m=read_json(root/"run_manifest.json");guard(m,identity,git,"training_mask_audit")
    verify_inventory(root,"run_manifest.json",m)
    if not m["complete"] or m["data_partitions"]!=["train"] or m["new_outer_validation_predictions"] is not False:
        raise ValueError("Invalid mask scope.")
    return check_mask_report(read_json(root/"mask_report.json"),train,folds),sha256_file(root/"run_manifest.json")


def optuna_versions():
    import importlib.metadata
    return importlib.metadata.version("optuna")


def tune_stage(a):
    git=fresh(a);cfg,base,parts,edges,_,folds,identity=context(a.dataset)
    train=parts["train"];maskreport,mdigest=read_mask(a.mask_root,identity,git,train,folds)
    if a.regime not in maskreport["regimes"]:raise ValueError("Unregistered or duplicate mask regime.")
    mask=maskreport["regimes"][a.regime]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    from src.phase3_graph import fit_graph_representation
    import torch
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable.")
    prepared=[];feature_meta=[]
    for i,(x,v) in enumerate(folds):
        tr,va=sliced(train,x),sliced(train,v)
        ft,fv,meta=feature_pair(a.model,tr,va,mask,42,a.threads,check_parity=True)
        prepared.append((tr,va,ft,fv));feature_meta.append({"fold":i,**meta})
    trial_counter=0
    def evaluate(params):
        nonlocal trial_counter
        index=trial_counter;trial_counter+=1;rows=[]
        for i,(tr,va,ft,fv) in enumerate(prepared):
            try:
                result=fit_graph_representation(a.model,tr,va,ft,fv,edges,graph_config(base,params),42,a.threads,a.device)
                ap=float(max(x["validation_average_precision"] for x in result["history"]))
                # best checkpoint is reloaded; recompute AP directly from its output.
                from sklearn.metrics import average_precision_score
                value=float(average_precision_score(va.y.ravel(),result["scores"].ravel()))
                # CUDA scatter may be nondeterministic at floating-point
                # precision. Optimize actual reloaded predictions; retain
                # history AP and delta rather than discard a valid fit.
                rows.append({"fold":i,"AP":value,"history_best_AP":ap,
                             "reload_AP_delta":value-ap,"fit_seconds":result["fit_seconds"],
                             "runtime":result["graph_runtime"]})
                print(f"{a.model}/{a.regime} trial {index+1}/12 fold {i+1}/4 AP={value:.6f}",flush=True)
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                rows.append({"fold":i,"AP":None,"error":f"{type(exc).__name__}: {exc}"})
                print(f"Trial {index} fold {i} failed: {exc}",file=sys.stderr,flush=True)
                # preserve failed and completed fold records; no pruning.
                if a.device=="cuda":
                    import torch
                    torch.cuda.empty_cache()
        return rows
    ledger=tune_trials(evaluate)
    complete=len(ledger)==12 and all(x["status"]=="ok" for x in ledger)
    with staged_directory(a.output_dir) as out:
        write_json(out/"trials.json",ledger)
        write_json(out/"fold_features.json",feature_meta)
        write_json(out/"fold_evidence.json",fold_evidence(train,folds))
        write_json(out/"config.json",cfg)
        if complete:write_json(out/"best.json",winner(ledger))
        ensure_current(a,git,identity)
        if read_mask(a.mask_root,identity,git,train,folds)[1]!=mdigest:raise RuntimeError("Mask report changed.")
        write_json(out/"run_manifest.json",manifest(out,identity,git,"inner_tpe",
            model=a.model,regime=a.regime,mask=mask,mask_manifest_sha256=mdigest,device=a.device,
            tuning_seed=42,optuna_version=optuna_versions(),data_partitions=["train"],new_outer_validation_predictions=False,
            expected_trials=12,observed_trials=len(ledger),failed_trials=sum(r["status"]!="ok" for r in ledger),complete=complete))
    print(f"Study {a.model}/{a.regime}: {sum(r['status']=='ok' for r in ledger)}/12 successful",flush=True)
    return complete


def check_trials(ledger):
    if len(ledger)!=12 or [r["trial"] for r in ledger]!=list(range(12)) or ledger[0]["params"]!=DEFAULT:
        raise ValueError("TPE budget or baseline trial mismatch.")
    for r in ledger:
        validate_params(r["params"])
        if r["status"]!="ok" or r["error"] is not None:raise ValueError("Incomplete or failed TPE study.")
        fs=r["folds"]
        if len(fs)!=4 or [f["fold"] for f in fs]!=list(range(4)) or any(not np.isfinite(f["AP"]) or not 0<=f["AP"]<=1 for f in fs):
            raise ValueError("Trial fold coverage mismatch.")
        if not np.isclose(r["mean_AP"],np.mean([f["AP"] for f in fs]),rtol=0,atol=1e-12):
            raise ValueError("Trial mean AP mismatch.")
    return winner(ledger)


def derive_selection(tuning_root,maskreport,mdigest,identity,git,train,folds):
    expected={(m,r) for m in MODELS for r in maskreport["regimes"]}
    winners={m:{} for m in MODELS};seen=set();provenance=[];runtime=None
    for p in sorted(Path(tuning_root).glob("*/run_manifest.json")):
        m=read_json(p);root=p.parent;guard(m,identity,git,"inner_tpe")
        key=(m["model"],m["regime"])
        if (key not in expected or key in seen or m["mask"]!=maskreport["regimes"][key[1]] or
            m["mask_manifest_sha256"]!=mdigest or m["data_partitions"]!=["train"] or
            m["new_outer_validation_predictions"] is not False or m["tuning_seed"]!=42 or
            not m["complete"] or m["failed_trials"] or m["expected_trials"]!=12 or m["observed_trials"]!=12):
            raise ValueError(f"Invalid/incomplete study: {key}")
        verify_inventory(root,"run_manifest.json",m)
        if read_json(root/"fold_evidence.json")!=fold_evidence(train,folds):raise ValueError("Tuning folds mismatch.")
        ledger=read_json(root/"trials.json");best=check_trials(ledger)
        if best!=read_json(root/"best.json"):raise ValueError("Tuning selection changed.")
        # Equal software and device type; RTX GPU index may differ.
        for tr in ledger:
            for f in tr["folds"]:
                g=f["runtime"]
                ri=(m["device"],g["device"],g["torch_version"],g["torch_cuda_build"],g["gpu_name"],m["optuna_version"])
                if runtime is None:runtime=ri
                if runtime!=ri:raise ValueError("Mixed tuning hardware/software profiles.")
        meta=read_json(root/"fold_features.json")
        if len(meta)!=4 or [r["fold"] for r in meta]!=list(range(4)):raise ValueError("Feature fold metadata incomplete.")
        for r,(a,b) in zip(meta,folds):
            check_feature_meta(r,key[0],sliced(train,a),sliced(train,b),m["mask"],42)
        winners[key[0]][key[1]]=best
        seen.add(key)
        provenance.append({"model":key[0],"regime":key[1],"path":root.name,
            "manifest_sha256":sha256_file(p),"device":m["device"],"gpu":m["cuda_visible_devices"]})
    if seen!=expected:raise ValueError(f"Missing completed studies: {sorted(expected-seen)}")
    return {"regimes":maskreport["regimes"],"selected_mask":maskreport["selected_mask"],
            "mask_manifest_sha256":mdigest,"winners":winners,"study_provenance":provenance,
            "expected_studies":len(expected),"inner_graph_fits":len(expected)*48,
            "expected_validation_fits":len(expected)*2*3,"tuning_runtime_profile":list(runtime),
            "note":"Training-fold selection only; separately fit validation variants after freezing."}


def freeze(a):
    git=fresh(a);_,_,parts,_,_,folds,identity=context(a.dataset);train=parts["train"]
    report,mdigest=read_mask(a.mask_root,identity,git,train,folds)
    selection=derive_selection(a.tuning_root,report,mdigest,identity,git,train,folds)
    with staged_directory(a.output_dir) as out:
        write_json(out/"selection.json",selection);ensure_current(a,git,identity)
        write_json(out/"run_manifest.json",manifest(out,identity,git,"frozen_training_selection",
            complete=True,data_partitions=["train"],new_outer_validation_predictions=False))
    print(json.dumps({k:selection[k] for k in ("regimes","expected_studies","inner_graph_fits","expected_validation_fits")},indent=2))


def read_selection(a,identity,git,train,folds):
    root=Path(a.selection);m=read_json(root/"run_manifest.json");guard(m,identity,git,"frozen_training_selection")
    verify_inventory(root,"run_manifest.json",m)
    if not m["complete"] or m["data_partitions"]!=["train"] or m["new_outer_validation_predictions"] is not False:
        raise ValueError("Invalid selection scope.")
    report,mdigest=read_mask(a.mask_root,identity,git,train,folds)
    choices=derive_selection(a.tuning_root,report,mdigest,identity,git,train,folds)
    if choices!=read_json(root/"selection.json"):raise ValueError("Frozen selection differs from verified trials.")
    return choices,sha256_file(root/"run_manifest.json")


def train_stage(a):
    git=fresh(a);_,base,parts,edges,bus_ids,folds,identity=context(a.dataset)
    tr,va=parts["train"],parts["validation"]
    choices,digest=read_selection(a,identity,git,tr,folds)
    cases=variants(choices)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    from src.phase3_graph import fit_graph_representation
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable.")
    cache={};results=[];rows=[];storms=[];failures=[];start=perf_counter()
    with staged_directory(a.output_dir) as out:
        for name,case in cases.items():
            print(f"Fit {name} seed={a.seed}",flush=True)
            try:
                key=(case["model"],case["regime"])
                if key not in cache:cache[key]=feature_pair(key[0],tr,va,case["mask"],a.seed,a.threads,True)
                x,v,meta=cache[key]
                fit=fit_graph_representation(name,tr,va,x,v,edges,graph_config(base,case["params"]),a.seed,a.threads,a.device)
                metrics,pred,ps=score_outputs(name,fit,va,bus_ids)
                folder=out/"models"/name;folder.mkdir(parents=True)
                torch.save({**fit["artifact"],"phase5d_case":case,"feature_transform":meta},folder/"model.pt")
                metrics.update(seed=a.seed,dataset_id=identity["dataset_id"],partition="validation",
                    graph_runtime=fit["graph_runtime"],input_channels=x.shape[-1],case=case,feature_transform=meta)
                write_json(folder/"validation_metrics.json",metrics);pred.to_csv(folder/"validation_predictions.csv",index=False)
                pd.DataFrame(fit["history"]).to_csv(folder/"training_history.csv",index=False)
                results.append(metrics)
                for policy in ("default","validation_selected"):
                    rows.append({"model":name,"seed":a.seed,"policy":policy,**metrics[policy]})
                storms.extend({"seed":a.seed,**r} for r in ps)
                print(f"  AP={metrics['default']['AveragePrecision']:.6f}",flush=True)
            except (ValueError,RuntimeError,FloatingPointError) as exc:
                failures.append({"model":name,"seed":a.seed,"error":f"{type(exc).__name__}: {exc}"})
                print(failures[-1],file=sys.stderr,flush=True)
                if a.device=="cuda":torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(out/"validation_metrics.csv",index=False)
        pd.DataFrame(storms).to_csv(out/"validation_storm_metrics.csv",index=False)
        write_json(out/"selection.json",choices)
        ensure_current(a,git,identity)
        if read_selection(a,identity,git,tr,folds)[1]!=digest:raise RuntimeError("Selection changed.")
        complete=len(results)==len(cases) and not failures
        write_json(out/"run_manifest.json",manifest(out,identity,git,"validation_refit",
            seed=a.seed,device=a.device,selection_manifest_sha256=digest,models=list(cases),results=results,failures=failures,
            complete=complete,model_fit_partitions=["train"],model_selection_partitions=["validation"],
            model_prediction_partitions=["validation"],elapsed_seconds=perf_counter()-start))
    print(f"Run: {a.output_dir} | {len(results)}/{len(cases)} complete")
    return complete


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    for stage in ("mask","tune","freeze","train"):
        s=sub.add_parser(stage);s.add_argument("--dataset",type=Path,default=DATASET)
        s.add_argument("--output-dir",type=Path,required=True);s.add_argument("--threads",type=int,default=2)
        if stage!="mask":s.add_argument("--mask-root",type=Path,required=True)
        if stage in ("freeze","train"):s.add_argument("--tuning-root",type=Path,required=True)
        if stage in ("tune","train"):s.add_argument("--device",choices=["cpu","cuda"],required=True)
        if stage=="tune":
            s.add_argument("--model",choices=MODELS,required=True);s.add_argument("--regime",choices=["all","selected"],required=True)
        if stage=="train":
            s.add_argument("--selection",type=Path,required=True);s.add_argument("--seed",type=int,choices=SEEDS,required=True)
    a=p.parse_args()
    if a.threads<1:p.error("Positive threads required.")
    try:
        if a.command=="mask":mask_stage(a)
        elif a.command=="freeze":freeze(a)
        elif a.command=="tune":return 0 if tune_stage(a) else 2
        elif a.command=="train":return 0 if train_stage(a) else 2
        return 0
    except (ValueError,RuntimeError,OSError,KeyError,ImportError,TypeError,AttributeError,AssertionError) as e:
        print(f"Phase 5D failed: {e}",file=sys.stderr);return 1


if __name__=="__main__":raise SystemExit(main())
