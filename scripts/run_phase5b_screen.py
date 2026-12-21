"""Fixed Phase 5B candidate screen and original Phase 5A lineage verification."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import context,clean_commit,read_json,inventory,verify_inventory,versions
from scripts.run_phase5a_diagnostics import verify_gate as verify_gate5a
from src.phase2_data import FEATURE_NAMES,sha256_file
from src.phase5_diagnostics import group_folds
from src.phase5b_screen import validate_config,run_screen

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/"configs/approved_phase5b.json"
CONFIG=ROOT/"configs/phase5b.screen.json"
REPORTS=ROOT/"docs/validation/phase5a/workstation-diagnostics-v1"


def verified_context(dataset,report_root=REPORTS):
    qcfg,_,parts,_,_,identity=context(dataset);train=parts["train"]
    diag_cfg,diag_id=verify_gate5a(identity)
    cfg=validate_config(read_json(CONFIG));gate=read_json(GATE)
    if (gate["gate"]!="5B" or gate["status"]!="approved" or gate["dataset_id"]!=identity["dataset_id"] or cfg["seeds"]!=diag_cfg["seeds"]):
        raise ValueError("Explicit Gate 5B approval required.")
    report_root=Path(report_root);m=read_json(report_root/"run_manifest.json")
    if (sha256_file(report_root/"run_manifest.json")!=gate["phase5a_manifest_sha256"] or m["identity"]!={**identity,**diag_id} or
        m["phase"]!="5A" or m["data_partitions_for_diagnostics"]!=["train"] or m["new_outer_validation_predictions"] or m["calibration_test_danas_predictions"]):
        raise ValueError("Phase 5A verified report identity differs from the approved review.")
    verify_inventory(report_root,"run_manifest.json",m)
    r=read_json(report_root/"summary.json")
    if r["phase4_completed_model_seed_runs"]!=15 or not all(x["passed"] for x in r["cache_parity"]) or len(r["cache_parity"])!=3:
        raise ValueError("Phase 5A cache verification incomplete.")
    folds=group_folds(train,diag_cfg);ref=read_json(report_root/"grouped_folds.json")
    if sorted(x["seed"] for x in ref)!=cfg["seeds"]:raise ValueError("Phase 5A seed inventory differs.")
    for item in ref:
        if len(item["folds"])!=len(folds):raise ValueError("Original fold count differs.")
        for k,(a,b) in enumerate(folds):
            e=item["folds"][k]
            if (e["fold"]!=k or e["assessment_storm_ids"]!=sorted(set(map(str,train.storm_id[b]))) or e["storm_overlap"] or
                e["assessment_labels"]!=train.y[b].size or e["assessment_positive"]!=int(train.y[b].sum()) or
                e["train_labels"]!=train.y[a].size or e["train_positive"]!=int(train.y[a].sum())):
                raise ValueError("Original Phase 5A fold assignment/support differs.")
    identity={**identity,**diag_id,"phase5a_manifest_sha256":gate["phase5a_manifest_sha256"],
              "gate5b_sha256":sha256_file(GATE),"phase5b_config_sha256":sha256_file(CONFIG)}
    return train,folds,cfg,diag_cfg,identity


def run(args):
    if args.threads<1:raise ValueError("Threads must be positive.")
    git=clean_commit()
    if args.output_dir.exists():raise FileExistsError(f"Refusing to overwrite screen: {args.output_dir}")
    train,folds,cfg,diag_cfg,identity=verified_context(args.dataset,args.phase5a_reports)
    start=perf_counter()
    s=run_screen(train,folds,cfg,diag_cfg,args.threads,lambda stage,seed,fold,n,nfail:
        print(f"{stage} | seed {seed} | fold {fold+1}/4 | {n} candidate fits | failed so far {nfail}",flush=True))
    frame=pd.DataFrame(s["rows"])
    failures=int((frame.status!="ok").sum())
    complete=(s["initial_count"]==62 and s["refinement_count"]==8 and len(frame)==840 and failures==0 and not s["screen_errors"])
    # Pair the best candidates of each family across identical seeds and folds.
    paired=[]
    for family in ("a","b"):
        names=(family+"_quantum",family+"_control")
        if all(k in s["shortlist"] for k in names):
            p=frame.pivot(index=["seed","fold"],columns="candidate_id",values="AP")
            q,c=[s["shortlist"][k]["id"] for k in names]
            d=(p[q]-p[c]).groupby("seed").mean()
            paired.append({"quantum_candidate":q,"control_candidate":c,"mean_AP_delta":float(d.mean()),"seed_sd_AP_delta":float(d.std(ddof=1))})
    winners={k:next(r for r in s["ranking"] if r["id"]==v["id"]) for k,v in s["shortlist"].items()}
    summary={"phase":"5B","stage":"training_fold_ideal_screen","dataset_id":identity["dataset_id"],
             "scope":"Original Phase 5A training folds only; AP primary. No new outer-validation or held-out predictions.",
             "data_partitions_for_screen":["train"],"new_outer_validation_predictions":False,
             "calibration_test_danas_predictions":False,"noise":"none","simulator":"independent_exact_numpy",
             "initial_candidates":s["initial_count"],"refinement_candidates":s["refinement_count"],
             "expected_fits":840,"observed_fits":len(frame),"failed_fits":failures,"screen_errors":s["screen_errors"],
             "screen_complete":complete,"shortlist_requires_backend_parity":True,"winning_candidates":winners,
             "paired_best_family_AP_deltas":paired,"ranked_candidates":s["ranking"],"elapsed_seconds":perf_counter()-start,
             "note":"Adaptive screening statistics on training folds are selection estimates, not final performance or independent confidence intervals. Zero-layer A and zero-ZZ B have exact classical cosine/product-kernel forms. No quantum advantage or speedup claimed."}
    with staged_directory(args.output_dir) as out:
        frame.to_csv(out/"trial_metrics.csv",index=False)
        pd.DataFrame(s["ranking"]).to_csv(out/"ranked_candidates.csv",index=False)
        pd.DataFrame(s["reconstruction"]).to_csv(out/"shortlist_reconstruction.csv",index=False)
        pd.DataFrame(s["geometry"]).to_csv(out/"shortlist_geometry.csv",index=False)
        pd.DataFrame(paired).to_csv(out/"paired_best_family_AP_deltas.csv",index=False)
        write_json(out/"candidate_inventory.json",s["candidates"])
        write_json(out/"shortlist.json",s["shortlist"])
        write_json(out/"fold_landmark_evidence.json",s["fold_evidence"])
        write_json(out/"screen_config.json",cfg)
        write_json(out/"summary.json",summary)
        if clean_commit()!=git or verified_context(args.dataset,args.phase5a_reports)[-1]!=identity:raise RuntimeError("Code or input identity changed.")
        manifest={"phase":"5B","stage":"training_fold_ideal_screen","identity":identity,"git":git,"packages":versions(),
                  "created_utc":datetime.now(timezone.utc).isoformat(),"screen_complete":complete,
                  "data_partitions_for_screen":["train"],"new_outer_validation_predictions":False,
                  "calibration_test_danas_predictions":False,"file_sha256":inventory(out,"run_manifest.json")}
        write_json(out/"run_manifest.json",manifest)
    print(json.dumps({k:summary[k] for k in ("dataset_id","expected_fits","observed_fits","failed_fits","screen_complete","winning_candidates","paired_best_family_AP_deltas")},indent=2))
    print(f"Screen artifacts: {args.output_dir}")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("artifacts/phase2/candidate-v3"))
    p.add_argument("--phase5a-reports",type=Path,default=REPORTS)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    try:return 0 if run(a)["screen_complete"] else 2
    except (ValueError,RuntimeError,OSError,KeyError,ImportError) as exc:
        print(f"Phase 5B failed: {exc}",file=sys.stderr);return 1


if __name__=="__main__":raise SystemExit(main())
