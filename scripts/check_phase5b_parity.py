"""Verify the screened shortlist against independent circuit backends."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

import numpy as np

from scripts.prepare_phase2 import staged_directory,write_json
from scripts.run_phase4_quantum import clean_commit,read_json,verify_inventory,inventory,versions
from scripts.run_phase5b_screen import verified_context,REPORTS
from src.phase2_data import sha256_file
from src.phase4_features import rows_of
from src.phase5b_screen import candidate_id,select_banks,shortlist
from src.phase5b_parity import parity_candidate


def run(a):
    if a.output_dir.exists():raise FileExistsError(f"Refusing to overwrite parity run: {a.output_dir}")
    git=clean_commit();train,folds,cfg,_,identity=verified_context(a.dataset,a.phase5a_reports)
    root=a.screen_root;m=read_json(root/"run_manifest.json")
    if (m["phase"]!="5B" or m["identity"]!=identity or m["stage"]!="training_fold_ideal_screen" or
        not m["screen_complete"] or m["data_partitions_for_screen"]!=["train"] or
        m["new_outer_validation_predictions"] or m["calibration_test_danas_predictions"]):
        raise ValueError("Complete verified Phase 5B screen required.")
    verify_inventory(root,"run_manifest.json",m)
    s=read_json(root/"summary.json");chosen=read_json(root/"shortlist.json");candidates=read_json(root/"candidate_inventory.json")
    if not s["screen_complete"] or s["observed_fits"]!=840 or s["failed_fits"] or len(candidates)!=70 or read_json(root/"screen_config.json")!=cfg:
        raise ValueError("Incomplete candidate screen.")
    if any(x["id"]!=candidate_id(x) for x in candidates) or chosen!=shortlist(s["ranked_candidates"],candidates):
        raise ValueError("Shortlist does not match registered selection.")
    selected={c["id"]:c for c in chosen.values() if c["family"] in ("a_quantum","b_quantum")}
    original=rows_of(train.X_angle)
    row_indices=np.arange(len(original)).reshape(train.X_angle.shape[:-1])
    train_ids=row_indices[folds[0][0]].ravel()
    evidence=read_json(root/"fold_landmark_evidence.json")
    reports=[]
    for seed in cfg["seeds"]:
        rng=np.random.default_rng(seed+51000)
        sample_ids=rng.choice(train_ids,size=min(cfg["parity_rows"],len(train_ids)),replace=False)
        banks,_=select_banks(original,train_ids,seed,max(cfg["refined_landmarks"]))
        prior=next(x for x in evidence if x["seed"]==seed and x["fold"]==0)
        if prior["overlap"] or prior["bank_row_indices"]!={k:v.tolist() for k,v in banks.items()}:
            raise ValueError("Fold-0 landmark evidence differs.")
        for c in selected.values():
            ids=sample_ids
            if c["family"]=="b_quantum":ids=np.unique(np.concatenate([ids,banks[c["strategy"]][:c["landmarks"]]]))
            try:r=parity_candidate(c,original[ids],seed,cfg["parity_atol"],a.backend,a.target)
            except (ValueError,RuntimeError,ImportError,AttributeError,TypeError) as exc:
                r={"candidate_id":c["id"],"seed":seed,"backend":a.backend,"target":a.target,"passed":False,"error":f"{type(exc).__name__}: {exc}"}
            reports.append(r);print(json.dumps(r),flush=True)
    passed=bool(reports) and all(x["passed"] for x in reports)
    result={"phase":"5B","stage":"shortlist_ideal_parity","dataset_id":identity["dataset_id"],"backend":a.backend,
            "target":a.target,"screen_manifest_sha256":sha256_file(root/"run_manifest.json"),
            "selected_quantum_candidates":list(selected),"fold_for_parity":0,"reports":reports,"all_passed":passed,
            "new_outer_validation_predictions":False,"calibration_test_danas_predictions":False,
            "note":"Numerical circuit agreement on sampled training rows and fold-local landmarks, not predictive or speedup evidence."}
    with staged_directory(a.output_dir) as out:
        write_json(out/"parity_summary.json",result)
        if clean_commit()!=git or verified_context(a.dataset,a.phase5a_reports)[-1]!=identity:
            raise RuntimeError("Source/data changed during parity.")
        verify_inventory(root,"run_manifest.json",m)
        if sha256_file(root/"run_manifest.json")!=result["screen_manifest_sha256"]:raise RuntimeError("Screen manifest changed.")
        write_json(out/"run_manifest.json",{"phase":"5B","stage":"shortlist_ideal_parity","identity":identity,
            "git":git,"packages":versions(),"created_utc":datetime.now(timezone.utc).isoformat(),
            "cuda_visible_devices":os.getenv("CUDA_VISIBLE_DEVICES"),"all_passed":passed,
            "file_sha256":inventory(out,"run_manifest.json")})
    print(f"Parity report: {a.output_dir}")
    return passed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("artifacts/phase2/candidate-v3"))
    p.add_argument("--phase5a-reports",type=Path,default=REPORTS)
    p.add_argument("--screen-root",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--backend",choices=["pennylane","cudaq"],required=True)
    p.add_argument("--target",choices=["nvidia","qpp-cpu"])
    a=p.parse_args()
    if (a.backend=="cudaq")!=(a.target is not None):p.error("CUDA-Q requires an explicit target; PennyLane does not accept a target.")
    try:return 0 if run(a) else 2
    except (ValueError,RuntimeError,OSError,KeyError,ImportError) as e:
        print(f"Phase 5B parity failed: {e}",file=sys.stderr);return 1

if __name__=="__main__":raise SystemExit(main())
