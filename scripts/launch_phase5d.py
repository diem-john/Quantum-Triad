"""Run independent registered 5D jobs across physical GPUs, preserving old logs."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from src.phase5d_optimization import MODELS,SEEDS
from scripts.run_phase5d import DATASET


def launch(a):
    root=a.root;mask=root/"mask-v1";tuning=root/"tuning";selection=root/"selection-v1"
    jobs=[]
    common=["--dataset",str(a.dataset),"--mask-root",str(mask),"--device","cuda","--threads",str(a.threads)]
    if a.stage=="tune":
        report=json.loads((mask/"mask_report.json").read_text())
        for regime in report["regimes"]:
            for model in MODELS:
                name=f"{model}__{regime}";out=tuning/name
                jobs.append((name,out,["tune",*common,"--model",model,"--regime",regime,"--output-dir",str(out)],
                             {"model":model,"regime":regime,"stage":"inner_tpe"}))
    else:
        report=json.loads((selection/"selection.json").read_text())
        for seed in SEEDS:
            name=f"s{seed}";out=root/"runs"/name
            jobs.append((name,out,["train",*common,"--tuning-root",str(tuning),"--selection",str(selection),
                                   "--seed",str(seed),"--output-dir",str(out)],{"seed":seed,"stage":"validation_refit"}))
    pending=[]
    # Existing successful outputs are never overwritten; downstream freeze
    # or summary independently verifies every full manifest and artifact.
    for job in jobs:
        name,out,_,expected=job
        if out.exists():
            m=json.loads((out/"run_manifest.json").read_text())
            if not m.get("complete") or any(m.get(k)!=v for k,v in expected.items()):
                raise ValueError(f"Existing incomplete/incompatible run {out}. Preserve and request review.")
            print(f"Skip already completed {out} (downstream verification required)",flush=True)
        else:pending.append(job)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    logs=root/"logs";logs.mkdir(parents=True,exist_ok=True)
    buckets=[[] for _ in a.gpus]
    for i,job in enumerate(pending):buckets[i%len(buckets)].append(job)
    def worker(gpu,queue):
        outcomes=[]
        for name,out,cmd,_ in queue:
            log=logs/f"{a.stage}-{name}-{stamp}.log"
            print(f"GPU {gpu}: {name} -> {log}",flush=True)
            with log.open("x") as f:
                code=subprocess.run([sys.executable,"-m","scripts.run_phase5d",*cmd],
                                    env={**os.environ,"CUDA_VISIBLE_DEVICES":str(gpu)},
                                    stdout=f,stderr=subprocess.STDOUT).returncode
            outcomes.append(code)
            print(f"GPU {gpu}: {name} exit={code}",flush=True)
            if code:break
        return outcomes
    with ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures=[pool.submit(worker,gpu,q) for gpu,q in zip(a.gpus,buckets)]
        codes=[code for f in futures for code in f.result()]
    success=len(codes)==len(pending) and all(code==0 for code in codes)
    print(f"Completed new jobs: {sum(code==0 for code in codes)}/{len(pending)}; prior completed: {len(jobs)-len(pending)}")
    return success


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["tune","train"],required=True);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--gpus",type=int,nargs="+",default=[0,1,2]);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--dataset",type=Path,default=DATASET);a=p.parse_args()
    if a.threads<1 or any(g<0 for g in a.gpus) or len(set(a.gpus))!=len(a.gpus):p.error("Invalid unique physical GPU list or threads.")
    try:return 0 if launch(a) else 2
    except (ValueError,OSError,KeyError,RuntimeError) as e:print(f"Phase 5D launcher failed: {e}",file=sys.stderr);return 1

if __name__=="__main__":raise SystemExit(main())
