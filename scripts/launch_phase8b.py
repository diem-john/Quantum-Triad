"""Launch one frozen-noise seed per workstation GPU, with immutable logs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from scripts.run_phase8b import DATASET,BASE,context,require_pilot
from scripts.run_phase4_quantum import clean_commit
from src.phase8b_noise import SEEDS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET)
    p.add_argument("--phase5c",type=Path,default=BASE)
    p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--gpus",nargs=3,default=["0","1","2"])
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.output_root.exists():p.error("Refusing to overwrite sweep root.")
    if len(set(a.gpus))!=3 or a.threads<1:p.error("Three distinct GPUs and positive threads required.")
    _,_,_,identity,_,_,_=context(a.dataset)
    require_pilot(a.pilot,identity,clean_commit())
    a.output_root.mkdir(parents=True,exist_ok=False)
    logs=a.output_root/"logs";logs.mkdir()
    workers=[]
    try:
        for gpu,seed in zip(a.gpus,SEEDS):
            env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":str(a.threads),
                 "OPENBLAS_NUM_THREADS":str(a.threads),"MKL_NUM_THREADS":str(a.threads)}
            cmd=[sys.executable,"-m","scripts.run_phase8b","sweep","--dataset",str(a.dataset),
                 "--phase5c",str(a.phase5c),"--pilot",str(a.pilot),"--seed",str(seed),"--device","cuda",
                 "--threads",str(a.threads),"--output-dir",str(a.output_root/f"s{seed}")]
            with (logs/f"s{seed}.log").open("x") as log:
                proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            workers.append((seed,proc));print(f"seed {seed} GPU {gpu}: PID {proc.pid}",flush=True)
        status={seed:proc.wait() for seed,proc in workers}
    except BaseException:
        for _,proc in workers:
            if proc.poll() is None:proc.terminate()
        for _,proc in workers:proc.wait()
        raise
    print(f"Workers: {status}; logs: {logs}",flush=True)
    return 0 if all(x==0 for x in status.values()) else 1
if __name__=="__main__":raise SystemExit(main())
