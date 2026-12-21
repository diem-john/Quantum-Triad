"""Launch a single immutable Phase 10 seed per RTX GPU after a full audit."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from src.phase9_conformal import SEEDS
from scripts.run_phase9 import DATASET


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET)
    p.add_argument("--phase8c",type=Path,required=True)
    p.add_argument("--phase9",type=Path,required=True)
    p.add_argument("--phase5d",type=Path,default=Path("artifacts/phase5d"))
    p.add_argument("--gpus",nargs=3,default=["0","1","2"])
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output-root",type=Path,required=True)
    a=p.parse_args()
    if a.output_root.exists():p.error("Refusing to overwrite run root")
    if len(set(a.gpus))!=3 or a.threads<1:p.error("Three distinct GPUs and positive threads required")
    cmd=[sys.executable,"-m","scripts.run_phase10"]
    opts=["--dataset",str(a.dataset),"--phase8c",str(a.phase8c),"--phase9",str(a.phase9),
          "--phase5d",str(a.phase5d),"--threads",str(a.threads)]
    if subprocess.run(cmd+["audit"]+opts,env={**os.environ,"CUDA_VISIBLE_DEVICES":""}).returncode:
        return 1
    a.output_root.mkdir(parents=True,exist_ok=False)
    logs=a.output_root/"logs";logs.mkdir()
    workers=[]
    try:
        for seed,gpu in zip(SEEDS,a.gpus):
            env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":str(a.threads),
                 "OPENBLAS_NUM_THREADS":str(a.threads),"MKL_NUM_THREADS":str(a.threads)}
            with (logs/f"s{seed}.log").open("x") as log:
                proc=subprocess.Popen(cmd+["infer"]+opts+["--seed",str(seed),"--device","cuda",
                    "--output-dir",str(a.output_root/f"s{seed}")],stdout=log,stderr=subprocess.STDOUT,env=env)
            workers.append((seed,proc));print(f"seed {seed} GPU {gpu}: PID {proc.pid}",flush=True)
        status={seed:proc.wait() for seed,proc in workers}
    except BaseException:
        for _,proc in workers:
            if proc.poll() is None:proc.terminate()
        for _,proc in workers:proc.wait()
        raise
    print(f"Workers: {status}; logs: {logs}",flush=True)
    return 0 if all(v==0 for v in status.values()) else 1


if __name__=="__main__":raise SystemExit(main())
