"""Launch independent matched development folds, one seed per RTX GPU."""
import argparse,os,subprocess,sys
from pathlib import Path
from scripts.run_phase11a import DATASET
from src.phase11_kernel import SEEDS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET)
    p.add_argument("--phase10",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--gpus",nargs=3,default=["0","1","2"]);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.output_root.exists():p.error("Refusing to overwrite run root")
    if len(set(a.gpus))!=3 or a.threads<1:p.error("Three distinct GPUs and positive threads required")
    cmd=[sys.executable,"-m","scripts.run_phase11a"]
    opts=["--dataset",str(a.dataset),"--phase10",str(a.phase10),"--threads",str(a.threads)]
    if subprocess.run(cmd+["audit"]+opts,env={**os.environ,"CUDA_VISIBLE_DEVICES":""}).returncode:return 1
    a.output_root.mkdir(parents=True,exist_ok=False);logs=a.output_root/"logs";logs.mkdir()
    runners=[]
    try:
        for seed,gpu in zip(SEEDS,a.gpus):
            env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":str(a.threads),
                 "OPENBLAS_NUM_THREADS":str(a.threads),"MKL_NUM_THREADS":str(a.threads)}
            with (logs/f"s{seed}.log").open("x") as fp:
                proc=subprocess.Popen(cmd+["train"]+opts+["--cache",str(a.cache),"--seed",str(seed),
                     "--device","cuda","--output-dir",str(a.output_root/f"s{seed}")],env=env,stdout=fp,stderr=subprocess.STDOUT)
            runners.append((seed,proc));print(f"seed {seed} GPU {gpu}: PID {proc.pid}",flush=True)
        statuses={seed:proc.wait() for seed,proc in runners}
    except BaseException:
        for _,proc in runners:
            if proc.poll() is None:proc.terminate()
        for _,proc in runners:proc.wait()
        raise
    print(f"Workers: {statuses}; logs: {logs}",flush=True)
    return 0 if all(v==0 for v in statuses.values()) else 1

if __name__=="__main__":raise SystemExit(main())
