"""Three-GPU fold scheduler: each GPU has at most one fold worker at a time."""
import argparse,os,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from scripts.run_phase11b import DATASET

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET);p.add_argument("--phase10",type=Path,required=True)
    p.add_argument("--phase11a",type=Path,required=True);p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--gpus",nargs=3,default=["0","1","2"]);p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if a.output_root.exists():p.error("Refusing to overwrite root")
    if len(set(a.gpus))!=3 or a.threads<1:p.error("Require three distinct GPUs, positive threads")
    cmd=[sys.executable,"-m","scripts.run_phase11b"]
    opts=["--dataset",str(a.dataset),"--phase10",str(a.phase10),"--phase11a",str(a.phase11a),"--threads",str(a.threads)]
    if subprocess.run(cmd+["audit"]+opts,env={**os.environ,"CUDA_VISIBLE_DEVICES":""}).returncode:return 1
    a.output_root.mkdir(parents=True,exist_ok=False);logs=a.output_root/"logs";logs.mkdir()
    def worker(gpu,fold):
        env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":str(a.threads),
             "OPENBLAS_NUM_THREADS":str(a.threads),"MKL_NUM_THREADS":str(a.threads)}
        with (logs/f"f{fold}.log").open("x") as fp:
            proc=subprocess.Popen(cmd+["fold"]+opts+["--fold",str(fold),"--device","cuda","--output-dir",str(a.output_root/f"fold{fold}")],
                                 env=env,stdout=fp,stderr=subprocess.STDOUT)
            print(f"outer fold {fold} GPU {gpu}: PID {proc.pid}",flush=True)
            code=proc.wait()
        print(f"outer fold {fold} GPU {gpu}: exit {code}",flush=True)
        return code
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(worker,gpu,f):(gpu,f) for f,gpu in enumerate(a.gpus)}
        statuses={}
        for job in as_completed(list(jobs)):
            gpu,f=jobs[job];statuses[f]=job.result()
            # Start last fold on the first successful GPU; wait for other originals.
            if not any(fold==3 for _,fold in jobs.values()) and statuses[f]==0:
                jobs[pool.submit(worker,gpu,3)]=(gpu,3)
        for job,(_,f) in jobs.items():
            if f not in statuses:statuses[f]=job.result()
    print(f"Workers: {statuses}; logs: {logs}",flush=True)
    return 0 if len(statuses)==4 and all(v==0 for v in statuses.values()) else 1

if __name__=="__main__":raise SystemExit(main())
