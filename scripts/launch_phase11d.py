"""Three GPU epoch progress and estimated time remaining; four frozen outer folds."""
import argparse,os,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from scripts.run_phase11d import DATASET
from src.phase11d_analysis import EPOCHS_PER_FOLD
from src.progress import LiveProgress,read_state,ProgressState

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=DATASET);p.add_argument("--phase10",type=Path,required=True)
    p.add_argument("--phase11a",type=Path,required=True);p.add_argument("--phase11b",type=Path,required=True)
    p.add_argument("--phase11c",type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True);p.add_argument("--gpus",nargs=3,default=["0","1","2"])
    p.add_argument("--threads",type=int,default=2);p.add_argument("--no-progress",action="store_true")
    a=p.parse_args()
    if a.output_root.exists():p.error("Refusing to overwrite root")
    if len(set(a.gpus))!=3 or a.threads<1:p.error("Require three distinct GPUs and positive thread count")
    cmd=[sys.executable,"-m","scripts.run_phase11d"]
    opts=["--dataset",str(a.dataset),"--phase10",str(a.phase10),"--phase11a",str(a.phase11a),"--phase11b",str(a.phase11b),"--phase11c",str(a.phase11c),"--threads",str(a.threads)]
    if subprocess.run(cmd+["audit"]+opts,env={**os.environ,"CUDA_VISIBLE_DEVICES":""}).returncode:return 1
    totals={f"f{i}":EPOCHS_PER_FOLD for i in range(4)}
    with LiveProgress(totals,"Phase 11D",unit="epoch",enabled=not a.no_progress,per_worker=True) as live:
        a.output_root.mkdir(parents=True,exist_ok=False);logs=a.output_root/"logs";logs.mkdir();progress=a.output_root/"progress";progress.mkdir()
        def worker(gpu,fold):
            env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"OMP_NUM_THREADS":str(a.threads),
                 "OPENBLAS_NUM_THREADS":str(a.threads),"MKL_NUM_THREADS":str(a.threads)}
            with (logs/f"f{fold}.log").open("x") as fp:
                proc=subprocess.Popen(cmd+["fold"]+opts+["--fold",str(fold),"--device","cuda",
                    "--output-dir",str(a.output_root/f"fold{fold}"),"--progress-file",str(progress/f"f{fold}.json")],
                    env=env,stdout=fp,stderr=subprocess.STDOUT)
                live.message(f"outer fold {fold} GPU {gpu}: PID {proc.pid}");code=proc.wait()
            live.message(f"outer fold {fold} GPU {gpu}: exit {code}")
            return code
        statuses={};fold3_started=False
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs={pool.submit(worker,gpu,f):(gpu,f) for f,gpu in enumerate(a.gpus)}
            while jobs:
                finished,_=wait(tuple(jobs),timeout=1,return_when=FIRST_COMPLETED)
                for job in finished:
                    gpu,f=jobs.pop(job);statuses[f]=job.result()
                    if f!=3 and not fold3_started and statuses[f]==0:
                        fold3_started=True;jobs[pool.submit(worker,gpu,3)]=(gpu,3)
                states={}
                for f in range(4):
                    k=f"f{f}";s=read_state(progress/f"{k}.json",totals[k])
                    if f in statuses:s=ProgressState(s.done,s.total,"exit 0" if statuses[f]==0 else f"exit {statuses[f]}")
                    states[k]=s
                live.refresh(states)
        live.message(f"Workers: {statuses}; logs: {logs}; progress: {progress}")
        return 0 if len(statuses)==4 and all(v==0 for v in statuses.values()) and live.done==sum(totals.values()) else 1

if __name__=="__main__":raise SystemExit(main())
