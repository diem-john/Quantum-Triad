"""One command: audit, three-GPU fold training, consolidate, verify, archive."""
from __future__ import annotations
import argparse,os,subprocess,sys,tarfile,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from scripts.run_phase15 import DATASET
from src.phase15_analysis import EPOCHS_PER_FOLD
from src.progress import LiveProgress,read_state,ProgressState

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--dataset",type=Path,default=DATASET)
    for phase in ("phase10","phase11a","phase11b","phase11c","phase11d","phase12","phase13","phase14"):p.add_argument("--"+phase,type=Path,required=True)
    p.add_argument("--output-root",type=Path,required=True);p.add_argument("--gpus",nargs=3,default=["0","1","2"])
    p.add_argument("--threads",type=int,default=2);p.add_argument("--no-progress",action="store_true");p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.output_root.exists() and not a.resume:p.error("Output exists; use --resume to retain complete folds")
    if len(set(a.gpus))!=3 or a.threads<1:p.error("Require three distinct GPUs and positive threads")
    cmd=[sys.executable,"-m","scripts.run_phase15"]
    opts=["--dataset",str(a.dataset),"--threads",str(a.threads)]
    for phase in ("phase10","phase11a","phase11b","phase11c","phase11d","phase12","phase13","phase14"):opts.extend(["--"+phase,str(getattr(a,phase))])
    if a.no_progress:opts.append("--no-progress")
    cpu={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":str(a.threads),"OPENBLAS_NUM_THREADS":str(a.threads),"MKL_NUM_THREADS":str(a.threads)}
    if subprocess.run(cmd+["audit"]+opts,env=cpu).returncode:return 1
    root=a.output_root;runs=root/"runs";logs=runs/"logs";progress=runs/"progress";summary=root/"summary"
    for q in (logs,progress):q.mkdir(parents=True,exist_ok=True)
    # Complete fold artifacts are immutable; their inventories are verified
    # before aggregation. Missing folds can be retried without deleting others.
    complete={f for f in range(4) if (runs/f"fold{f}"/"run_manifest.json").is_file()}
    pending=[f for f in range(4) if f not in complete]
    if any((runs/f"fold{f}").exists() for f in pending):p.error("Incomplete output directory exists; preserve it and use a fresh root")
    stamp=time.time_ns();paths={f:progress/f"f{f}-{stamp}.json" for f in pending}
    totals={f"f{i}":EPOCHS_PER_FOLD for i in range(4)}
    with LiveProgress(totals,"Phase 15 training",unit="epoch",enabled=not a.no_progress,per_worker=True) as live:
        def worker(gpu,f):
            env={**cpu,"CUDA_VISIBLE_DEVICES":gpu}
            with (logs/f"f{f}-{stamp}.log").open("x") as fp:
                proc=subprocess.Popen(cmd+["fold"]+opts+["--fold",str(f),"--device","cuda","--output-dir",str(runs/f"fold{f}"),
                    "--progress-file",str(paths[f])],env=env,stdout=fp,stderr=subprocess.STDOUT)
                live.message(f"Fold {f} / GPU {gpu} PID {proc.pid}")
                return proc.wait()
        statuses={f:0 for f in complete}
        def refresh():
            states={}
            for f in range(4):
                if f in complete:s=ProgressState(EPOCHS_PER_FOLD,EPOCHS_PER_FOLD,"retained")
                else:s=read_state(paths[f],EPOCHS_PER_FOLD)
                if f in statuses:s=ProgressState(s.done,s.total,f"exit {statuses[f]}")
                states[f"f{f}"]=s
            live.refresh(states)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs={}
            for gpu in a.gpus:
                if pending:
                    f=pending.pop(0);jobs[pool.submit(worker,gpu,f)]=(gpu,f)
            refresh()
            while jobs:
                finished,_=wait(tuple(jobs),timeout=1,return_when=FIRST_COMPLETED)
                for job in finished:
                    gpu,f=jobs.pop(job);statuses[f]=job.result();live.message(f"Fold {f} exit {statuses[f]}")
                    if statuses[f]==0 and pending:
                        j=pending.pop(0);jobs[pool.submit(worker,gpu,j)]=(gpu,j)
                refresh()
        if len(statuses)!=4 or any(statuses.values()) or live.done!=sum(totals.values()):
            live.message(f"Failed/incomplete folds: {statuses}; inspect {logs}; use --resume after correction.")
            return 1
    if not summary.exists():
        if subprocess.run(cmd+["summarize"]+opts+["--runs-root",str(runs),"--output-dir",str(summary)],env=cpu).returncode:return 1
    if subprocess.run(cmd+["verify"]+opts+["--runs-root",str(runs),"--run",str(summary)],env=cpu).returncode:return 1
    archive=root/"phase15-review-v1.tar.gz"
    if archive.exists():
        print(f"Existing archive retained: {archive}");return 0
    tmp=root/f".archive-{stamp}.tar.gz"
    try:
        with tarfile.open(tmp,"w:gz") as t:
            t.add(summary,arcname="summary");t.add(runs,arcname="runs")
        tmp.rename(archive)
    finally:
        if tmp.exists():tmp.unlink()
    print(f"Phase 15 complete; upload {archive}. Independent confirmation requires new storms.")
    return 0
if __name__=="__main__":raise SystemExit(main())
