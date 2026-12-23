"""Run the three independent fixed seeds in the CUDA-Q environment with logs."""
import argparse, os, subprocess, sys, tarfile, time
from pathlib import Path
from tqdm import tqdm

def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--phase15",type=Path,required=True)
    p.add_argument("--gpus",nargs=3,default=["0","1","2"])
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output-root",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if len(set(a.gpus))!=3:p.error("Use three distinct GPUs")
    root=a.output_root
    if root.exists() and not a.resume:p.error("Output exists; use --resume or new output root")
    logs=root/"logs";logs.mkdir(parents=True,exist_ok=True)
    runs=root/"runs";runs.mkdir(exist_ok=True);statuses={}
    stamp=time.time_ns()
    # Require each visible physical GPU to pass the actual native readout and CTQW preflight.
    cmd=[sys.executable,"-m","scripts.run_phase16"]
    children={}
    try:
        for gpu,seed in zip(a.gpus,(42,43,44)):
            dest=runs/f"s{seed}"
            if dest.exists():
                if not (dest/"run_manifest.json").is_file():p.error(f"Incomplete existing seed {seed}; preserve and choose new root")
                statuses[seed]=0;continue
            env={**os.environ,"CUDA_VISIBLE_DEVICES":gpu,"PYTHONUNBUFFERED":"1"}
            logfile=logs/f"s{seed}-{stamp}.log"
            fp=logfile.open("x")
            proc=subprocess.Popen(cmd+["run","--dataset",str(a.dataset),"--phase15",str(a.phase15),
                 "--seed",str(seed),"--threads",str(a.threads),"--output-dir",str(dest)],env=env,stdout=fp,stderr=subprocess.STDOUT)
            children[seed]=(proc,fp,logfile)
            print(f"Seed {seed} GPU {gpu} PID {proc.pid}; log {logfile}",flush=True)
        with tqdm(total=3,initial=len(statuses),desc="Phase 16 GPU workers",unit="seed") as bar:
            while children:
                for seed,(proc,fp,log) in list(children.items()):
                    status=proc.poll()
                    if status is not None:
                        fp.close();statuses[seed]=status;del children[seed];bar.update(1)
                        tqdm.write(f"Seed {seed}: exit {status} ({log})")
                states=[]
                for seed,(_,_,log) in children.items():
                    with log.open("rb") as f:
                        f.seek(max(0,log.stat().st_size-2048));tail=f.read().decode(errors="replace")
                    lines=[x.strip() for x in tail.replace("\r","\n").split("\n") if x.strip()]
                    states.append(f"{seed}: {lines[-1][:130] if lines else 'starting'}")
                bar.set_postfix_str(" | ".join(states),refresh=True)
                if children:time.sleep(2)
    except BaseException:
        for proc,fp,_ in children.values():
            proc.terminate();proc.wait();fp.close()
        raise
    if any(statuses.get(seed)!=0 for seed in (42,43,44)):
        print(f"Workers {statuses}; preserve logs; correct failure and --resume",file=sys.stderr);return 1
    out=root/"summary"
    if not out.exists():
        if subprocess.run(cmd+["summary","--runs-root",str(runs),"--output-dir",str(out)]).returncode:return 1
    archive=root/"phase16-review-v1.tar.gz"
    if not archive.exists():
        tmp=root/f".archive-{stamp}.tar.gz"
        with tarfile.open(tmp,"w:gz") as t:
            t.add(out,arcname="summary");t.add(runs,arcname="runs");t.add(logs,arcname="logs")
        tmp.rename(archive)
    print(f"Phase16 complete; upload {archive}")
    return 0

if __name__=="__main__":raise SystemExit(main())
