"""Attach a read-only tqdm monitor to an existing progress log or JSON state directory."""
import argparse,time
from pathlib import Path
from src.progress import LiveProgress,phase11b_state,read_state

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase11b-root",type=Path,help="Existing Phase 11B runs directory")
    p.add_argument("--state-dir",type=Path,help="Directory containing NAME.json progress states")
    p.add_argument("--workers",nargs="+",help="NAME:TOTAL for each future generic worker")
    p.add_argument("--unit",default="fit");p.add_argument("--once",action="store_true")
    a=p.parse_args()
    if bool(a.phase11b_root)==bool(a.state_dir):p.error("Specify exactly one source")
    if a.phase11b_root:
        if not (a.phase11b_root/"logs").is_dir():p.error("Run log directory does not exist")
        totals={f"f{i}":156 for i in range(4)}
        get=lambda:{f"f{i}":phase11b_state(a.phase11b_root/"logs"/f"f{i}.log",i) for i in range(4)}
    else:
        if not a.workers:p.error("Specify --workers NAME:TOTAL ...")
        try:
            totals={k:int(v) for k,v in (s.rsplit(":",1) for s in a.workers)}
            if len(totals)!=len(a.workers) or any(v<1 or not k or Path(k).name!=k for k,v in totals.items()):raise ValueError
        except ValueError:p.error("Invalid workers roster")
        get=lambda:{k:read_state(a.state_dir/f"{k}.json",v) for k,v in totals.items()}
    try:
        with LiveProgress(totals,"Experiment",a.unit) as live:
            while True:
                states=get();live.refresh(states)
                if a.once or all(s.done==s.total for s in states.values()) or any(s.stage=="failed" for s in states.values()):break
                time.sleep(1)
            live.message("Observed counts: "+", ".join(f"{k}={s.done}/{s.total}" for k,s in states.items()))
        return 1 if any(s.stage=="failed" for s in states.values()) else 0
    except KeyboardInterrupt:return 130
if __name__=="__main__":raise SystemExit(main())
