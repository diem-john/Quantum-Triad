"""Reusable process-safe progress reporting for workstation runs.

Scientific workers keep their own logs. A single terminal owner displays
tqdm, so concurrent GPU jobs do not fight over terminal cursor positions.
Future workers may report epochs/batches through atomic JSON state files.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json,os,re,time
from tempfile import NamedTemporaryFile

@dataclass(frozen=True)
class ProgressState:
    done:int
    total:int
    stage:str=""
    def __post_init__(self):
        if self.total<1 or not 0<=self.done<=self.total:raise ValueError("Invalid progress count")

class ProgressReporter:
    """One owner per state path; update at completed atomic units, not estimates."""
    def __init__(self,path,total,stage="starting"):
        self.path=Path(path);self.state=ProgressState(0,total,stage)
        self.path.parent.mkdir(parents=True,exist_ok=True);self._write()
    def _write(self):
        payload={"done":self.state.done,"total":self.state.total,"stage":self.state.stage,"updated_unix":time.time()}
        tmp=None
        try:
            with NamedTemporaryFile(mode="w",dir=self.path.parent,prefix=".progress-",delete=False) as f:
                tmp=Path(f.name);json.dump(payload,f);f.flush()
            os.replace(tmp,self.path)
        finally:
            if tmp is not None and tmp.exists():tmp.unlink()
    def update(self,increment=1,stage=None):
        if increment<0:raise ValueError("Progress cannot go backward")
        self.state=ProgressState(self.state.done+increment,self.state.total,self.state.stage if stage is None else str(stage));self._write()
    def set_stage(self,stage):self.update(0,stage)

def read_state(path,total):
    p=Path(path)
    if not p.exists():return ProgressState(0,total,"waiting")
    d=json.loads(p.read_text())
    if d["total"]!=total:raise ValueError("Progress workload mismatch")
    return ProgressState(d["done"],d["total"],d["stage"])

TRIAL=re.compile(r"^outer (\d+) (\w+) trial (\d+)/(\d+) mean inner AP=")
REFIT=re.compile(r"^outer (\d+) (\w+) seed (\d+): frozen refit complete")
FAMILIES=("plain_attention","rbf_attention","separable_attention","quantum_kernel_attention")

def phase11b_state(path,fold):
    """Read only completed work from the existing Phase 11B worker log.
    48 tuning trials * 3 inner fits + 12 refits = 156. A trial increments
    by three once all its inner fits complete. No simulated work counting.
    """
    p=Path(path);total=156
    if not p.exists():return ProgressState(0,total,"queued")
    trials=set();refits=set();stage="starting"
    for line in p.read_text(errors="replace").splitlines():
        m=TRIAL.match(line)
        if m:
            f,model,j,n=m.groups()
            if int(f)==fold and model in FAMILIES and int(n)==12 and 1<=int(j)<=12:
                trials.add((model,int(j)));stage=f"tuning {model.split('_')[0]} {j}/{n}"
        m=REFIT.match(line)
        if m:
            f,model,seed=m.groups()
            if int(f)==fold and model in FAMILIES and int(seed) in (42,43,44):
                refits.add((model,int(seed)));stage=f"refit {model.split('_')[0]} s{seed}"
        if line.startswith("Phase 11B failed:"):stage="failed"
    done=3*len(trials)+len(refits)
    if done==total and stage!="failed":stage="fits done"
    return ProgressState(done,total,stage)

class LiveProgress:
    """One aggregate bar for multiple workers. ETA is throughput-based and approximate."""
    def __init__(self,totals,description="Progress",unit="fit",enabled=True,per_worker=False):
        self.totals=dict(totals);self.done=0;self.bar=None;self.worker_bars={}
        if enabled:
            try:from tqdm import tqdm
            except ImportError as exc:raise RuntimeError("Install tqdm with python -m pip install tqdm==4.67.1 or use --no-progress") from exc
            self.bar=tqdm(total=sum(totals.values()),desc=description,unit=unit,dynamic_ncols=True,mininterval=.5,smoothing=.1,position=0)
            if per_worker:
                self.worker_bars={k:tqdm(total=v,desc=k,unit=unit,dynamic_ncols=True,mininterval=.5,
                                         smoothing=.1,position=i+1,leave=False) for i,(k,v) in enumerate(totals.items())}
    def refresh(self,states):
        if set(states)!=set(self.totals) or any(s.total!=self.totals[k] for k,s in states.items()):raise ValueError("Progress roster mismatch")
        done=sum(s.done for s in states.values())
        if done<self.done:raise ValueError("Progress moved backward")
        if self.bar is not None:
            if self.worker_bars:
                for k,s in states.items():
                    b=self.worker_bars[k]
                    if s.done<b.n:raise ValueError("Worker progress moved backward")
                    b.set_postfix_str(s.stage,refresh=False);b.update(s.done-b.n);b.refresh()
                self.bar.set_postfix_str(f"{sum(s.stage in ('done','exit 0') for s in states.values())}/{len(states)} workers done",refresh=False)
            else:self.bar.set_postfix_str(" | ".join(f"{k} {s.done}/{s.total} {s.stage}" for k,s in states.items()),refresh=False)
            self.bar.update(done-self.done);self.bar.refresh()
        self.done=done
    def message(self,text):
        if self.bar is None:print(text,flush=True)
        else:self.bar.write(text)
    def close(self):
        for b in reversed(list(self.worker_bars.values())):b.close()
        if self.bar is not None:self.bar.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
