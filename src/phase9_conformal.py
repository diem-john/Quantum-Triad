"""Frozen binary conformal sets: pooled reference and exchangeable-storm max."""
from __future__ import annotations
import numpy as np
from src.qcp import binary_nonconformity,conformal_quantile
from src.phase8c_analysis import AF,ABO,CONTROLS5D,SEEDS

ALPHA=.1
METHODS=("pooled_bus","storm_max")
MODELS=(AF,ABO,*CONTROLS5D)
QUANTUM=(AF,ABO)
DOMAINS={"calibration":9001,"test":9002,"danas":9003}
CASES=(
    dict(id="ideal",profile="ideal",shots=0,replicate=0),
    dict(id="moderate",profile="moderate",shots=0,replicate=0),
    *(dict(id=f"moderate_shots8192_r{r}",profile="moderate",shots=8192,replicate=r) for r in (1,2,3)))
def cases_for(model):
    if model not in MODELS:raise ValueError("Unknown frozen candidate")
    return CASES if model in QUANTUM else CASES[:1]

def shot_seed(seed,partition):
    if seed not in SEEDS or partition not in DOMAINS:raise ValueError("Unregistered shot domain")
    return int(np.random.SeedSequence([9019,seed,DOMAINS[partition]]).generate_state(1)[0])

def group_ids(storms,y):
    y=np.asarray(y);s=np.asarray(storms)
    if y.ndim!=2 or s.shape!=(len(y),) or not len(s) or not np.isin(y,[0,1]).all():
        raise ValueError("Expected snapshot storms and binary bus labels")
    ids=np.repeat(s.astype(str),y.shape[1])
    if any(not v for v in ids):raise ValueError("Blank storm ID")
    return ids

def calibrate(p,y,storms,method,alpha=ALPHA):
    if method not in METHODS or np.shape(p)!=np.shape(y):raise ValueError("Invalid conformal protocol or prediction alignment")
    ids=group_ids(storms,y);a=binary_nonconformity(p,y)
    units=a if method=="pooled_bus" else np.array([a[ids==s].max() for s in np.unique(ids)])
    n=len(units);k=int(np.ceil((n+1)*(1-alpha)))
    q=conformal_quantile(units,alpha)
    return dict(method=method,alpha=alpha,calibration_units=n,rank=k,q_hat=q,
        full_set_rank_overflow=bool(k>n),unit="bus_label" if method=="pooled_bus" else "whole_storm")

def prediction_sets(p,q):
    p=np.asarray(p,dtype=float);q=np.asarray(q,dtype=float)
    if not p.size or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.isfinite(q).all() or (q<0).any() or (q>1).any():
        raise ValueError("Invalid probabilities or q")
    return np.stack((p<=q,1.-p<=q),axis=-1)

def diagnostics(p,y,storms,q):
    y=np.asarray(y);ids=group_ids(storms,y);p=np.asarray(p,dtype=float)
    if p.shape!=y.shape:raise ValueError("Invalid diagnostic alignment")
    a=prediction_sets(p,q).reshape(-1,2);y=y.ravel()
    covered=a[np.arange(len(y)),y.astype(int)];size=a.sum(1);single=size==1
    def frac(mask,values):return float(values[mask].mean()) if mask.any() else None
    return dict(labels=len(y),positive_labels=int(y.sum()),storms=len(np.unique(ids)),
        label_coverage=float(covered.mean()),positive_coverage=frac(y==1,covered),negative_coverage=frac(y==0,covered),
        simultaneous_storm_coverage=float(np.mean([covered[ids==s].all() for s in np.unique(ids)])),
        mean_set_size=float(size.mean()),singleton_rate=float(single.mean()),both_rate=float((size==2).mean()),
        empty_rate=float((size==0).mean()),singleton_accuracy=frac(single,covered),
        failure_only_rate=float((a[:,1]&~a[:,0]).mean()))

def leave_one_storm_out(p,y,storms,method,alpha=ALPHA):
    s=np.asarray(storms);q=np.empty((len(s),1),dtype=float);rows=[]
    if len(np.unique(s))<2:raise ValueError("Need at least two calibration storms")
    for name in sorted(set(s)):
        ix=s==name;m=calibrate(p[~ix],y[~ix],s[~ix],method,alpha)
        q[ix]=m["q_hat"]
        rows.append(dict(storm_id=str(name),**m,**diagnostics(p[ix],y[ix],s[ix],m["q_hat"])))
    return diagnostics(p,y,s,q),rows
