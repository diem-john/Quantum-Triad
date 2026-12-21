"""Paired storm-cluster inference on frozen validation scores; no model fitting."""
from __future__ import annotations
import numpy as np
import pandas as pd

SEEDS=(42,43,44)
AF="qstgnn_angle_a__all__fixed"
ABO="qstgnn_angle_a__all__bo"
BMODELS=("qstgnn_b32","qstgnn_angle_b32","qstgnn_angle_ab32")
MODELS=(AF,ABO,*BMODELS)
MATCHED={AF:"stgnn_angle_sine__all__fixed",ABO:"stgnn_angle_sine__all__bo",
    BMODELS[0]:"stgnn_rbf32",BMODELS[1]:"stgnn_angle_rbf32",BMODELS[2]:"stgnn_angle_sine_rbf32"}
STRONG="stgnn_rbf32__all__fixed"
CONTROLS5D=tuple(f"stgnn_{m}__all__{k}" for m in ("angle","angle_sine","rbf32") for k in ("fixed","bo"))
CONTROLS5C=tuple(MATCHED[m] for m in BMODELS)
MEASURES=("AveragePrecision","AUROC","F1","F2","Rec","Pre","Acc","Specificity","BalancedAcc","Brier")
COMMON=(("ideal",0),("mild",0),("moderate",0),("amplitude_0.05",0),("phase_0.05",0),
    ("ideal",2048),("ideal",8192),("moderate",2048),("moderate",8192))
BOOT_CASES=(("ideal",0),("moderate",0),("moderate",8192))
BOOT_SEED=8603
N_BOOT=2000

def comparisons():
    return [(m,c) for m in MODELS for c in dict.fromkeys((MATCHED[m],STRONG,
        "stgnn_angle__all__fixed", *((ABO,) if m in BMODELS else
        (("stgnn_angle__all__bo",) if m==ABO else ()))))]+[(ABO,AF)]

def draws(n,n_boot=N_BOOT):
    if n<2 or n_boot<1: raise ValueError("Insufficient cluster count")
    return np.random.default_rng(BOOT_SEED).multinomial(n,np.full(n,1/n),size=n_boot)

def weighted_ap_f2(y,scores,threshold,groups,weights,batch=64):
    """Bootstrap rows by whole-storm multiplicity, preserving exact score ties.

    AP is computed over pooled observations, F2 at original frozen threshold.
    One row per bootstrap draw; undefined AP when either class is absent.
    """
    y=np.asarray(y).ravel();s=np.asarray(scores,dtype=float).ravel();g=np.asarray(groups).ravel()
    w=np.asarray(weights)
    if (y.shape!=s.shape or g.shape!=y.shape or not np.isin(y,[0,1]).all()
        or not np.isfinite(s).all() or (s<0).any() or (s>1).any()
        or not np.isfinite(threshold) or w.ndim!=2 or w.shape[1]<=g.max()
        or (g<0).any() or (w<0).any() or not np.issubdtype(g.dtype,np.integer)):
        raise ValueError("Invalid aligned probability, group or weight arrays")
    order=np.argsort(-s,kind="stable"); y=y[order]; s=s[order];g=g[order]
    ends=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]
    predicted=s>=threshold
    out=[]
    for i in range(0,len(w),batch):
        mult=w[i:i+batch,g]; pos=mult*y
        tp=np.cumsum(pos,axis=1)[:,ends]; total=np.cumsum(mult,axis=1)[:,ends]
        precision=np.divide(tp,total,out=np.zeros_like(tp,dtype=float),where=total!=0)
        inc=np.diff(tp,axis=1,prepend=0)
        p=tp[:,-1];n=total[:,-1]-p
        ap=np.divide((precision*inc).sum(1),p,out=np.full(len(p),np.nan),where=(p>0)&(n>0))
        true=pos[:,predicted].sum(1);fp=mult[:,predicted].sum(1)-true;fn=p-true
        den=5*true+4*fn+fp
        f2=np.divide(5*true,den,out=np.zeros(len(p)),where=den>0)
        out.append(np.column_stack((ap,f2)))
    return np.concatenate(out)

def interval(point,samples):
    s=np.asarray(samples,dtype=float);s=s[np.isfinite(s)]
    if not np.isfinite(point) or len(s)<.95*len(samples):
        raise ValueError("Too many undefined bootstrap replicates")
    lo,hi=np.percentile(s,[2.5,97.5])
    return dict(delta=float(point),ci95_low=float(lo),ci95_high=float(hi),valid_bootstrap_draws=len(s))

def macro_pairs(storm,roster,profiles=COMMON):
    """Equal-storm AP on the common two-class storms (not pooled AP)."""
    rows=[]
    for prof,shots in profiles:
        for model,control in roster:
            def get(name):
                p,s=(prof,shots) if name in MODELS else ("ideal",0)
                d=storm[(storm.model==name)&(storm.profile==p)&(storm.shots==s)]
                if d.empty: raise ValueError(f"Missing storm rows {name}/{p}/{s}")
                return d.groupby(["storm_id","seed"]).AveragePrecision.mean().unstack("seed").reindex(columns=SEEDS)
            a,b=get(model),get(control)
            if not a.index.equals(b.index) or not a.isna().equals(b.isna()) or not (a.isna().all(axis=1)|a.notna().all(axis=1)).all():
                raise ValueError("Storm AP alignment/definedness mismatch")
            d=(a-b).mean(axis=1).dropna().to_numpy()
            w=draws(len(d))
            rows.append(dict(model=model,control=control,profile=prof,shots=shots,
                metric="equal_storm_AP",storms=len(d),**interval(d.mean(),w@d/len(d))))
    return pd.DataFrame(rows)

def summarize_conditions(seed):
    keys=["model","policy","profile","shots"]
    d=seed.groupby(keys)[list(MEASURES)].agg(["mean","std"]).reset_index()
    d.columns=["_".join(k).strip("_") for k in d.columns]
    return d

def aggregate_draws(items):
    """Average shot replicates within each seed before averaging model seeds."""
    if set(items)!=set(SEEDS):raise ValueError("Missing model seed")
    return np.mean([np.mean(items[s],axis=0) for s in SEEDS],axis=0)
