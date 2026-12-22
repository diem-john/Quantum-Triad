"""Descriptive grouped development metrics and paired cluster bootstrap."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.classical_baselines import evaluate_scores
from src.phase8c_analysis import weighted_ap_f2
from src.phase11_kernel import CONDITIONS,MODELS,SEEDS,BOOTSTRAP_DRAWS,BOOTSTRAP_SEED


def roster():
    return [{**c,"seed":s} for s in SEEDS for c in CONDITIONS]


def validate_scores(scores,y):
    if scores.shape!=(len(roster()),*y.shape) or not np.isfinite(scores).all() or (scores<0).any() or (scores>1).any():
        raise ValueError("Incomplete OOF scores")


def analysis(scores,train,fold_id,n_boot=BOOTSTRAP_DRAWS):
    validate_scores(scores,train.y)
    if set(fold_id)!=set(range(4)) or fold_id.shape!=(len(train.y),):raise ValueError("Invalid fold assignment")
    for storm in set(train.storm_id):
        if len(set(fold_id[train.storm_id==storm]))!=1:raise ValueError("Storm split across folds")
    rr=roster()
    rows=[];fold=[]
    for p,r in zip(scores,rr):
        rows.append({**r,**evaluate_scores(train.y,p,.5,"probability")})
        for f in range(4):
            ix=fold_id==f
            fold.append({**r,"fold":f,**evaluate_scores(train.y[ix],p[ix],.5,"probability")})
    pooled=pd.DataFrame(rows);by_fold=pd.DataFrame(fold)
    metrics=["AveragePrecision","AUROC","F2","F1","Acc","Rec","Pre","BalancedAcc","Specificity","Brier"]
    keys=["model","profile","shots"]
    def aggregate(df):
        # Average replicate metrics before seed means; same weighting for all conditions.
        seed=df.groupby([*keys,"seed"])[metrics].mean()
        result=seed.groupby(level=[0,1,2]).agg(["mean","std","count"])
        result.columns=["_".join(x) for x in result.columns]
        return result.reset_index()
    pool_summary=aggregate(pooled)
    fold_summary=aggregate(by_fold)
    _,inverse=np.unique(train.storm_id,return_inverse=True)
    groups=np.repeat(inverse,train.y.shape[1])
    n=len(set(train.storm_id))
    w=np.vstack([np.ones(n,dtype=int),np.random.default_rng(BOOTSTRAP_SEED).multinomial(n,np.full(n,1/n),size=n_boot)])
    sims={}
    for p,r in zip(scores,rr):
        sims[r["seed"],r["model"],r["profile"],r["shots"],r["replicate"]]=weighted_ap_f2(train.y,p,.5,groups,w)
    def result(model,profile,shots):
        return np.mean([np.mean([a for k,a in sims.items() if k[:4]==(s,model,profile,shots)],axis=0) for s in SEEDS],axis=0)
    q=MODELS[-1];compare=[]
    pairs=[(q,"ideal",0,m,"ideal",0) for m in MODELS[:-1]]
    pairs += [(q,"moderate",s,q,"ideal",0) for s in (0,8192)]
    for model,profile,shots,control,cp,cs in pairs:
        delta=result(model,profile,shots)-result(control,cp,cs)
        for j,metric in enumerate(("AveragePrecision","F2")):
            z=delta[1:,j];z=z[np.isfinite(z)]
            ok=len(z)>=.95*n_boot and np.isfinite(delta[0,j])
            lo,hi=np.percentile(z,[2.5,97.5]) if ok else (np.nan,np.nan)
            compare.append(dict(model=model,profile=profile,shots=shots,control=control,control_profile=cp,control_shots=cs,
                metric=metric,delta=delta[0,j],ci95_low=lo,ci95_high=hi,valid_draws=len(z),bootstrap_draws=n_boot,
                ci_defined=bool(ok),storms=n))
    return dict(oof_metrics=pooled,fold_metrics=by_fold,oof_summary=pool_summary,fold_summary=fold_summary,
                paired_storm_bootstrap=pd.DataFrame(compare))
