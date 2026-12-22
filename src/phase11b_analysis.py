"""Nested OOF scoring. Fold-specific thresholds are selected on inner OOF only."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from src.classical_baselines import evaluate_scores
from src.phase11_analysis import analysis,roster
from src.phase11_kernel import SEEDS,MODELS

SCALES={"uniform":[1.,1.,1.,1.],"dynamic":[2.,2.,1.,1.],"wind_distance":[2.,1.,2.,1.]}

def threshold(y,p):
    # PR curve thresholds correspond to score >= threshold, no outer labels.
    a,b,t=precision_recall_curve(y.ravel(),p.ravel())
    f=5*a[:-1]*b[:-1]/np.maximum(4*a[:-1]+b[:-1],1e-15)
    if not len(t):raise ValueError("No inner OOF threshold")
    # Tie break toward higher precision / fewer alarms.
    j=np.flatnonzero(f==f.max())[-1]
    return float(t[j]),float(f[j])

def fixed(cfg,model):
    out=dict(hidden=32,dropout=.2,lr=.001,weight_power=1.,spatial_strength=1,temporal_strength=0,
             span="half",coupling=.25 if model==MODELS[-1] else 0.,depth=1,scale_mode="uniform")
    if model==MODELS[0]:out.update(spatial_strength=0,temporal_strength=0)
    return out

def suggest(trial,cfg,model):
    p=dict(hidden=trial.suggest_categorical("hidden",cfg["hidden"]),
           dropout=trial.suggest_float("dropout",*cfg["dropout"]),
           lr=trial.suggest_float("lr",*cfg["lr"],log=True),
           weight_power=trial.suggest_categorical("weight_power",cfg["weight_power"]))
    if model==MODELS[0]:return {**fixed(cfg,model),**p}
    p.update(spatial_strength=trial.suggest_categorical("spatial_strength",cfg["spatial_strength"]),
             temporal_strength=trial.suggest_categorical("temporal_strength",cfg["temporal_strength"]))
    if model==MODELS[1]:return {**fixed(cfg,model),**p}
    p.update(span=trial.suggest_categorical("span",cfg["span"]),
             depth=trial.suggest_categorical("depth",cfg["depth"]),
             scale_mode=trial.suggest_categorical("scale_mode",cfg["scale_modes"]))
    p["coupling"]=trial.suggest_categorical("coupling",cfg["coupling"]) if model==MODELS[-1] else 0.
    return p

def enqueue_params(cfg,model):
    p=fixed(cfg,model)
    keys=["hidden","dropout","lr","weight_power"]
    if model!=MODELS[0]:keys+=["spatial_strength","temporal_strength"]
    if model in MODELS[2:]:keys+=["span","depth","scale_mode"]
    if model==MODELS[-1]:keys+=["coupling"]
    return {k:p[k] for k in keys}

def map_config(p):
    return {**p,"feature_scale":SCALES[p["scale_mode"]]}

def selected_metrics(scores,part,fold_id,thresholds):
    """Threshold matrix [condition, fold]; same frozen threshold used for noisy Q."""
    rr=roster()
    if thresholds.shape!=(len(rr),4) or not np.isfinite(thresholds).all() or (thresholds<0).any() or (thresholds>1).any():raise ValueError("Bad thresholds")
    rows=[]
    # preserve ranking metrics computed on probabilities; replace only decision metrics.
    ranking=("AUROC","AveragePrecision","Brier")
    for i,(p,r) in enumerate(zip(scores,rr)):
        decision=p>=thresholds[i,fold_id,None]
        base=evaluate_scores(part.y,p,.5,"probability")
        m=evaluate_scores(part.y,decision.astype(float),.5,"probability")
        m.update({k:base[k] for k in ranking});m.pop("threshold",None)
        rows.append({**r,**m,"decision_policy":"inner_OOF_F2_by_outer_fold"})
    d=pd.DataFrame(rows)
    metrics=["AveragePrecision","AUROC","F2","F1","Acc","Rec","Pre","BalancedAcc","Specificity","Brier"]
    by_seed=d.groupby(["model","profile","shots","seed"])[metrics].mean()
    s=by_seed.groupby(level=[0,1,2]).agg(["mean","std","count"])
    s.columns=["_".join(x) for x in s.columns]
    return d,s.reset_index()

def tables(scores,part,fold_id,thresholds):
    t=analysis(scores,part,fold_id)
    d,s=selected_metrics(scores,part,fold_id,thresholds)
    return {**t,"inner_threshold_metrics":d,"inner_threshold_summary":s}
