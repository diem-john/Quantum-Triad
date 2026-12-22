"""Predeclared same-capacity dual-anchor ablations and grouped uncertainty."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.classical_baselines import evaluate_scores
from src.phase8c_analysis import weighted_ap_f2
from src.phase11_kernel import MODELS,SEEDS,REPLICATES,SHOTS
from src.phase11b_analysis import map_config,threshold

VARIANTS=("q_anchor_q_full","q_anchor_sep_full","q_anchor_rbf_full","q_anchor_plain",
          "q_anchor_q_spatial","q_anchor_q_temporal","s_anchor_sep_full","s_anchor_q_full")
NOISE_MODELS=(VARIANTS[0],VARIANTS[-1])
BOOTSTRAP_DRAWS=2000
BOOTSTRAP_SEED=11031
EPOCHS=30
FITS_PER_FOLD=len(VARIANTS)*6
EPOCHS_PER_FOLD=FITS_PER_FOLD*EPOCHS
METRICS=["AveragePrecision","AUROC","F2","F1","Acc","Rec","Pre","BalancedAcc","Specificity","Brier"]
ANCHOR={m:("quantum_selected" if m.startswith("q_anchor") else "separable_selected") for m in VARIANTS}
GRAPH_KEYS=("hidden","dropout","lr","weight_power")
CONDITIONS=tuple(dict(model=m,anchor=ANCHOR[m],id="ideal",profile="ideal",shots=0,replicate=0) for m in VARIANTS)+tuple(
    dict(model=m,anchor=ANCHOR[m],id=ident,profile="moderate",shots=shots,replicate=r)
    for m in NOISE_MODELS for ident,shots,r in [("moderate",0,0),*((f"moderate_shots8192_r{r}",SHOTS,r) for r in REPLICATES)])
# Quantum vs all controls at quantum-selected config, then cross-anchor
# interaction test, and exact/finite moderate replay against each ideal.
COMPARISONS=tuple((VARIANTS[0],"ideal",0,m,"ideal",0) for m in VARIANTS[1:6])+(
    (VARIANTS[7],"ideal",0,VARIANTS[6],"ideal",0),)+tuple(
    (m,"moderate",s,m,"ideal",0) for m in NOISE_MODELS for s in (0,SHOTS))

def roster():return [{**c,"seed":s} for s in SEEDS for c in CONDITIONS]

def configs(selected):
    q=selected[MODELS[-1]]["config"];s=selected[MODELS[2]]["config"]
    if q["coupling"]<=0 or s["coupling"]!=0:raise ValueError("Invalid anchor interaction")
    out={VARIANTS[0]:dict(q),VARIANTS[1]:{**q,"coupling":0.},
         VARIANTS[2]:{**q,"coupling":0.},
         VARIANTS[3]:{**q,"coupling":0.,"spatial_strength":0,"temporal_strength":0},
         VARIANTS[4]:{**q,"temporal_strength":0},VARIANTS[5]:{**q,"spatial_strength":0},
         VARIANTS[6]:dict(s),VARIANTS[7]:{**s,"coupling":q["coupling"]}}
    for m,p in out.items():
        anchor=q if ANCHOR[m]=="quantum_selected" else s
        if any(p[k]!=anchor[k] for k in GRAPH_KEYS):raise ValueError("Capacity mismatch")
    return out

def decision_metrics(y,p,thresholds):
    ideal=evaluate_scores(y,p,.5,"probability")
    decided=evaluate_scores(y,(p>=thresholds).astype(float),.5,"probability")
    decided.update({k:ideal[k] for k in ("AUROC","AveragePrecision","Brier")})
    decided.pop("threshold",None)
    return ideal,decided

def weighted_selected_f2(y,p,thr,groups,w):
    y=y.ravel().astype(bool);positive=p.ravel()>=np.broadcast_to(thr,p.shape).ravel();g=np.asarray(groups).ravel()
    n=w.shape[1]
    tp=w@np.bincount(g,weights=(positive&y).astype(int),minlength=n)
    fp=w@np.bincount(g,weights=(positive&~y).astype(int),minlength=n)
    fn=w@np.bincount(g,weights=(~positive&y).astype(int),minlength=n)
    den=5*tp+4*fn+fp
    return np.divide(5*tp,den,out=np.zeros(len(w)),where=den>0)

def storm_weights(storms,fold,nboot=BOOTSTRAP_DRAWS,bootstrap_seed=BOOTSTRAP_SEED):
    names,inv=np.unique(storms,return_inverse=True);sf=np.empty(len(names),int)
    for i in range(len(names)):
        ids=np.unique(fold[inv==i])
        if len(ids)!=1:raise ValueError("Storm crossed outer fold")
        sf[i]=ids[0]
    w=np.ones((nboot+1,len(names)),np.int64);rng=np.random.default_rng(bootstrap_seed)
    for f in range(4):
        idx=np.flatnonzero(sf==f);n=len(idx)
        if not n:raise ValueError("Empty fold")
        w[1:,idx]=rng.multinomial(n,np.full(n,1/n),size=nboot)
    return inv,w,sf

def boot_one(y,p,thresholds,fold,inv,w):
    groups=np.repeat(inv,y.shape[1]);th=thresholds[fold,None]
    pooled=weighted_ap_f2(y,p,.5,groups,w)
    pooled_sel=weighted_selected_f2(y,p,th,groups,w)
    per=[];ps=[]
    for f in range(4):
        ix=fold==f;g=np.repeat(inv[ix],y.shape[1])
        per.append(weighted_ap_f2(y[ix],p[ix],.5,g,w))
        ps.append(weighted_selected_f2(y[ix],p[ix],th[ix],g,w))
    eq=np.mean(per,axis=0)
    return np.column_stack([eq[:,0],pooled[:,0],eq[:,1],pooled[:,1],np.mean(ps,axis=0),pooled_sel])

def tables(scores,part,fold,thresholds,nboot=BOOTSTRAP_DRAWS,on_progress=None,*,
           custom_roster=None,comparisons_spec=None,bootstrap_seed=BOOTSTRAP_SEED):
    rr=roster() if custom_roster is None else custom_roster;y=part.y
    if scores.shape!=(len(rr),*y.shape) or thresholds.shape!=(len(rr),4) or not np.isfinite(scores).all() or not np.isfinite(thresholds).all() or (scores<0).any() or (scores>1).any() or (thresholds<0).any() or (thresholds>1).any():
        raise ValueError("Invalid OOF scores or thresholds")
    if fold.shape!=(len(y),) or set(fold)!=set(range(4)):raise ValueError("Invalid outer assignment")
    inv,w,sf=storm_weights(part.storm_id,fold,nboot,bootstrap_seed)
    rows=[];frows=[];sims={}
    policies=("default","inner_OOF_F2")
    for i,(p,r) in enumerate(zip(scores,rr)):
        for policy,m in zip(policies,decision_metrics(y,p,thresholds[i,fold,None])):
            rows.append({**r,"decision_policy":policy,**m})
        for f in range(4):
            ix=fold==f
            for policy,m in zip(policies,decision_metrics(y[ix],p[ix],thresholds[i,f])):
                frows.append({**r,"fold":f,"decision_policy":policy,**m})
        sims[r["seed"],r["model"],r["profile"],r["shots"],r["replicate"]]=boot_one(y,p,thresholds[i],fold,inv,w)
        if on_progress:on_progress(i+1,len(rr))
    d=pd.DataFrame(rows);fd=pd.DataFrame(frows)
    keys=["model","anchor","profile","shots","decision_policy"]
    def aggregate(frame):
        seed=frame.groupby([*keys,"seed"])[METRICS].mean()
        summary=seed.groupby(level=list(range(len(keys)))).agg(["mean","std","count"])
        summary.columns=["_".join(x) for x in summary.columns]
        return summary.reset_index()
    def get(model,prof,shots):
        return np.mean([np.mean([v for k,v in sims.items() if k[:4]==(s,model,prof,shots)],axis=0) for s in SEEDS],axis=0)
    comparisons=[];fold_deltas=[]
    names=("equal_fold_AP","pooled_AP","equal_fold_F2_default","pooled_F2_default","equal_fold_F2_inner","pooled_F2_inner")
    for model,prof,shots,control,cp,cs in (COMPARISONS if comparisons_spec is None else comparisons_spec):
        delta=get(model,prof,shots)-get(control,cp,cs)
        base=dict(model=model,profile=prof,shots=shots,control=control,control_profile=cp,control_shots=cs)
        for j,k in enumerate(names):
            v=delta[1:,j];v=v[np.isfinite(v)];ok=len(v)>=.95*nboot and np.isfinite(delta[0,j])
            lo,hi=np.percentile(v,[2.5,97.5]) if ok else (np.nan,np.nan)
            comparisons.append({**base,"metric":k,"delta":delta[0,j],"ci95_low":lo,"ci95_high":hi,"valid_draws":len(v),
                                "bootstrap_draws":nboot,"ci_defined":bool(ok),"storms":len(sf)})
        if prof==cp=="ideal":
            for f in range(4):
                for policy in policies:
                    a=fd[(fd.model==model)&(fd.profile==prof)&(fd.shots==shots)&(fd.fold==f)&(fd.decision_policy==policy)]
                    b=fd[(fd.model==control)&(fd.profile==cp)&(fd.shots==cs)&(fd.fold==f)&(fd.decision_policy==policy)]
                    fold_deltas.append({**base,"fold":f,"decision_policy":policy,"delta_AP":float(a.AveragePrecision.mean()-b.AveragePrecision.mean()),"delta_F2":float(a.F2.mean()-b.F2.mean())})
    return dict(oof_metrics=d,fold_metrics=fd,oof_summary=aggregate(d),fold_summary=aggregate(fd),
                paired_storm_bootstrap=pd.DataFrame(comparisons),paired_fold_deltas=pd.DataFrame(fold_deltas))
