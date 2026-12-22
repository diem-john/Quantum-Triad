"""Fit-only residual-aligned fidelity and matched additive logit correction."""
from __future__ import annotations
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from src.phase12_kernel import (FAMILIES,TRIALS,BASE,LANDMARKS,RIDGE,balanced_rows,
    landmark_bank,kernel,whitening,transform,alignment,diagnostic,histories)

RIDGES=(.001,.01,.1)
SCALES=(0.,.25,.5,1.)
# Zero correction is a legitimate predeclared outcome, not a forced gain.
GRID=((RIDGES[-1],0.),)+tuple((r,s) for s in SCALES[1:] for r in reversed(RIDGES))
EPS=1e-5

def safe_logit(p):
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError("Invalid base scores")
    return logit(np.clip(p,EPS,1-EPS))

def search(x,labels,target,scaler,family,seed):
    """Same budget and bounds as Phase 12; continuous target may be residual."""
    rng=np.random.default_rng(seed);best=None;score=-np.inf;trace=[]
    if family not in FAMILIES:raise ValueError("Unknown family")
    target=np.asarray(target,float)
    if target.shape!=labels.shape or not np.isfinite(target).all():raise ValueError("Bad alignment target")
    for i in range(TRIALS):
        if family in ("sep","quantum"):
            base=BASE.copy();dim=4 if family=="sep" else 8;lo,hi=.25,2.
        else:
            base=np.ones(5);dim=5;lo,hi=.25,4.
        if i==0:p=base.copy()
        elif i<8:p=base.copy();p[:dim]=np.exp(rng.uniform(np.log(lo),np.log(hi),dim))
        else:
            p=best.copy();j=int(rng.integers(dim));p[j]=np.clip(p[j]*np.exp(rng.normal(0,.35)),lo,hi)
        if family=="sep":p[4:]=0.
        k=kernel(x,x,p,scaler,family);obj=alignment(k,target)
        trace.append(dict(trial=i,params=p.tolist(),alignment=obj))
        if obj>score:best=p.copy();score=obj
    k=kernel(x,x,best,scaler,family)
    return best,trace,{**diagnostic(k,labels),"label_alignment":alignment(k,labels),"target_alignment":alignment(k,target)}

def weights(storms,n_bus):
    _,i,c=np.unique(storms,return_inverse=True,return_counts=True)
    w=np.repeat(1/c[i],n_bus).astype(float);return w/w.sum()

def fit_head(z,y,base,storm_ids,ridge):
    """Fit a ridge-penalized logit correction on cross-fitted base scores only.
    No intercept: center the Nyström columns with fit-only storm weights.
    A zero shrinkage yields the original score EXACTLY, including endpoints.
    """
    if ridge not in RIDGES:raise ValueError("Unknown ridge")
    y=np.asarray(y,float);z=np.asarray(z,float)
    if z.shape!=(*y.shape,LANDMARKS) or base.shape!=y.shape or not np.isfinite(z).all():raise ValueError("Invalid fit maps")
    w=weights(storm_ids,y.shape[1]);v=z.reshape(-1,LANDMARKS);mu=w@v;v=v-mu
    off=safe_logit(base).ravel();y=y.ravel()
    def objective(beta):
        t=off+v@beta
        return float(w@(np.logaddexp(0,t)-y*t)+.5*ridge*(beta@beta)),v.T@(w*(expit(t)-y))+ridge*beta
    sol=minimize(objective,np.zeros(LANDMARKS),jac=True,method="L-BFGS-B",options={"maxiter":200,"ftol":1e-12,"gtol":1e-8})
    if not sol.success or not np.isfinite(sol.x).all():raise ValueError("Correction optimization failed: "+str(sol.message))
    return dict(ridge=ridge,mean=mu.tolist(),coef=sol.x.tolist(),objective=float(sol.fun),iterations=int(sol.nit),
        coef_norm=float(np.linalg.norm(sol.x)))

def predict(z,base,head,alpha):
    if alpha not in SCALES:raise ValueError("Unregistered scale")
    if alpha==0:return np.asarray(base).copy()
    z=np.asarray(z,float);p=np.asarray(base,float)
    if z.shape!=(*p.shape,LANDMARKS) or not np.isfinite(z).all():raise ValueError("Bad assessment maps")
    d=(z-np.asarray(head["mean"]))@np.asarray(head["coef"])
    return expit(safe_logit(p)+alpha*d).astype(np.float32)

def prepare(part,fit,assess,base_oof,seed,specs,on_stage=None):
    """Common fit-only bank and label-balanced rows. All candidate residual
    targets come from separately cross-fitted base predictions on fit rows.
    No assessment labels or assessment predictions enter any fitted quantity.
    specs is model -> (base family, B kernel family, alignment target).
    """
    fit=np.asarray(fit);assess=np.asarray(assess);x=part.X_angle;n=x.shape[1]
    if set(fit)&set(assess) or set(part.storm_id[fit])&set(part.storm_id[assess]):raise ValueError("Residual kernel scope overlaps")
    l,li,scaler=landmark_bank(x,fit);q,y,qi=balanced_rows(part,fit,seed)
    where={int(ind):i for i,ind in enumerate(fit)}
    ix=np.array([where[int(i)] for i,j in qi]);jb=qi[:,1]
    if any(v.shape!=part.y[fit].shape or not np.isfinite(v).all() or (v<0).any() or (v>1).any() for v in base_oof.values()):raise ValueError("Bad crossfit base rows")
    r=x[np.r_[fit,assess]].reshape(-1,4,4);maps={};meta={};heads={}
    for m,(a,fam,objective) in specs.items():
        if fam is None:continue
        if on_stage:on_stage(m+" alignment")
        t=perf_counter();target=y.astype(float) if objective=="label" else y-base_oof[a][ix,jb]
        params,trace,diag=search(q,y,target,scaler,fam,seed)
        gram=kernel(l,l,params,scaler,fam);white,eig=whitening(gram)
        z=transform(kernel(r,l,params,scaler,fam),white).reshape(len(fit)+len(assess),n,LANDMARKS)
        maps[m]=z[len(fit):];meta[m]=dict(family=fam,target=objective,params=params.tolist(),trace=trace,diagnostic=diag,
            target_values=target.tolist(),gram_eigenvalues=eig.tolist(),whitening=white.tolist(),seconds=perf_counter()-t,
            fit_pairs=len(fit)*n*LANDMARKS,assessment_pairs=len(assess)*n*LANDMARKS,alignment_pair_evaluations=TRIALS*len(q)**2)
        heads[m]=[fit_head(z[:len(fit)],part.y[fit],base_oof[a],part.storm_id[fit],ridge) for ridge in RIDGES]
    bank=dict(landmark_indices=li.tolist(),landmark_histories=l.tolist(),rbf_mean=scaler.mean_.tolist(),rbf_scale=scaler.scale_.tolist(),
        alignment_indices=qi.tolist(),alignment_histories=histories(q).tolist(),alignment_labels=y.tolist(),models=meta)
    return maps,bank,heads

def grid_predict(z,base,heads):
    by={h["ridge"]:h for h in heads}
    return np.stack([predict(z,base,by[r],s) for r,s in GRID])

def selected_head(heads,choice):
    r,s=GRID[choice]
    return next(h for h in heads if h["ridge"]==r),s
