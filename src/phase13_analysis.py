"""Phase 13 residual-only comparisons; independent confirmation is not claimed."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.phase12_analysis import FRACTIONS,SEEDS,SHOTS,REPLICATES,EPOCHS,storm_subset,ANCHOR
from src.phase11c_analysis import tables as paired_tables,storm_weights,boot_one
from src.phase13_kernel import GRID
MODELS={
    "q_a":("q",None,None),
    "c_a":("c",None,None),
    **{f"{a}_a_res_{fam}":(a,fam,"residual") for a in ("q","c") for fam in ("quantum","sep","rbf","poly")},
    "q_a_label_quantum":("q","quantum","label"),
    "q_a_label_rbf":("q","rbf","label"),
}
PRIMARY="q_a_res_quantum"
REQUIRED=tuple(m for m in MODELS if m!=PRIMARY)
NOISE={PRIMARY:("a_moderate","b_moderate","ab_moderate"),"q_a":("a_moderate",)}
BOOTSTRAP_DRAWS=2000
BOOTSTRAP_SEED=13051
# Each of two A families: 3 deeper crossfits, 3 inner fits, 3 outer refits.
FITS_PER_FOLD=len(FRACTIONS)*2*9
EPOCHS_PER_FOLD=FITS_PER_FOLD*EPOCHS

def roster(frac):
    cond=[dict(model=m,anchor=ANCHOR,id="ideal",profile="ideal",shots=0,replicate=0) for m in MODELS]
    if frac==100:
        for m,profiles in NOISE.items():
            for p in profiles:
                cond.extend(dict(model=m,anchor=ANCHOR,id=i,profile=p,shots=s,replicate=r)
                    for i,s,r in [(p,0,0),*((f"{p}_shots8192_r{r}",SHOTS,r) for r in REPLICATES)])
    return [{**v,"seed":s} for s in SEEDS for v in cond]

def comparisons(frac):
    o=[(PRIMARY,"ideal",0,m,"ideal",0) for m in MODELS if m!=PRIMARY]
    o.extend((m,"ideal",0,f"{a}_a","ideal",0) for m,(a,f,t) in MODELS.items() if f is not None and m!=PRIMARY)
    o.extend([("q_a","ideal",0,"c_a","ideal",0),("q_a_res_rbf","ideal",0,"q_a_label_rbf","ideal",0)])
    if frac==100:
        for m,ps in NOISE.items():
            o.extend((m,p,s,m,"ideal",0) for p in ps for s in (0,SHOTS))
    return tuple(dict.fromkeys(o))

def select_grid(scores,y,groups):
    """Select pooled equal-inner-fold AP, predeclared tie order favors zero."""
    from sklearn.metrics import average_precision_score
    if scores.shape!=(len(GRID),*y.shape):raise ValueError("Grid shape")
    ap=np.array([[average_precision_score(y[g].ravel(),p[g].ravel()) for g in groups] for p in scores])
    v=ap.mean(1);i=int(np.flatnonzero(v>=v.max()-1e-12)[0])
    return i,ap.tolist()

def tables(scores,part,fold,thresholds,frac,nboot=BOOTSTRAP_DRAWS,on_progress=None):
    return paired_tables(scores,part,fold,thresholds,nboot,on_progress,custom_roster=roster(frac),
                        comparisons_spec=comparisons(frac),bootstrap_seed=BOOTSTRAP_SEED)

def curve(scores,thresholds,part,fold,nboot=BOOTSTRAP_DRAWS,on_progress=None):
    inv,w,sf=storm_weights(part.storm_id,fold,nboot,BOOTSTRAP_SEED)
    names=(PRIMARY,*REQUIRED);results={};count=0;total=len(FRACTIONS)*len(names)*len(SEEDS)
    for frac in FRACTIONS:
        rr=roster(frac)
        for m in names:
            v=[]
            for seed in SEEDS:
                i=next(i for i,r in enumerate(rr) if r["model"]==m and r["seed"]==seed and r["id"]=="ideal")
                v.append(boot_one(part.y,scores[frac][i],thresholds[frac][i],fold,inv,w)[:,0])
                count+=1
                if on_progress:on_progress(count,total)
            results[frac,m]=np.mean(v,axis=0)
    rows=[]
    for m in REQUIRED:
        for tag,fs in [*((str(f),(f,)) for f in FRACTIONS),("mean_low_three",FRACTIONS[:-1]),("mean_four_levels",FRACTIONS)]:
            v=np.mean([results[f,PRIMARY]-results[f,m] for f in fs],axis=0);d=v[1:][np.isfinite(v[1:])]
            lo,hi=np.percentile(d,[2.5,97.5]) if len(d)>=.95*nboot else (np.nan,np.nan)
            rows.append(dict(model=PRIMARY,control=m,availability=tag,metric="equal_fold_AP",delta=v[0],ci95_low=lo,ci95_high=hi,valid_draws=len(d)))
    return pd.DataFrame(rows)

def decision(result,choices,cfg):
    p=result["paired_storm_bootstrap"];p=p[(p.fraction==100)&(p.model==PRIMARY)&(p.profile=="ideal")&(p.control_profile=="ideal")&(p.metric=="equal_fold_AP")].set_index("control").loc[list(REQUIRED)]
    c=result["learning_curve_paired"];c=c[c.availability=="mean_low_three"]
    full=choices[(choices.fraction==100)&(choices.model==PRIMARY)]
    active=int((full.alpha>0).sum())
    return dict(full_data_development_signal=bool(active==4 and (p.delta>=cfg["practical_delta_AP"]).all() and (p.ci95_low>0).all()),
                sample_efficiency_development_signal=bool((c.delta>=cfg["practical_delta_AP"]).all() and (c.ci95_low>0).all()),
                active_quantum_correction_folds=active,required_controls=list(REQUIRED),
                predictive_quantum_advantage_established=False,computational_quantum_advantage_established=False,
                independent_confirmation="blocked_new_storms_required")
