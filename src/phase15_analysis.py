"""Adaptive matched two-kernel comparison and nested storm learning curves."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.phase11_kernel import SEEDS,SHOTS,REPLICATES
from src.phase11c_analysis import tables as paired_tables,storm_weights,boot_one

# A, B1, B2, gate policy, noise augmentation
MODELS={
 "plain":("zero","zero","zero","adaptive",False),
 "q_a":("quantum","zero","zero","adaptive",False),
 "qp_adaptive":("quantum","topo_quantum","topo_poly","adaptive",False),
 "qp_equal":("quantum","topo_quantum","topo_poly","equal",False),
 "qq":("quantum","topo_quantum","topo_quantum","adaptive",False),
 "pp":("quantum","topo_poly","topo_poly","adaptive",False),
 "rp":("quantum","topo_rbf","topo_poly","adaptive",False),
 "sp":("quantum","topo_sep","topo_poly","adaptive",False),
 "lp":("quantum","topo_linear","topo_poly","adaptive",False),
 "c_a_rp":("classical","topo_rbf","topo_poly","adaptive",False),
 "c_a_pp":("classical","topo_poly","topo_poly","adaptive",False),
 "c_a_lp":("classical","topo_linear","topo_poly","adaptive",False),
 "qp_noise":("quantum","topo_quantum","topo_poly","adaptive",True),
 "pp_noise":("quantum","topo_poly","topo_poly","adaptive",True),
}
LOW=("q_a","qp_adaptive","qp_equal","qq","pp","rp","sp","lp","c_a_pp")
FRACTIONS=(25,50,75,100)
EPOCHS=30
BOOTSTRAP_DRAWS=2000
BOOTSTRAP_SEED=15051
PRIMARY="qp_adaptive"
ANCHOR="phase11b_plain_selected"
REQUIRED=tuple(m for m,v in MODELS.items() if m!=PRIMARY and not v[-1])
NOISE_PROFILES=("a_moderate","b_moderate","ab_moderate")
NOISE_MODELS={
 PRIMARY:NOISE_PROFILES,"qp_noise":NOISE_PROFILES,"qq":NOISE_PROFILES,
 "q_a":("a_moderate",),"pp":("a_moderate",),"pp_noise":("a_moderate",),
}
def model_list(fraction):return tuple(MODELS) if fraction==100 else LOW
FITS_PER_FOLD=6*sum(len(model_list(f)) for f in FRACTIONS)
EPOCHS_PER_FOLD=FITS_PER_FOLD*EPOCHS
def roster(fraction):
    cond=[dict(model=m,anchor=ANCHOR,id="ideal",profile="ideal",shots=0,replicate=0) for m in model_list(fraction)]
    if fraction==100:
        for m,profiles in NOISE_MODELS.items():
            for p in profiles:
                cond.extend(dict(model=m,anchor=ANCHOR,id=i,profile=p,shots=s,replicate=r)
                    for i,s,r in [(p,0,0),*((f"{p}_shots8192_r{r}",SHOTS,r) for r in REPLICATES)])
    return [{**c,"seed":s} for s in SEEDS for c in cond]

def comparisons(fraction):
    out=[(PRIMARY,"ideal",0,m,"ideal",0) for m in model_list(fraction) if m!=PRIMARY]
    if fraction==100:
        out += [("qp_noise","ideal",0,"pp_noise","ideal",0),("qp_noise","ideal",0,PRIMARY,"ideal",0),
                ("pp","ideal",0,"c_a_pp","ideal",0)]
        for m,profiles in NOISE_MODELS.items():
            out += [(m,p,s,m,"ideal",0) for p in profiles for s in (0,SHOTS)]
        for p in NOISE_PROFILES:
            for s in (0,SHOTS):
                out += [("qp_noise",p,s,PRIMARY,p,s),(PRIMARY,p,s,"qq",p,s),
                        ("qp_noise",p,s,"pp_noise","a_moderate",s)]
        for s in (0,SHOTS):
            out += [("pp_noise","a_moderate",s,"pp","a_moderate",s)]
    return tuple(dict.fromkeys(out))

from src.phase12_analysis import storm_subset

def tables(scores,part,fold,thresholds,fraction,nboot=BOOTSTRAP_DRAWS,on_progress=None):
    return paired_tables(scores,part,fold,thresholds,nboot,on_progress,custom_roster=roster(fraction),
        comparisons_spec=comparisons(fraction),bootstrap_seed=BOOTSTRAP_SEED)

def curve(scores,thresholds,part,fold,nboot=BOOTSTRAP_DRAWS,on_progress=None):
    """Prespecified average AP over four availability levels, paired draws
    across fractions, storm strata and seeds. Conditional on subset draw."""
    inv,w,sf=storm_weights(part.storm_id,fold,nboot,BOOTSTRAP_SEED)
    sims={};count=0;total=len(FRACTIONS)*len(LOW)*len(SEEDS)
    for f in FRACTIONS:
        rr=roster(f)
        for m in LOW:
            vals=[]
            for seed in SEEDS:
                i=next(j for j,r in enumerate(rr) if r["model"]==m and r["seed"]==seed and r["id"]=="ideal")
                vals.append(boot_one(part.y,scores[f][i],thresholds[f][i],fold,inv,w)[:,0])
                count+=1
                if on_progress:on_progress(count,total)
            sims[f,m]=np.mean(vals,axis=0)
    rows=[]
    for m in LOW:
        if m==PRIMARY:continue
        for f in (*FRACTIONS,"mean_low_three","mean_four_levels"):
            delta=sims[f,PRIMARY]-sims[f,m] if f in FRACTIONS else np.mean([sims[i,PRIMARY]-sims[i,m] for i in (FRACTIONS[:-1] if f=="mean_low_three" else FRACTIONS)],axis=0)
            valid=delta[1:][np.isfinite(delta[1:])]
            lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid)>=.95*nboot else (np.nan,np.nan)
            rows.append(dict(model=PRIMARY,control=m,availability=f,metric="equal_fold_AP",delta=delta[0],ci95_low=lo,ci95_high=hi,valid_draws=len(valid)))
    return pd.DataFrame(rows)
