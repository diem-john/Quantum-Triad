"""Topology-conditioned matched comparison and nested storm learning curves."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.phase11_kernel import SEEDS,SHOTS,REPLICATES
from src.phase11c_analysis import tables as paired_tables,storm_weights,boot_one

# Model -> (A pathway, B pathway, adaptive fusion)
MODELS={
 "plain":("zero","zero",True),
 "q_a":("quantum","zero",True),
 "c_a":("classical","zero",True),
 "topo_q_b":("zero","topo_quantum",True),
 "topo_sep_b":("zero","topo_sep",True),
 "topo_rbf_b":("zero","topo_rbf",True),
 "q_a_topo_q":("quantum","topo_quantum",True),
 "q_a_topo_sep":("quantum","topo_sep",True),
 "q_a_topo_rbf":("quantum","topo_rbf",True),
 "q_a_topo_poly":("quantum","topo_poly",True),
 "q_a_topo_linear":("quantum","topo_linear",True),
 "c_a_topo_q":("classical","topo_quantum",True),
 "c_a_topo_rbf":("classical","topo_rbf",True),
 "c_a_topo_poly":("classical","topo_poly",True),
 "q_a_local_q":("quantum","local_quantum",True),
 "q_a_local_rbf":("quantum","local_rbf",True),
 "q_a_scrambled_q":("quantum","scrambled_quantum",True),
}
LOW=("q_a","q_a_topo_q","q_a_topo_sep","q_a_topo_rbf","q_a_topo_poly","c_a_topo_rbf","c_a_topo_poly")
FRACTIONS=(25,50,75,100)
EPOCHS=30
BOOTSTRAP_DRAWS=2000
BOOTSTRAP_SEED=14051
PRIMARY="q_a_topo_q"
ANCHOR="phase11b_plain_selected"
NOISE_PROFILES=("a_moderate","b_moderate","ab_moderate")
NOISE_MODELS=(PRIMARY,"q_a","topo_q_b")
def model_list(fraction):return tuple(MODELS) if fraction==100 else LOW
FITS_PER_FOLD=6*sum(len(model_list(f)) for f in FRACTIONS)
EPOCHS_PER_FOLD=FITS_PER_FOLD*EPOCHS
def roster(fraction):
    cond=[dict(model=m,anchor=ANCHOR,id="ideal",profile="ideal",shots=0,replicate=0) for m in model_list(fraction)]
    if fraction==100:
        for m,profiles in [(PRIMARY,NOISE_PROFILES),("q_a",("a_moderate",)),("topo_q_b",("b_moderate",))]:
            for p in profiles:
                # Exact and 3 8192-shot replicates for each noise condition.
                cond.extend(dict(model=m,anchor=ANCHOR,id=i,profile=p,shots=s,replicate=r)
                    for i,s,r in [(p,0,0),*((f"{p}_shots8192_r{r}",SHOTS,r) for r in REPLICATES)])
    return [{**c,"seed":s} for s in SEEDS for c in cond]

def comparisons(fraction):
    out=[(PRIMARY,"ideal",0,m,"ideal",0) for m in model_list(fraction) if m!=PRIMARY]
    if fraction==100:
        out += [("q_a","ideal",0,"c_a","ideal",0),("topo_q_b","ideal",0,"topo_rbf_b","ideal",0),
                ("topo_q_b","ideal",0,"topo_sep_b","ideal",0),
                ("c_a_topo_q","ideal",0,"c_a_topo_rbf","ideal",0),("c_a_topo_q","ideal",0,"c_a_topo_poly","ideal",0)]
        for m,profiles in [(PRIMARY,NOISE_PROFILES),("q_a",("a_moderate",)),("topo_q_b",("b_moderate",))]:
            out += [(m,p,s,m,"ideal",0) for p in profiles for s in (0,SHOTS)]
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
