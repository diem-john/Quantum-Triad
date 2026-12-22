"""Preregistered full-factorial comparison and nested storm learning curves."""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.phase11_kernel import SEEDS,SHOTS,REPLICATES
from src.phase11c_analysis import tables as paired_tables,storm_weights,boot_one

# Model -> (A pathway, B pathway, adaptive fusion)
MODELS={
 "plain":("zero","zero",True),
 "classical_a":("classical","zero",True),
 "quantum_a":("quantum","zero",True),
 "rbf_b":("zero","rbf",True),
 "sep_b":("zero","sep",True),
 "quantum_b":("zero","quantum",True),
 "classical_ab":("classical","rbf",True),
 "quantum_a_rbf":("quantum","rbf",True),
 "classical_a_quantum_b":("classical","quantum",True),
 "quantum_a_sep":("quantum","sep",True),
 "quantum_ab":("quantum","quantum",True),
 "classical_a_poly":("classical","poly",True),
 "classical_ab_fixed":("classical","rbf",False),
 "quantum_ab_fixed":("quantum","quantum",False),
}
LOW=("plain","classical_ab","quantum_a_rbf","quantum_a_sep","quantum_ab")
FRACTIONS=(25,50,75,100)
EPOCHS=30
BOOTSTRAP_DRAWS=2000
BOOTSTRAP_SEED=12051
PRIMARY="quantum_ab"
ANCHOR="phase11b_plain_selected"
NOISE_PROFILES=("a_moderate","b_moderate","ab_moderate")
NOISE_MODELS=("quantum_ab","quantum_a","quantum_b")
def model_list(fraction):return tuple(MODELS) if fraction==100 else LOW
FITS_PER_FOLD=6*sum(len(model_list(f)) for f in FRACTIONS)
EPOCHS_PER_FOLD=FITS_PER_FOLD*EPOCHS
def roster(fraction):
    cond=[dict(model=m,anchor=ANCHOR,id="ideal",profile="ideal",shots=0,replicate=0) for m in model_list(fraction)]
    if fraction==100:
        for m,profiles in [(PRIMARY,NOISE_PROFILES),("quantum_a",("a_moderate",)),("quantum_b",("b_moderate",))]:
            for p in profiles:
                # Exact and 3 8192-shot replicates for each noise condition.
                cond.extend(dict(model=m,anchor=ANCHOR,id=i,profile=p,shots=s,replicate=r)
                    for i,s,r in [(p,0,0),*((f"{p}_shots8192_r{r}",SHOTS,r) for r in REPLICATES)])
    return [{**c,"seed":s} for s in SEEDS for c in cond]

def comparisons(fraction):
    out=[(PRIMARY,"ideal",0,m,"ideal",0) for m in model_list(fraction) if m!=PRIMARY]
    if fraction==100:
        out += [("quantum_a","ideal",0,"classical_a","ideal",0),("quantum_b","ideal",0,"rbf_b","ideal",0),
                ("quantum_b","ideal",0,"sep_b","ideal",0),("classical_ab","ideal",0,"classical_ab_fixed","ideal",0),
                ("quantum_ab","ideal",0,"quantum_ab_fixed","ideal",0)]
        for m,profiles in [(PRIMARY,NOISE_PROFILES),("quantum_a",("a_moderate",)),("quantum_b",("b_moderate",))]:
            out += [(m,p,s,m,"ideal",0) for p in profiles for s in (0,SHOTS)]
    return tuple(dict.fromkeys(out))

def storm_subset(part,tr,inner,fraction,fold):
    """Nested label-stratified storm prefix in each archived inner assessment
    group. Restrict BOTH inner fit and assessment, so threshold learning never
    sees labels outside the selected storm sample."""
    if fraction==100:return np.asarray(tr),inner
    keep=[]
    for j,(_,iv) in enumerate(inner):
        storms=np.unique(part.storm_id[iv]);rng=np.random.default_rng(np.random.SeedSequence([12021,fold,j]))
        order=list(rng.permutation(storms));pos=[s for s in order if part.y[iv[part.storm_id[iv]==s]].sum()>0]
        neg=[s for s in order if (part.y[iv[part.storm_id[iv]==s]]==0).any()]
        if not pos or not neg:raise ValueError("Missing class in archived inner group")
        first=[pos[0]]
        if pos[0] not in neg:first.append(neg[0])
        seq=first+[s for s in order if s not in first]
        count=max(len(first),int(np.ceil(len(storms)*fraction/100)))
        keep.extend(seq[:count])
    selected=tr[np.isin(part.storm_id[tr],keep)]
    inn=[(a[np.isin(a,selected)],b[np.isin(b,selected)]) for a,b in inner]
    if any(not len(a) or not len(b) or len(np.unique(part.y[a]))!=2 or len(np.unique(part.y[b]))!=2 for a,b in inn):
        raise ValueError("Subset too small for valid two-class inner fits")
    if not np.array_equal(np.sort(np.concatenate([b for a,b in inn])),np.sort(selected)):raise ValueError("Incomplete subset")
    return selected,inn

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
