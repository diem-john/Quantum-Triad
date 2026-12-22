"""Fixed matched trajectory ablation and paired storm-cluster inference."""
from src.phase11d_kernel import MODELS, SHOTS, SEEDS, REPLICATES
from src.phase11c_analysis import tables as paired_tables

EPOCHS=30
FITS_PER_FOLD=len(MODELS)*6
EPOCHS_PER_FOLD=EPOCHS*FITS_PER_FOLD
BOOTSTRAP_DRAWS=2000
BOOTSTRAP_SEED=11041
ANCHOR="phase11b_plain_selected"
CONDITIONS=tuple(dict(model=m,anchor=ANCHOR,id="ideal",profile="ideal",shots=0,replicate=0) for m in MODELS)+tuple(
    dict(model=MODELS[-1],anchor=ANCHOR,id=i,profile="moderate",shots=s,replicate=r)
    for i,s,r in [("moderate",0,0),*((f"moderate_shots8192_r{r}",SHOTS,r) for r in REPLICATES)])
COMPARISONS=tuple((MODELS[-1],"ideal",0,m,"ideal",0) for m in MODELS[:-1])+tuple(
    (MODELS[-1],"moderate",s,MODELS[-1],"ideal",0) for s in (0,SHOTS))

def roster():return [{**c,"seed":s} for s in SEEDS for c in CONDITIONS]

def tables(scores,part,fold,thresholds,nboot=BOOTSTRAP_DRAWS,on_progress=None):
    return paired_tables(scores,part,fold,thresholds,nboot,on_progress,custom_roster=roster(),
                         comparisons_spec=COMPARISONS,bootstrap_seed=BOOTSTRAP_SEED)
