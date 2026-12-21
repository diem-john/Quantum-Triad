"""Validation-only paired multistorm bootstrap and frozen archive guards."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score,fbeta_score
from src.phase8c_analysis import weighted_ap_f2,draws,interval,aggregate_draws,macro_pairs,AF,ABO,SEEDS
from scripts.run_phase8c import accepted_archive,GATE,read_json

def test_declared_archive():
    accepted_archive(read_json(GATE))

def test_pooled_ties_and_weights_against_explicit_resampling():
    y=np.array([0,1,0,1,1,0,0,1]);s=np.array([.9,.9,.5,.6,.2,.2,.1,.1])
    g=np.repeat(np.arange(4),2)
    w=np.vstack((np.ones((1,4),int),draws(4,40)))
    a=weighted_ap_f2(y,s,.5,g,w,batch=3)
    for i,r in enumerate(w):
        ix=np.repeat(np.arange(len(y)),r[g])
        assert a[i,0]==pytest.approx(average_precision_score(y[ix],s[ix]),abs=1e-12)
        assert a[i,1]==pytest.approx(fbeta_score(y[ix],s[ix]>=.5,beta=2),abs=1e-12)
    np.testing.assert_array_equal(draws(4,40),draws(4,40))

def test_no_positive_bootstrap():
    out=weighted_ap_f2([0,0,1],[.1,.3,.5],.5,np.array([0,0,1]),np.array([[2,0],[1,1]]))
    assert np.isnan(out[0,0]) and out[1,0]==1
    with pytest.raises(ValueError):interval(.1,[np.nan,.2])

def test_equal_storm_excludes_only_undefined_AP():
    rows=[]
    for n in (AF,ABO):
        for seed in SEEDS:
            for storm,v in (("s1",.5),("s2",.4),("s3",np.nan)):
                rows.append(dict(model=n,seed=seed,storm_id=storm,profile="ideal",shots=0,AveragePrecision=v+(.05 if n==AF else 0)))
    r=macro_pairs(pd.DataFrame(rows),[(AF,ABO)],[("ideal",0)]).iloc[0]
    assert r.storms==2 and r.delta==pytest.approx(.05)
    assert r.ci95_low==pytest.approx(.05) and r.ci95_high==pytest.approx(.05)

def test_seed_not_replicate_weighting():
    items={42:[np.array([0.]),np.array([1.])],43:[np.array([0.])],44:[np.array([1.])]}
    assert aggregate_draws(items)[0]==.5

def test_pooled_pipeline_synthetic(monkeypatch):
    from types import SimpleNamespace
    from scripts import run_phase8c as r
    from src.classical_baselines import evaluate_scores
    import src.phase8c_analysis as core
    monkeypatch.setattr(core,"N_BOOT",16)
    monkeypatch.setattr(r,"draws",lambda n:core.draws(n,16))
    n=21;bus=np.array([1,2]);labels=np.tile([0,1],(n,1))
    val=SimpleNamespace(y=labels,storm_id=np.array([f"s{i}" for i in range(n)]))
    cases=[dict(id=f"{p}-{s}-{i}",profile=p,shots=s,replicate=i)
           for p,s in r.BOOT_CASES for i in (range(1,4) if s else [0])]
    rng=np.random.default_rng(6)
    data={}; tensors={}
    for phase,models in (("A",r.MODELS_A),("B",r.MODELS_B)):
        rows=[]
        for seed in SEEDS:
            x=rng.uniform(.01,.99,(len(cases),len(models),n,2));tensors[phase,seed]=x
            for i,c in enumerate(cases):
                for j,m in enumerate(models):
                    rows.append({**c,"model":m,"seed":seed,"policy":"validation_selected",
                        **evaluate_scores(labels,x[i,j],.5,"probability")})
        data[phase]=(None,pd.DataFrame(rows))
    def sweep(root,phase,seed,*a):
        return cases,(r.MODELS_A if phase=="A" else r.MODELS_B),tensors[phase,seed]
    def cls(root,phase,seed,*a):
        for name in (r.CONTROLS5D if phase=="D" else r.CONTROLS5C):
            s=rng.uniform(.01,.99,(n,2))
            row=pd.Series({"model":name,**evaluate_scores(labels,s,.5,"probability")})
            yield name,s,row
    monkeypatch.setattr(r,"verify_sweep",sweep);monkeypatch.setattr(r,"classical_scores",cls)
    result=r.pooled(data["A"],data["B"],(None,),(None,),(None,)*4,{}, {},val,bus)
    assert len(result)==len(r.comparisons())*len(r.BOOT_CASES)*2
    assert set(result.storms)=={21} and (result.valid_bootstrap_draws==16).all()


def test_selection_manifest_preserves_every_original_threshold(tmp_path):
    import json
    from scripts import run_phase8c as r
    from src.phase2_data import sha256_file
    roster=[r.AF,r.ABO,*r.CONTROLS5D]
    rows=[];digests={}
    for seed in r.SEEDS:
        folder=tmp_path/"runs"/f"s{seed}";folder.mkdir(parents=True)
        m={"file_sha256":{f"models/{name}/model.pt":f"fixture-{seed}-{name}" for name in roster}}
        p=folder/"run_manifest.json";p.write_text(json.dumps(m))
        digests[str(seed)]=sha256_file(p)
        for i,name in enumerate(roster):
            rows.extend([{"seed":seed,"model":name,"policy":"default","threshold":.5},
                         {"seed":seed,"model":name,"policy":"validation_selected","threshold":.61+seed/1000+i/100}])
    folder=tmp_path/"summary-v1";folder.mkdir()
    p=folder/"per_seed_validation_metrics.csv"
    refs=pd.DataFrame(rows);refs.to_csv(p,index=False)
    prior={"phase5d_run_manifest_sha256":digests}
    result=r.build_selection(tmp_path,prior)
    assert result["retained_candidates"]==roster
    assert not result["calibration_authorized"] and not result["heldout_authorized"]
    for seed in r.SEEDS:
        for i,name in enumerate(roster):
            record=result["sources"][str(seed)][name]
            assert record["threshold"]==pytest.approx(.61+seed/1000+i/100)
            assert record["checkpoint_sha256"]==f"fixture-{seed}-{name}"
    refs.iloc[:-1].to_csv(p,index=False)
    with pytest.raises(ValueError,match="roster mismatch"):
        r.build_selection(tmp_path,prior)
    pd.concat([refs,refs.iloc[[-1]]],ignore_index=True).to_csv(p,index=False)
    with pytest.raises(ValueError):
        r.build_selection(tmp_path,prior)
