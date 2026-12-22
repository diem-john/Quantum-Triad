"""Frozen dual-anchor, common initialization, archived splits, paired uncertainty."""
import json
import numpy as np
import pandas as pd
import pytest
from src.classical_baselines import Partition
from src.phase11_kernel import MODELS,canonical_edges
from src.phase11b_analysis import fixed,map_config
from src.phase11b_kernel import exact_maps,noisy_maps
from src.phase11c_analysis import (VARIANTS,NOISE_MODELS,ANCHOR,GRAPH_KEYS,configs,roster,tables,storm_weights,EPOCHS_PER_FOLD)
from src.phase5_diagnostics import group_folds
from scripts.run_phase11b import inner_folds,inner_evidence
from scripts.run_phase11c import archived_inner,check_matched,shot_for_anchor

def fixture():
    x=np.random.default_rng(9).uniform(-2.9,2.9,(16,3,4,4)).astype(np.float32)
    y=np.tile([0,1,0],(len(x),1)).astype(np.uint8)
    p=Partition(x,x,y,np.array([f"s{i}" for i in range(len(x))]),np.array([f"x{i}" for i in range(len(x))]))
    e=canonical_edges(np.array([[0,1,1,2],[1,0,2,1]]),3)
    q={**fixed({},MODELS[-1]),"hidden":64,"spatial_strength":20,"temporal_strength":50,"coupling":1.5,"depth":2}
    s={**fixed({},MODELS[2]),"hidden":32,"spatial_strength":5,"temporal_strength":5}
    sel={MODELS[-1]:{"config":q},MODELS[2]:{"config":s}}
    return p,e,sel

def test_frozen_dual_anchors():
    _,_,sel=fixture();p=configs(sel)
    assert list(p)==list(VARIANTS)
    assert p[VARIANTS[0]]==sel[MODELS[-1]]["config"] and p[VARIANTS[6]]==sel[MODELS[2]]["config"]
    for a,b in [(VARIANTS[0],VARIANTS[1]),(VARIANTS[6],VARIANTS[7])]:
        assert {k for k in p[a] if p[a][k]!=p[b][k]}=={"coupling"}
    for a,b,k in [(VARIANTS[0],VARIANTS[4],"temporal_strength"),(VARIANTS[0],VARIANTS[5],"spatial_strength")]:
        assert {v for v in p[a] if p[a][v]!=p[b][v]}=={k}
        assert p[b][k]==0
    for key,v in p.items():
        ref=p[VARIANTS[0] if ANCHOR[key]=="quantum_selected" else VARIANTS[6]]
        assert all(v[k]==ref[k] for k in GRAPH_KEYS)
    assert EPOCHS_PER_FOLD==1440 and len(roster())==48
    assert len(set((v["model"],v["seed"],v["id"]) for v in roster()))==48

def test_archived_inner_split_no_leakage():
    part,_,_=fixture();folds=group_folds(part,dict(folds=4,fold_seed=42))
    for f,(tr,va) in enumerate(folds):
        inner=inner_folds(part,tr,dict(inner_folds=3,inner_fold_seed_base=11020),f)
        ev=inner_evidence(part,inner);a=archived_inner(part,tr,ev)
        for (it,iv),(jt,jv) in zip(inner,a):
            np.testing.assert_array_equal(it,jt);np.testing.assert_array_equal(iv,jv)
            assert not set(part.storm_id[jt])&set(part.storm_id[jv])
        ev[0]["fit_snapshot_ids"][0]=str(part.snapshot_id[va[0]])
        with pytest.raises(ValueError):archived_inner(part,tr,ev)

def test_paired_stratified_bootstrap_and_thresholds():
    part,_,_=fixture();fold=np.arange(len(part.y))//4
    inv,w,sf=storm_weights(part.storm_id,fold,nboot=20)
    for f in range(4):assert np.all(w[:,sf==f].sum(1)==4)
    scores=np.random.default_rng(6).uniform(.05,.95,(len(roster()),*part.y.shape))
    th=np.full((len(roster()),4),.37)
    data=tables(scores,part,fold,th,nboot=20)
    assert {k:len(v) for k,v in data.items()}==dict(oof_metrics=96,fold_metrics=384,oof_summary=24,fold_summary=24,paired_storm_bootstrap=60,paired_fold_deltas=48)
    d=data["paired_storm_bootstrap"];r=d.iloc[0];s=data["fold_summary"]
    a=s[(s.model==r.model)&(s.profile=="ideal")&(s.decision_policy=="default")]
    b=s[(s.model==r.control)&(s.profile=="ideal")&(s.decision_policy=="default")]
    assert r.metric=="equal_fold_AP" and abs(r.delta-(a.AveragePrecision_mean.iloc[0]-b.AveragePrecision_mean.iloc[0]))<1e-12
    # Check selected F2 bootstrap point equals the corresponding pooled summary.
    r=d[d.metric=="pooled_F2_inner"].iloc[0];s=data["oof_summary"]
    a=s[(s.model==r.model)&(s.profile=="ideal")&(s.decision_policy=="inner_OOF_F2")]
    b=s[(s.model==r.control)&(s.profile=="ideal")&(s.decision_policy=="inner_OOF_F2")]
    assert abs(r.delta-(a.F2_mean.iloc[0]-b.F2_mean.iloc[0]))<1e-12

def test_shot_domains_and_noise_callback():
    p,e,sel=fixture();c=map_config(configs(sel)[VARIANTS[0]]);steps=[]
    m=noisy_maps(p.X_angle[:3],e,c,chunk=2,on_chunk=lambda n,t:steps.append((n,t)))
    assert steps==[(2,3),(3,3)]
    a=shot_for_anchor(m,42,0,1,0);b=shot_for_anchor(m,42,0,1,0);z=shot_for_anchor(m,42,0,1,1)
    for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    assert any(not np.array_equal(x,y) for x,y in zip(a,z))

def test_matched_record_check():
    d=pd.DataFrame([dict(anchor="q",seed=42,parameter_count=10,initial_state_sha256="a"*64),
                    dict(anchor="q",seed=42,parameter_count=10,initial_state_sha256="a"*64)])
    check_matched(d,["anchor","seed"])
    d.loc[1,"initial_state_sha256"]="b"*64
    with pytest.raises(ValueError):check_matched(d,["anchor","seed"])

def test_actual_graph_epoch_callback_and_matched_initialization():
    pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    from src.phase11b_graph import fit
    part,e,sel=fixture();p=configs(sel);tr=np.arange(12);va=np.arange(12,16);hashes=[]
    for m in VARIANTS[:2]:
        conf=p[m];k=exact_maps(part.X_angle,e,map_config(conf));seen=[]
        pred,info,_=fit(part.X_angle,part.y,tr,va,e,k,conf,42,1,"cpu",epochs=2,epoch_callback=seen.append,record_initial=True)
        assert seen==[1,2] and pred["ideal"].shape==(4,3)
        hashes.append((info["parameter_count"],info["initial_state_sha256"]))
    assert hashes[0]==hashes[1]
