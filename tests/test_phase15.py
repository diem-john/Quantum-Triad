"""Matched data slots, robustness policy, registered roster and actual Torch check."""
import numpy as np
import pytest
from src.phase15_analysis import MODELS,LOW,FRACTIONS,roster,comparisons,PRIMARY,FITS_PER_FOLD,EPOCHS_PER_FOLD,REQUIRED
from scripts.run_phase15 import features,conf,scenarios
from types import SimpleNamespace

def maps():
    shape=(6,33,16)
    a={k:np.full(shape,v,np.float32) for k,v in [("zero",0),("quantum",1),("classical",2)]}
    b={k:np.full(shape,v,np.float32) for k,v in [("zero",0),("topo_quantum",3),("topo_poly",4),("topo_rbf",5),("topo_sep",6),("topo_linear",7)]}
    return a,b

def test_slots_and_noise_routing():
    a,b=maps();ix=np.array([0,2])
    na=np.full((2,33,16),8,np.float32);nb=np.full_like(na,9)
    for m in MODELS:
        av,b1,b2,mode,noisy=MODELS[m]
        f=features(a,b,m,ix,na,nb);assert f.shape==(2,33,48)
        np.testing.assert_array_equal(f[...,:16],na if av=="quantum" else a[av][ix])
        np.testing.assert_array_equal(f[...,16:32],nb if b1=="topo_quantum" else b[b1][ix])
        np.testing.assert_array_equal(f[...,32:],nb if b2=="topo_quantum" else b[b2][ix])
        assert conf({},m)==dict(mixture_policy=mode,noise_augmentation=noisy)
    assert np.array_equal(features(a,b,"pp"),features(a,b,"pp_noise"))
    assert np.array_equal(features(a,b,PRIMARY),features(a,b,"qp_noise"))
    assert MODELS["qp_equal"][:3]==MODELS[PRIMARY][:3]

def test_rosters_and_controls():
    assert FITS_PER_FOLD==246 and EPOCHS_PER_FOLD==7380
    assert [len(roster(f)) for f in FRACTIONS]==[27,27,27,186]
    for f in FRACTIONS:
        rr=roster(f);keys={(r["model"],r["seed"],r["id"]) for r in rr}
        assert len(keys)==len(rr)
        avail={(r["model"],r["profile"],r["shots"]) for r in rr}
        for m,p,s,c,cp,cs in comparisons(f):
            assert (m,p,s) in avail and (c,cp,cs) in avail
    assert set(REQUIRED)==set(MODELS)-{PRIMARY,"qp_noise","pp_noise"}
    assert not any(MODELS[m][-1] for m in LOW)

def test_real_torch_matched_training():
    torch=pytest.importorskip("torch")
    from src.phase15_graph import Network,fit
    from src.grid_geometry import fixed_edge_index
    from src.phase11_kernel import canonical_edges
    rng=np.random.default_rng(150);x=rng.uniform(-2,2,(6,33,4,4)).astype(np.float32)
    y=(rng.uniform(size=(6,33))>.65).astype(np.int64)
    a,b=maps();features0=features(a,b,PRIMARY)
    tr=np.arange(4);va=np.arange(4,6);e=canonical_edges(fixed_edge_index(),33)
    base=dict(hidden=8,dropout=.1,lr=.001,weight_power=.5)
    kw=dict(epochs=2,scenarios={"modified":features0[va]*.8},save=True)
    p,info,art=fit(x,y,tr,va,e,features0,conf(base,PRIMARY),42,1,"cpu",**kw)
    p2,i2,_=fit(x,y,tr,va,e,features0,conf(base,"qp_equal"),42,1,"cpu",**kw)
    p3,i3,_=fit(x,y,tr,va,e,features0,conf(base,"qp_noise"),42,1,"cpu",train_noise=features0[tr]*.8,**kw)
    assert info["initial_state_sha256"]==i2["initial_state_sha256"]==i3["initial_state_sha256"]
    assert info["parameter_count"]==i2["parameter_count"]==i3["parameter_count"]
    assert i3["noise_epochs"]==1 and info["noise_epochs"]==0
    assert np.all(i2["gate"]["ideal"]==.5)
    for z in (info,i2,i3):
        assert np.isfinite(z["gate"]["ideal"]).all()
        np.testing.assert_allclose(z["gate"]["ideal"],z["gate"]["modified"],atol=1e-6)
    assert p["ideal"].shape==p2["ideal"].shape==p3["ideal"].shape==y[va].shape
    assert art["epochs"]==2
