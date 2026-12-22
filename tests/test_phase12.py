"""Production circuit, fit-only alignment, stratified availability, roster and fusion."""
import numpy as np
import pytest
from types import SimpleNamespace
from src.classical_baselines import Partition
from src.phase11_kernel import canonical_edges
from src.phase12_kernel import *
from src.phase12_analysis import *
from scripts.run_phase12 import scenarios,compare_meta

def fixture():
    rng=np.random.default_rng(42);x=rng.uniform(-2.9,2.9,(24,8,4,4)).astype(np.float32)
    y=np.tile([0,1,0,1,0,0,1,0],(len(x),1)).astype(np.uint8)
    p=Partition(x,x,y,np.array([f"s{i:02d}" for i in range(len(x))]),np.array([f"x{i:02d}" for i in range(len(x))]))
    e0=np.array([(i,i+1) for i in range(7)]+[(i+1,i) for i in range(7)]).T
    return p,canonical_edges(e0,8)

def test_physics_circuit_and_noise():
    p,e=fixture();x=p.X_angle[:4,0];l=p.X_angle[4:8,0]
    assert parity(x,l,BASE)["passed"]
    for n in (4,6,8):
        for ent in (False,True):
            s=state(x,BASE,ent,n)
            np.testing.assert_allclose((abs(s)**2).sum(1),1,atol=1e-12)
            k=fidelity(x,x,BASE,ent,n);assert np.linalg.eigvalsh(k).min()>-1e-9
    assert np.linalg.svd(state(x,BASE,False)[0].reshape(2,8),compute_uv=False)[1]<1e-12
    assert np.linalg.svd(state(x,BASE,True)[0].reshape(2,8),compute_uv=False)[1]>1e-4
    assert len(ops(x,BASE))==36 and sum(len(w)==2 for _,w,_ in ops(x,BASE))==16

def test_fit_only_and_equal_budget():
    p,e=fixture();tr=np.arange(12);va=np.arange(12,18)
    a,b,bank=prepare(p,tr,va,123,scaling=True)
    x=p.X_angle.copy();x[va]*=-1;y=p.y.copy();y[va]=1-y[va]
    other=Partition(x,x,y,p.storm_id,p.snapshot_id)
    aa,bb,bbank=prepare(other,tr,va,123,scaling=True)
    compare_meta(bank,bbank)
    for k in a:np.testing.assert_array_equal(a[k][tr],aa[k][tr])
    for k in b:
        np.testing.assert_array_equal(b[k][tr],bb[k][tr]);assert np.isnan(b[k][18:]).all()
    for f in FAMILIES:
        v=bank["models"][f];assert len(v["trace"])==TRIALS
        assert v["diagnostic"]["alignment"]>=v["trace"][0]["alignment"]-1e-12
    assert set(i for i,j in bank["alignment_indices"])<=set(tr)
    assert len(bank["scaling"])==3
    ma,mb,ap,raw,noise=noise_maps(p,va,bank,0)
    assert noise["parity"]["passed"] and ma.shape==(6,8,16) and mb.shape==(6,8,16)
    q=scenarios(a,b,ma,mb,ap,raw,bank,p,va,0,42,"quantum_ab")
    np.testing.assert_array_equal(q["a_moderate"][...,16:],b["quantum"][va])
    np.testing.assert_array_equal(q["b_moderate"][...,:16],a["quantum"][va])
    np.testing.assert_array_equal(q["ab_moderate_shots8192_r1"][...,:16],q["a_moderate_shots8192_r1"][...,:16])

def test_nested_label_availability_and_statistics():
    p,e=fixture();tr=np.arange(18);inn=[(np.setdiff1d(tr,b),b) for b in np.array_split(tr,3)]
    previous=set()
    for f in FRACTIONS:
        a,iv=storm_subset(p,tr,inn,f,0);assert previous<=set(a);previous=set(a)
        assert set(np.concatenate([b for _,b in iv]))==set(a)
        assert all(len(np.unique(p.y[i]))==2 and len(np.unique(p.y[j]))==2 for i,j in iv)
    assert FITS_PER_FOLD==174 and EPOCHS_PER_FOLD==5220
    assert len(roster(100))==102 and len(roster(25))==15
    y=p.y;fold=np.arange(len(y))//6;rng=np.random.default_rng(2)
    scores={f:rng.uniform(.01,.99,(len(roster(f)),*y.shape)) for f in FRACTIONS}
    th={f:np.full((len(roster(f)),4),.5) for f in FRACTIONS}
    t=tables(scores[25],p,fold,th[25],25,nboot=10)
    assert len(t["paired_storm_bootstrap"])==24
    c=curve(scores,th,p,fold,nboot=10)
    assert len(c)==24 and set(c.availability)=={25,50,75,100,"mean_low_three","mean_four_levels"}

def test_graph_matched_training():
    torch=pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    from src.phase12_graph import fit
    from scripts.run_phase12 import features,conf
    p,e=fixture();tr=np.arange(12);va=np.arange(12,18)
    a,b,bank=prepare(p,tr,va,321);base=dict(hidden=16,dropout=.1,lr=.001,weight_power=.5);hashes=[]
    for m in ("plain","classical_ab","quantum_ab","quantum_ab_fixed"):
        progress=[];q,info,_=fit(p.X_angle,p.y,tr,va,e,features(a,b,m),conf(base,m),42,1,"cpu",epochs=2,epoch_callback=progress.append)
        assert q["ideal"].shape==(6,8) and progress==[1,2];hashes.append((info["initial_state_sha256"],info["parameter_count"]))
    assert len(set(hashes))==1
