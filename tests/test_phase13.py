"""Fit-only residual target, strict nested grouping, matched grid and noise."""
import numpy as np
import pytest
from types import SimpleNamespace
from src.classical_baselines import Partition
from src.phase11_kernel import canonical_edges
from src.phase13_kernel import prepare,GRID,TRIALS,selected_head,predict,grid_predict
from src.phase13_analysis import *
from scripts.run_phase13 import split_groups,crossfit_for_inner,position,pos,model_grid,select_all,outer_predictions,noise_bank,base_scenarios

def fixture():
    rng=np.random.default_rng(13);x=rng.uniform(-2.9,2.9,(36,8,4,4)).astype(np.float32)
    y=np.tile([0,1,0,1,0,0,1,0],(len(x),1)).astype(np.uint8)
    p=Partition(x,x,y,np.array([f"s{i:02d}" for i in range(len(x))]),np.array([f"x{i:02d}" for i in range(len(x))]))
    e0=np.array([(i,i+1) for i in range(7)]+[(i+1,i) for i in range(7)]).T
    return p,canonical_edges(e0,8)

def test_strict_crossfit_scope():
    p,_=fixture();tr=np.arange(27);inn=[(np.setdiff1d(tr,b),b) for b in np.array_split(tr,3)]
    for frac in FRACTIONS:
        ft,inner,groups=split_groups(p,tr,inn,frac,0);ix=position(ft)
        deep=np.full((2,3,len(ft),8),np.nan,np.float32)
        for k,g in enumerate(groups):
            other=np.setdiff1d(ft,g)
            for a in range(2):deep[a,k,pos(ix,other)]=.1*(k+1)+a*.01
        for k,(it,iv) in enumerate(inner):
            cr=crossfit_for_inner(deep,ft,groups,k,it)
            for j in range(3):
                if j==k:continue
                l=next(i for i in range(3) if i not in (j,k))
                np.testing.assert_allclose(cr["q"][np.isin(it,groups[j])],.1*(l+1))
            # changing predictions generated using assessment group has no effect
            changed=deep.copy();changed[:,k]=.99
            for a,v in cr.items():np.testing.assert_array_equal(crossfit_for_inner(changed,ft,groups,k,it)[a],v)

def test_residual_alignment_fit_only_and_correction():
    p,_=fixture();tr=np.arange(24);va=np.arange(24,30);rng=np.random.default_rng(3)
    cross={a:rng.uniform(.1,.9,p.y[tr].shape).astype(np.float32) for a in ("q","c")}
    specs={m:MODELS[m] for m in ("q_a","q_a_res_quantum","q_a_res_rbf","q_a_res_sep","q_a_res_poly","q_a_label_quantum")}
    maps,bk,hh=prepare(p,tr,va,cross,123,specs)
    x=p.X_angle.copy();y=p.y.copy();x[va]*=-1;y[va]=1-y[va]
    changed=Partition(x,x,y,p.storm_id,p.snapshot_id)
    ma,bb,h2=prepare(changed,tr,va,cross,123,specs)
    from scripts.run_phase12 import compare_meta
    compare_meta(bk,bb);compare_meta(hh,h2)
    qi=np.array(bk["alignment_indices"]);lookup=position(tr)
    rr=p.y[qi[:,0],qi[:,1]]-cross["q"][pos(lookup,qi[:,0]),qi[:,1]]
    np.testing.assert_array_equal(bk["models"]["q_a_res_quantum"]["target_values"],rr)
    for m,meta in bk["models"].items():
        assert len(meta["trace"])==TRIALS
        assert meta["diagnostic"]["target_alignment"]>=meta["trace"][0]["alignment"]-1e-12
        pred=grid_predict(maps[m],cross["q"][:len(va)],hh[m])
        assert pred.shape==(len(GRID),len(va),8) and np.isfinite(pred).all()
        np.testing.assert_array_equal(pred[0],cross["q"][:len(va)])
    assert len(MODELS)==12 and FITS_PER_FOLD==72 and EPOCHS_PER_FOLD==2160
    assert len(roster(25))==36 and len(roster(100))==84

def test_grid_ties_and_statistics():
    p,_=fixture();tr=np.arange(27);groups=np.array_split(tr,3)
    base=np.tile(np.linspace(.1,.9,8),(len(tr),1));grid=np.stack([base]*len(GRID))
    choice,trace=select_grid(grid,p.y[tr],groups);assert choice==0
    rng=np.random.default_rng(7);fold=np.arange(len(p.y))//9
    scores={f:rng.uniform(.01,.99,(len(roster(f)),*p.y.shape)) for f in FRACTIONS}
    th={f:np.full((len(roster(f)),4),.5) for f in FRACTIONS}
    t=tables(scores[25],p,fold,th[25],25,nboot=10)
    assert len(t["paired_storm_bootstrap"])==len(comparisons(25))*6
    c=curve(scores,th,p,fold,nboot=10);assert len(c)==len(REQUIRED)*6

def test_real_base_fit_and_noise():
    pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    from src.phase12_graph import fit
    from scripts.run_phase13 import a_maps
    from src.phase12_kernel import noise_maps
    p,e=fixture();tr=np.arange(24);va=np.arange(24,30);cfg=dict(hidden=16,dropout=.1,lr=.001,weight_power=.5,adaptive=True)
    features=a_maps(p,tr,va);h=[]
    for a in ("q","c"):
        q,info,_=fit(p.X_angle,p.y,tr,va,e,features[a],cfg,42,1,"cpu",epochs=2)
        assert q["ideal"].shape==(6,8);h.append((info["initial_state_sha256"],info["parameter_count"]))
    assert len(set(h))==1
    rng=np.random.default_rng(42)
    cross={a:rng.uniform(.1,.9,p.y[tr].shape).astype(np.float32) for a in ("q","c")}
    maps,bk,hh=prepare(p,tr,va,cross,123,MODELS)
    nb=noise_bank(bk);noise=noise_maps(p,va,nb,0)
    sc,bs=base_scenarios(noise,nb,p,va,0,42)
    base={a:cross[a][:len(va)] for a in ("q","c")};nbase={k:base["q"] for k in sc}
    sel={m:dict(choice=1) for m in MODELS}
    q=outer_predictions(base,nbase,bs,maps,hh,sel,100)
    assert set(q)=={(r["model"],r["id"]) for r in roster(100)}
    assert all(v.shape==(6,8) and np.isfinite(v).all() for v in q.values())
