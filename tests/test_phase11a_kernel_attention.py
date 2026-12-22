"""Synthetic contract tests; no original validation/test model predictions."""
import numpy as np
import pandas as pd
import pytest
from src.phase11_kernel import (
    canonical_edges,ideal_edges,separable_edges,noisy_edges,shot_edges,fold_rbf,parity_probe,
    MODELS,CONDITIONS,FLOOR,SEEDS
)
from src.phase5b_screen import b_state,product_kernel
from src.phase5c_features import B
from src.phase11_analysis import analysis,roster
from src.classical_baselines import Partition


def fixture():
    x=np.random.default_rng(3).uniform(-np.pi,np.pi,(5,3,4,4)).astype(np.float32)
    edges=canonical_edges(np.array([[0,1,1,2],[1,0,2,1]]),3)
    return x,edges


def test_exact_edge_fidelity_and_order():
    x,e=fixture();p=ideal_edges(x,e);z=separable_edges(x,e)
    assert p.shape==z.shape==(5,4,7)
    for a,b in zip(*e):
        j=np.flatnonzero((e[0]==a)&(e[1]==b))[0]
        u=b_state(x[:,a].reshape(-1,4),B);v=b_state(x[:,b].reshape(-1,4),B)
        truth=abs((u*v.conj()).sum(-1))**2
        np.testing.assert_allclose(p[...,j].ravel(),truth,atol=1e-6)
        truth=np.diag(product_kernel(x[:,a].reshape(-1,4),x[:,b].reshape(-1,4),B["span"]))
        np.testing.assert_allclose(z[...,j].ravel(),truth,atol=1e-6)
    assert np.all(p[...,e[0]==e[1]]==1)
    assert np.max(abs(p-z))>1e-5
    with pytest.raises(ValueError):canonical_edges(np.array([[0],[1]]),3)


def test_noisy_parity_and_shots():
    x,e=fixture();assert parity_probe(x,e)["passed"]
    p=noisy_edges(x,e)
    assert p.shape==(5,4,7) and np.all((p>=0)&(p<=1))
    np.testing.assert_array_equal(shot_edges(p,e,42,1),shot_edges(p,e,42,1))
    assert not np.array_equal(shot_edges(p,e,42,1),shot_edges(p,e,42,2))
    assert np.all(shot_edges(p,e,42,1)[...,e[0]==e[1]]==1)


def test_fold_rbf_scaling_does_not_use_assessment():
    x,e=fixture();r,meta=fold_rbf(x,e,np.array([0,1,2]))
    y=x.copy();y[3:]=0
    r2,meta2=fold_rbf(y,e,np.array([0,1,2]))
    assert meta==meta2
    np.testing.assert_allclose(r[:3],r2[:3])


def test_oof_summary_and_bootstrap(tmp_path):
    n=12;y=np.tile([0,1,0],(n,1));x=np.zeros((n,3,4,4),np.float32)
    groups=np.array([f"s{i//2}" for i in range(n)])
    p=Partition(x,x,y,groups,np.array([f"v{i}" for i in range(n)]))
    scores=np.random.default_rng(8).uniform(.05,.95,(len(roster()),n,3))
    folds=np.array([i//2%4 for i in range(n)])
    frames=analysis(scores,p,folds,n_boot=30)
    assert len(frames["oof_metrics"])==24 and len(frames["fold_metrics"])==96
    assert len(frames["paired_storm_bootstrap"])==10
    assert (frames["oof_summary"]["AveragePrecision_count"]==3).all()
    for name,df in frames.items():
        fp=tmp_path/f"{name}.csv";df.to_csv(fp,index=False)
        pd.testing.assert_frame_equal(pd.read_csv(fp,float_precision="round_trip"),df,check_dtype=False,
                                     check_exact=False,rtol=0,atol=1e-12)
    folds[0]=3
    with pytest.raises(ValueError):analysis(scores,p,folds,n_boot=10)


def test_kernel_attention_exact_prior_masks_and_gradient():
    torch=pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    from src.phase11_graph import KernelSpatialAttention
    _,e=fixture();g=KernelSpatialAttention(2,1,3,e,0.)
    with torch.no_grad():
        g.projection.weight.copy_(torch.eye(2));g.att_src.zero_();g.att_dst.zero_()
    x=torch.tensor([[[[1.,0.],[0.,1.],[1.,1.]]]],requires_grad=True)
    k=torch.ones((1,1,len(e[0])))
    k[0,0,np.flatnonzero((e[0]==0)&(e[1]==1))[0]]=.25
    o,a=g(x,k,return_attention=True)
    np.testing.assert_allclose(a.detach().numpy().sum(-1),1,atol=1e-7)
    assert a[0,0,0,0,2]==0 # no physical 2->0
    expect=(FLOOR+(1-FLOOR)*.25)/(2+FLOOR+(1-FLOOR)*.25)
    assert float(a[0,0,0,1,0].detach())==pytest.approx(expect,abs=1e-6)
    _,plain=g(x,torch.ones_like(k),return_attention=True)
    assert float(plain[0,0,0,1,0].detach())==pytest.approx(1/3)
    o.sum().backward();assert torch.isfinite(x.grad).all()


def test_fixed_epoch_assessment_labels_not_used():
    torch=pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    from src.phase11_graph import fit_fold
    x,e=fixture();y=np.tile([0,1,0],(len(x),1)).astype(np.uint8)
    tr=np.arange(3);va=np.arange(3,5);k=ideal_edges(x,e)
    cfg=dict(conv_out=4,gat_heads=1,lstm_hidden=4,dropout=0.,batch_size=2,learning_rate=.001,weight_decay=.0001,epochs=2)
    p,_,h,_,info=fit_fold(x,y,tr,va,e,k,{"moderate":noisy_edges(x,e)},cfg,42,1,"cpu")
    changed=y.copy();changed[va]=1-changed[va]
    q,_,h2,_,info2=fit_fold(x,changed,tr,va,e,k,{},cfg,42,1,"cpu")
    assert len(h)==len(h2)==2 and info["parameter_count"]==info2["parameter_count"]
    np.testing.assert_allclose(p["ideal"],q["ideal"],atol=1e-6,rtol=0)
