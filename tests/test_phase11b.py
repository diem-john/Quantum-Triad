"""Discriminative fidelity, nested grouped split and matched graph contracts."""
import json
import numpy as np
import pytest
from src.phase11_kernel import canonical_edges,ideal_edges,MODELS
from src.phase11b_kernel import exact_maps,noisy_maps,parity,shot_maps,rbf_maps,parameters
from src.phase11b_analysis import threshold,selected_metrics,roster,fixed,map_config,enqueue_params,suggest
from src.classical_baselines import Partition
from src.phase5_diagnostics import group_folds
from scripts.run_phase11b import inner_folds,inner_evidence

def fixture():
    x=np.random.default_rng(19).uniform(-2.9,2.9,(12,3,4,4)).astype(np.float32)
    e=canonical_edges(np.array([[0,1,1,2],[1,0,2,1]]),3)
    y=np.tile([0,1,0],(len(x),1)).astype(np.uint8)
    p=Partition(x,x,y,np.array([f"s{i}" for i in range(len(x))]),np.array([f"x{i}" for i in range(len(x))]))
    return x,e,p

def test_original_and_reuploaded_fidelity():
    x,e,_=fixture()
    c=dict(span="half",coupling=.25,depth=1,feature_scale=[1,1,1,1])
    np.testing.assert_allclose(exact_maps(x,e,c)[0],ideal_edges(x,e),atol=1e-7,rtol=0)
    for d in (1,2):
        c=dict(span="full",coupling=1.5,depth=d,feature_scale=[2,1,2,1])
        assert parity(x,e,c)["passed"]
        m=exact_maps(x,e,c)
        assert m[0].shape==(12,4,7) and m[1].shape==(12,3,4)
        assert np.all(m[0][...,e[0]==e[1]]==1) and np.all(m[1][...,-1]==1)
        p=noisy_maps(x[:2],e,c)
        assert np.all(p[0][...,e[0]==e[1]]<1) and np.all(p[1][...,-1]<1)
        for a,b in zip(shot_maps(p,42,0,1),shot_maps(p,42,0,1)):np.testing.assert_array_equal(a,b)
        assert any(not np.array_equal(a,b) for a,b in zip(shot_maps(p,42,0,1),shot_maps(p,42,0,2)))

def test_zero_coupling_reupload_closed_form():
    x,e,_=fixture();c=dict(span="full",coupling=0.,depth=2,feature_scale=[2,2,1,1])
    theta,_=parameters(x.reshape(-1,4),c);theta=theta.reshape(x.shape)
    a,b=e
    truth=np.prod(np.cos(c["depth"]*(theta[:,a]-theta[:,b])/2)**2,axis=-1).transpose(0,2,1)
    truth_t=np.prod(np.cos(c["depth"]*(theta-theta[:,:,-1:])/2)**2,axis=-1)
    m=exact_maps(x,e,c)
    np.testing.assert_allclose(m[0],truth,atol=1e-6,rtol=0)
    np.testing.assert_allclose(m[1],truth_t,atol=1e-6,rtol=0)

def test_inner_storm_split_and_rbf_fold_fit():
    x,e,p=fixture();outer=group_folds(p,dict(folds=4,fold_seed=42))
    for f,(tr,va) in enumerate(outer):
        inn=inner_folds(p,tr,dict(inner_folds=3,inner_fold_seed_base=11020),f)
        for a,b in inn:
            assert (set(a)|set(b))==set(tr) and not (set(a)&set(b))
            assert not set(p.storm_id[a])&set(p.storm_id[b])
            assert not (set(a)|set(b))&set(va)
        assert len(inner_evidence(p,inn))==3
        x2=x.copy();x2[va]=0
        for a,b in zip(rbf_maps(x,e,tr,1/32),rbf_maps(x2,e,tr,1/32)):
            np.testing.assert_allclose(a[tr],b[tr])

def test_threshold_uses_inner_scores_and_preserves_ranking():
    _,_,p=fixture();q=np.random.default_rng(12).uniform(.05,.95,p.y.shape)
    t,f=threshold(p.y,q)
    assert 0<=t<=1 and 0<=f<=1
    s=np.stack([q]*len(roster()))
    d1,_=selected_metrics(s,p,np.arange(12)%4,np.full((24,4),.5))
    d2,_=selected_metrics(s,p,np.arange(12)%4,np.full((24,4),t))
    for k in ("AveragePrecision","AUROC","Brier"):np.testing.assert_array_equal(d1[k],d2[k])

def test_equal_trial_budget_and_fixed_candidate():
    optuna=pytest.importorskip("optuna")
    from pathlib import Path
    c=json.loads((Path(__file__).resolve().parents[1]/"configs/approved_phase11b.json").read_text())
    for m in MODELS:
        s=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=1,n_startup_trials=4))
        s.enqueue_trial(enqueue_params(c,m))
        for i in range(c["trials_per_model_fold"]):
            t=s.ask();p=suggest(t,c,m)
            if i==0:assert p==fixed(c,m)
            if m!=MODELS[-1]:assert p["coupling"]==0.
            assert p["hidden"] in c["hidden"]
            s.tell(t,float(i))
        assert len(s.trials)==12 and s.best_trial.number==11

def test_graph_kernel_attention_and_fit_isolation():
    torch=pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    from src.phase11b_graph import Network,fit
    x,e,p=fixture()
    c=fixed({},MODELS[-1]);cfg={**c,"temporal_strength":5,"spatial_strength":20,"dropout":0.}
    m=exact_maps(x,e,map_config(cfg))
    net=Network(e,3,cfg)
    tx=torch.tensor(x[:2].transpose(0,1,3,2).copy())
    sp,tm=[torch.tensor(v[:2]) for v in m]
    v=net(tx,sp,tm);assert v.shape==(2,3) and torch.isfinite(v).all()
    v.sum().backward();assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters())
    tr=np.arange(8);va=np.arange(8,12)
    a,_,_=fit(x,p.y,tr,va,e,m,cfg,42,1,"cpu",epochs=2)
    changed=p.y.copy();changed[va]=1-changed[va]
    b,_,_=fit(x,changed,tr,va,e,m,cfg,42,1,"cpu",epochs=2)
    np.testing.assert_allclose(a["ideal"],b["ideal"],atol=1e-6,rtol=0)

def test_selection_recomputed_from_inner_scores(tmp_path):
    import pandas as pd
    from sklearn.metrics import average_precision_score
    from scripts.run_phase11b import verify_selection
    _,_,p=fixture()
    cfg=dict(inner_folds=3,inner_fold_seed_base=11020,trials_per_model_fold=2)
    tr,_=group_folds(p,dict(folds=4,fold_seed=42))[0]
    inn=inner_folds(p,tr,cfg,0);ix={k:i for i,k in enumerate(tr)}
    scores=[];rows=[];best={}
    for m in MODELS:
        q=(.15+.7*p.y[tr]).astype(np.float32);scores.append(q)
        aps=[float(average_precision_score(p.y[v].ravel(),q[[ix[k] for k in v]].ravel())) for _,v in inn]
        c=fixed(cfg,m);t,f=threshold(p.y[tr],q)
        best[m]=dict(trial=0,config=c,mean_inner_AP=float(np.mean(aps)),inner_fold_AP=aps,inner_threshold=t,inner_F2=f)
        for j in range(2):
            for k,ap in enumerate(aps):rows.append(dict(model=m,trial=j,inner_fold=k,AP=ap if j==0 else .2,config_json=json.dumps(c)))
    (tmp_path/"selected.json").write_text(json.dumps(best))
    (tmp_path/"inner_folds.json").write_text(json.dumps(inner_evidence(p,inn)))
    pd.DataFrame(rows).to_csv(tmp_path/"trials.csv",index=False)
    np.savez_compressed(tmp_path/"inner_selected_scores.npz",scores=np.stack(scores),snapshot_id=p.snapshot_id[tr],labels=p.y[tr])
    s,t=verify_selection(tmp_path,cfg,p,tr,inn);assert len(s)==4 and len(t)==24
    best[MODELS[-1]]["inner_threshold"]=.123
    (tmp_path/"selected.json").write_text(json.dumps(best))
    with pytest.raises(ValueError):verify_selection(tmp_path,cfg,p,tr,inn)
