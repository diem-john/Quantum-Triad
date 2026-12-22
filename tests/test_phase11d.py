"""Trajectory-state algebra, no leakage, frozen noise, grouped summaries and CPU fit."""
import numpy as np
import pytest
from types import SimpleNamespace
from src.classical_baselines import Partition
from src.phase11_kernel import canonical_edges
from src.phase11d_kernel import (MODELS,COUPLING,LANDMARKS,RIDGE,states,angles,ideal_kernel,noisy_kernel,parity,
                                 landmark_bank,maps,transform,shot,whitening)
from src.phase11d_analysis import roster,tables,EPOCHS_PER_FOLD
from scripts.run_phase11d import bank_evidence,verify_bank

def fixture():
    x=np.random.default_rng(42).uniform(-2.9,2.9,(16,3,4,4)).astype(np.float32)
    y=np.tile([0,1,0],(len(x),1)).astype(np.uint8)
    p=Partition(x,x,y,np.array([f"s{i}" for i in range(len(x))]),np.array([f"x{i}" for i in range(len(x))]))
    e=canonical_edges(np.array([[0,1,1,2],[1,0,2,1]]),3)
    return p,e

def test_independent_dense_circuit_order_and_separability():
    p,_=fixture();x=p.X_angle[:2,0].astype(float)
    def kron(mats):
        q=np.array([[1.]])
        for m in mats:q=np.kron(q,m)
        return q
    z=np.diag([1.,-1.]);eye=np.eye(2)
    for coupling in (0.,COUPLING):
        a,b,c=angles(x,coupling)
        for j in range(len(x)):
            v=np.zeros(16,complex);v[0]=1
            for t in range(4):
                product=[]
                for w in range(4):
                    co,si=np.cos(a[j,t,w]/2),np.sin(a[j,t,w]/2)
                    ry=np.array([[co,-si],[si,co]])
                    rz=np.diag(np.exp(-.5j*b[j,t,w]*np.array([1,-1])))
                    product.append(rz@ry)
                v=kron(product)@v
                for w in range(4):
                    op=kron([z if k in (w,(w+1)%4) else eye for k in range(4)])
                    v=np.exp(-.5j*c[j,t,w]*np.diag(op))*v
            np.testing.assert_allclose(v,states(x,coupling)[j],atol=1e-12,rtol=0)
        # Even zero ZZ has a time-order-sensitive local circuit.
        assert np.max(abs(ideal_kernel(x,x[:,::-1],coupling).diagonal()-1))>1e-3
    # Product states factor across first wire vs remaining wires; interacting does not generally.
    assert np.linalg.svd(states(x,0.)[0].reshape(2,8),compute_uv=False)[1]<1e-12
    assert np.linalg.svd(states(x,COUPLING)[0].reshape(2,8),compute_uv=False)[1]>1e-4

def test_kernel_psd_frozen_noisy_map_and_shot_domain():
    p,_=fixture();v=p.X_angle.reshape(-1,4,4);x=v[:5];l=v[5:5+LANDMARKS]
    for coupling in (0.,COUPLING):
        w=ideal_kernel(l,l,coupling)
        np.testing.assert_allclose(w.diagonal(),1,atol=1e-12)
        white,eig=whitening(w);assert eig.min()>-1e-9
        np.testing.assert_allclose(white@(w+RIDGE*np.eye(LANDMARKS))@white,np.eye(LANDMARKS),atol=1e-10)
    assert parity(x,l)["passed"]
    progress=[];raw=noisy_kernel(x,l,chunk=2,on_chunk=lambda d,t:progress.append((d,t)))
    assert progress==[(2,5),(4,5),(5,5)] and raw.shape==(5,LANDMARKS)
    assert 0<=raw.min()<=raw.max()<=1
    np.testing.assert_array_equal(shot(raw,42,0,1),shot(raw,42,0,1))
    assert not np.array_equal(shot(raw,42,0,1),shot(raw,42,0,2))
    assert transform(raw,white).shape==(5,LANDMARKS)

def test_landmarks_and_whitening_are_fit_only():
    p,_=fixture();x=p.X_angle;tr=np.arange(10);va=np.arange(10,13)
    m,meta=maps(x,tr,va);changed=x.copy();changed[va]*=-1;changed[13:]=0
    other,new=maps(changed,tr,va)
    assert meta["landmark_indices"]==new["landmark_indices"]
    assert all(i in tr for i,j in meta["landmark_indices"])
    assert len(set(map(tuple,meta["landmark_indices"])))==LANDMARKS
    for k in MODELS:
        np.testing.assert_array_equal(m[k][tr],other[k][tr])
        assert np.isnan(m[k][13:]).all()
        assert meta["models"][k]==new["models"][k]
    assert np.all(m[MODELS[0]][tr]==0)
    assert np.linalg.norm(m[MODELS[-1]][va]-other[MODELS[-1]][va])>1e-4
    bus=np.array([1,2,3]);bank=bank_evidence(meta,p,bus,tr,va);verify_bank(bank,p,bus,tr,va)
    bank["landmark_indices"][0][0]=int(va[0])
    with pytest.raises(ValueError):verify_bank(bank,p,bus,tr,va)
    with pytest.raises(ValueError):maps(x,tr,tr)

def test_development_roster_and_paired_ap():
    p,_=fixture();fold=np.arange(len(p.y))//4;rr=roster()
    assert len(rr)==24 and EPOCHS_PER_FOLD==720
    assert len({(r["model"],r["id"],r["seed"]) for r in rr})==24
    q=np.random.default_rng(1).uniform(.05,.95,(len(rr),*p.y.shape))
    th=np.full((len(rr),4),.37)
    d=tables(q,p,fold,th,nboot=20)
    assert len(d["paired_storm_bootstrap"])==30 and len(d["paired_fold_deltas"])==24
    a=d["paired_storm_bootstrap"];row=a[(a.metric=="equal_fold_AP")&(a.profile=="ideal")].iloc[0]
    f=d["fold_summary"];s=f[(f.profile=="ideal")&(f.decision_policy=="default")].set_index("model")
    assert abs(row.delta-(s.loc[row.model,"AveragePrecision_mean"]-s.loc[row.control,"AveragePrecision_mean"]))<1e-12

def test_graph_training_capacity_and_frozen_scenarios():
    torch=pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    from src.phase11d_graph import Network,fit
    p,e=fixture();tr=np.arange(12);va=np.arange(12,16)
    cfg=dict(hidden=16,dropout=.1,lr=.001,weight_power=.5)
    m,meta=maps(p.X_angle,tr,va);hashes=[]
    for k in MODELS:
        called=[]
        q,info,art=fit(p.X_angle,p.y,tr,va,e,m[k],cfg,42,1,"cpu",epochs=2,save=True,epoch_callback=called.append)
        assert called==[1,2] and q["ideal"].shape==(4,3) and art["state_dict"]
        hashes.append((info["parameter_count"],info["initial_state_sha256"]))
    assert len(set(hashes))==1
    raw=noisy_kernel(p.X_angle[va].reshape(-1,4,4),np.array(meta["landmark_histories"])).reshape(4,3,LANDMARKS)
    noisy=transform(raw,np.array(meta["models"][MODELS[-1]]["whitening"]))
    a,_,_=fit(p.X_angle,p.y,tr,va,e,m[MODELS[-1]],cfg,42,1,"cpu",epochs=1,scenarios={"moderate":noisy})
    y=p.y.copy();y[va]=1-y[va]
    b,_,_=fit(p.X_angle,y,tr,va,e,m[MODELS[-1]],cfg,42,1,"cpu",epochs=1,scenarios={"moderate":noisy})
    for k in a:np.testing.assert_array_equal(a[k],b[k])

def test_worker_fit_and_verify_integration(tmp_path,monkeypatch):
    pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    import scripts.run_phase11d as runner
    from src.progress import ProgressReporter
    p,e=fixture();bus=np.arange(1,4);tr=np.arange(12);va=np.arange(12,16)
    # 3 inner folds cover the outer fit set. Each fit has 24 trajectories.
    inner=[(np.setdiff1d(tr,tr[i*4:(i+1)*4]),tr[i*4:(i+1)*4]) for i in range(3)]
    graph=dict(hidden=16,dropout=.1,lr=.001,weight_power=.5)
    git={"commit":"test-only","tracked_worktree_dirty":False}
    monkeypatch.setattr(runner,"clean_commit",lambda:git);monkeypatch.setattr(runner,"EPOCHS",1)
    monkeypatch.setattr(runner,"EPOCHS_PER_FOLD",24)
    a=SimpleNamespace(fold=0,threads=1,device="cpu",output_dir=tmp_path/"fold0")
    reporter=ProgressReporter(tmp_path/"progress.json",24)
    cfg=dict(threshold_seed=42);identity={"dataset_id":"synthetic_test"}
    runner.fit_outer(a,git,cfg,p,e,bus,[(tr,va)],np.zeros(len(p.y),int),identity,[graph],[inner],reporter)
    assert reporter.state.done==24 and reporter.state.stage=="done"
    m=runner.check(a.output_dir,identity,git,"outer_fold");assert m["prediction_runs"]==24
    selected,td,rt,noise=runner.verify_fold(a.output_dir,cfg,p,bus,tr,va,inner,graph)
    assert len(selected)==4 and len(td)==len(rt)==12 and noise["parity"]["passed"]
