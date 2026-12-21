"""Conformal rank, frozen feature application, and calibration-only artifact replay."""
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from src.phase9_conformal import *
from src.classical_baselines import Partition
from scripts import run_phase9 as r

def test_accepted_8c_selection():
    _,s=r.accepted(r.read_json(r.GATE))
    roster=r.score_roster(s)
    assert len(roster)==48
    assert len({(x["seed"],x["model"],x["id"]) for x in roster})==48
    assert len({shot_seed(seed,p) for seed in SEEDS for p in DOMAINS})==9

def test_rank_and_storm_max():
    y=np.ones((14,2),int);p=np.repeat(np.linspace(.9,.1,14)[:,None],2,axis=1)
    storms=np.array([f"s{i}" for i in range(14)])
    b=calibrate(p,y,storms,"pooled_bus")
    g=calibrate(p,y,storms,"storm_max")
    assert g["rank"]==14 and g["q_hat"]==pytest.approx(.9)
    assert b["calibration_units"]==28 and b["rank"]==27
    assert calibrate(p[:3],y[:3],storms[:3],"storm_max")["q_hat"]==1.
    assert diagnostics(p,y,storms,g["q_hat"])["simultaneous_storm_coverage"]==1
    loo,rows=leave_one_storm_out(p,y,storms,"storm_max")
    assert len(rows)==14 and loo["simultaneous_storm_coverage"]==pytest.approx(13/14)

def test_binary_sets_inclusive_and_empty():
    a=prediction_sets(np.array([.2,.5,.8]),.2)
    np.testing.assert_array_equal(a,[[True,False],[False,False],[False,True]])
    np.testing.assert_array_equal(prediction_sets(np.array([.2,.5,.8]),1),np.ones((3,2),bool))
    with pytest.raises(ValueError):prediction_sets([1.1],.9)

def fixture(n,prefix,seed=9):
    rng=np.random.default_rng(seed);x=rng.uniform(-2,2,(n,4,4,4)).astype(np.float32)
    y=(x[:,:,0,0]>0).astype(np.uint8);ids=np.array([f"{prefix}{i}" for i in range(n)])
    return Partition(x,x,y,ids,ids)

@pytest.mark.parametrize("base",["stgnn_angle","stgnn_angle_sine","stgnn_rbf32","qstgnn_angle_a"])
def test_frozen_map_matches_original_feature_pair(base):
    from src.phase5d_optimization import feature_pair
    tr,ca=fixture(6,"t"),fixture(3,"c",10)
    _,original,meta=feature_pair(base,tr,ca,[1]*4,42,2,False)
    np.testing.assert_allclose(r.feature_map(ca.X_angle,meta,42,CASES[0]),original,rtol=0,atol=1e-6)
    np.testing.assert_allclose(r.feature_map(ca.X_angle,meta,42,CASES[0],"validation_replay"),original,rtol=0,atol=1e-6)
    with pytest.raises(ValueError):r.feature_map(ca.X_angle,meta,42,CASES[0],"test")

def test_artifact_roundtrip(tmp_path,monkeypatch):
    _,sel=r.accepted(r.read_json(r.GATE));roster=r.score_roster(sel)
    rng=np.random.default_rng(8)
    # Same approved geometry/counts, synthetic labels and scores; no actual test/calibration data.
    x=np.zeros((83,33,4,4),np.float32);y=np.zeros((83,33),np.uint8);y.ravel()[:207]=1
    cal=Partition(x,x,y,np.array([f"s{i%14}" for i in range(83)]),np.array([f"v{i}" for i in range(83)]))
    scores=rng.uniform(.01,.99,(48,83,33)).astype(np.float32)
    args=SimpleNamespace(output_dir=tmp_path/"out");git={"commit":"fixture","tracked_worktree_dirty":False}
    monkeypatch.setattr(r,"clean_commit",lambda:git)
    gate=r.read_json(r.GATE);identity={"dataset_id":gate["dataset_id"]}
    replay=[dict(model=m,seed=s,score_max_abs_error=0.,ap_max_abs_error=0.,boundary_disagreements={"default":0,"validation_selected":0}) for m in MODELS for s in SEEDS];bus=np.arange(1,34)
    r.save(args,git,cal,bus,identity,gate,sel,scores,replay,pd.DataFrame({"elapsed_seconds":[0.]}))
    r.verify_run(args.output_dir,cal,bus,identity,sel)
    s=r.read_json(args.output_dir/"summary.json")
    assert s["score_runs"]==48 and s["calibrators"]==96 and s["diagnostic_rows"]==192 and s["leave_one_storm_out_rows"]==1344

@pytest.mark.parametrize("width",[4,8,32])
def test_frozen_graph_replay(width,tmp_path):
    torch=pytest.importorskip("torch");pytest.importorskip("torch_geometric")
    from src.stgnn import SpatiotemporalGNN
    from src.phase3_graph import normalize_train_validation
    from src.classical_baselines import score_outputs
    from src.phase2_data import sha256_file
    rng=np.random.default_rng(6);tr=rng.uniform(-1,1,(6,4,4,width)).astype(np.float32)
    x=rng.uniform(-1,1,(3,4,4,width)).astype(np.float32)
    _,xn,sc=normalize_train_validation(tr,x)
    val=fixture(3,"v");arch=dict(in_channels=width,seq_len=4,conv_out=4,gat_heads=1,lstm_hidden=4,dropout=.2)
    net=SpatiotemporalGNN(**arch);net.eval();edges=torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]])
    name=MODELS[0];case=dict(params=dict(batch_size=2));meta=dict(model="fixture")
    device=torch.device("cpu")
    with torch.no_grad():orig=np.concatenate([net(torch.from_numpy(xn[i:i+2]),edges).numpy() for i in range(0,len(xn),2)])
    fit=dict(scores=orig,score_kind="probability",default_threshold=.5,fit_seconds=0.,validation_inference_seconds=0.,balance_policy="fixture")
    res,pred,_=score_outputs(name,fit,val,np.arange(1,5))
    res.update(seed=42,case=case,feature_transform=meta,input_channels=width,graph_runtime=dict(best_epoch=1,parameter_count=sum(p.numel() for p in net.parameters())))
    folder=tmp_path/"models"/name;folder.mkdir(parents=True);p=folder/"model.pt"
    torch.save(dict(seed=42,phase5d_case=case,feature_transform=meta,representation=name,architecture=arch,best_epoch=1,
        state_dict=net.state_dict(),scaler_mean=torch.tensor(sc.mean_),scaler_scale=torch.tensor(sc.scale_)),p)
    pred.to_csv(folder/"validation_predictions.csv",index=False)
    f=r.frozen_graph(tmp_path,res,dict(checkpoint_sha256=sha256_file(p),threshold=res["validation_selected"]["threshold"]),device)
    out=r.predict(f,x,edges,device);np.testing.assert_allclose(out,orig,atol=1e-6,rtol=0)
    r.check_ideal(tmp_path,res,out,val,np.arange(1,5))
