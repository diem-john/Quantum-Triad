"""Gate 10 synthetic tests; never infer on the actual held-out data in CI."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from scripts import run_phase9 as p9
from scripts import run_phase10 as r
from src.classical_baselines import Partition, evaluate_scores
from src.phase9_conformal import (
    MODELS, SEEDS, METHODS, QUANTUM, CASES, shot_seed, diagnostics, calibrate,
)
from src.phase10_analysis import (
    key, roster_for, calibrator_index, run_metrics, paired_bootstrap, weighted_sets, summarize, POINT,
)


@pytest.fixture
def protocol():
    _,sel=p9.accepted(p9.read_json(p9.GATE))
    roster=p9.score_roster(sel)
    x=np.zeros((5,3,4,4),np.float32);y=np.tile([0,1,0],(5,1)).astype(np.uint8)
    groups=np.array(["a","a","b","b","c"])
    part=Partition(x,x,y,groups,np.array([f"c{i}" for i in range(5)]))
    rng=np.random.default_rng(42)
    scores=rng.uniform(.05,.95,(48,*y.shape)).astype(np.float32)
    fits=[{**rr,**calibrate(p,y,groups,m)} for p,rr in zip(scores,roster) for m in METHODS]
    return sel,roster,part,scores,fits


def test_gate_and_domain_separation(protocol):
    _,roster,_,_,fits=protocol
    gate=r.read_json(r.GATE)
    assert gate["status"]=="approved" and gate["partitions"]["test"]["shot_domain"]==9002
    assert gate["partitions"]["danas"]["shot_domain"]==9003
    index=calibrator_index(fits,roster)
    assert len(index)==96
    for name in ("test","danas"):
        actual=roster_for(roster,name)
        assert len(actual)==48 and all(z["partition"]==name for z in actual)
        assert len(roster_for(roster,name,42))==16
        for orig,record in zip(roster,actual):
            assert record["original_threshold"]==orig["original_threshold"]
            assert record["checkpoint_sha256"]==orig["checkpoint_sha256"]
            if orig["shots"]:
                assert record["shot_sampling_seed"]==shot_seed(orig["seed"],name)
                assert record["shot_sampling_seed"]!=orig["shot_sampling_seed"]
    assert shot_seed(42,"test")!=shot_seed(42,"danas")
    with pytest.raises(ValueError):roster_for(roster,"train")
    with pytest.raises(ValueError):calibrator_index(fits[:-1],roster)
    changed=[dict(f) for f in fits];changed[0]["original_threshold"]=-1
    with pytest.raises(ValueError):calibrator_index(changed,roster)


def test_fixed_q_used_and_no_test_recalibration(protocol):
    _,roster,part,scores,fits=protocol
    index=calibrator_index(fits,roster)
    rr=roster_for(roster,"test")
    a,b,c,d=run_metrics(scores,part,rr,index)
    assert (len(a),len(b),len(c),len(d))==(96,96,288,288)
    row=b.iloc[0]; f=index[*key(rr[0]),row.method]
    assert row.q_hat==f["q_hat"]
    assert row.label_coverage==diagnostics(scores[0],part.y,part.storm_id,f["q_hat"])["label_coverage"]
    assert a.iloc[1].threshold==rr[0]["original_threshold"]
    agg=summarize(a,POINT,["partition","model","profile","shots","policy"])
    # 3 seed-level values, never 9 pseudo-independent shot replicates.
    assert (agg["AveragePrecision_count"]==3).all()


def test_weighted_sets_matches_resampled_storms(protocol):
    _,_,part,scores,_=protocol
    p=scores[0];groups=np.repeat(np.unique(part.storm_id,return_inverse=True)[1],3)
    weights=np.array([[1,1,1],[2,0,1]])
    z=weighted_sets(p,part.y,groups,weights,.75)
    from src.phase10_analysis import BOOT_SET
    for j,w in enumerate(weights):
        ix=[];ids=[]
        for g,n in enumerate(w):
            for i in range(n):
                take=np.flatnonzero(part.storm_id==["a","b","c"][g])
                ix.extend(take);ids.extend([f"{g}_{i}"]*len(take))
        d=diagnostics(p[ix],part.y[ix],np.array(ids),.75)
        np.testing.assert_allclose(z[j],[d[m] for m in BOOT_SET])


def test_bootstrap_matches_paired_point_metrics(protocol):
    _,roster,part,scores,fits=protocol
    rr=roster_for(roster,"test");index=calibrator_index(fits,roster)
    result=paired_bootstrap(scores,part,rr,index,n_boot=12)
    assert len(result)==2*6*3*12 and result.ci_defined.all()
    a,_,_,_=run_metrics(scores,part,rr,index)
    for row in result[result.method=="point"].itertuples():
        def mean(model,profile,shots):
            v=a[(a.model==model)&(a.profile==profile)&(a.shots==shots)&(a.policy=="validation_selected")]
            return v.groupby("seed")[row.metric].mean().mean()
        assert row.delta==pytest.approx(mean(row.model,row.profile,row.shots)-mean(row.control,"ideal",0))
    with pytest.raises(ValueError):paired_bootstrap(scores,part,roster_for(roster,"danas"),index,12)


def test_seed_file_alignment_and_manifest(protocol,tmp_path,monkeypatch):
    _,roster,part,scores,_=protocol
    args=SimpleNamespace(seed=42,output_dir=tmp_path/"s42")
    gi={"commit":"fixture","tracked_worktree_dirty":False}
    monkeypatch.setattr(r,"clean_commit",lambda:gi)
    parts={p:part for p in r.PARTS};stamps={p:np.arange(len(part.y)) for p in r.PARTS}
    bus=np.arange(1,4)
    replay=[dict(seed=42,model=m,score_max_abs_error=0.,ap_max_abs_error=0.,
                 boundary_disagreements={"default":0,"validation_selected":0}) for m in MODELS]
    ids={"dataset_id":"fixture"}
    r.write_seed(args,gi,ids,parts,stamps,bus,roster,{p:scores[:16] for p in r.PARTS},replay,
                 pd.DataFrame({"x":[1]}),pd.DataFrame({"x":[1]}))
    r.check_manifest(args.output_dir,"seed_inference",ids)
    np.testing.assert_array_equal(r.read_scores(args.output_dir,"test",part,bus,stamps["test"],16),scores[:16])
    with pytest.raises(ValueError):r.read_scores(args.output_dir,"test",part,bus[::-1],stamps["test"],16)
    with pytest.raises(FileExistsError):r.write_seed(args,gi,ids,parts,stamps,bus,roster,
        {p:scores[:16] for p in r.PARTS},replay,pd.DataFrame({"x":[1]}),pd.DataFrame({"x":[1]}))
    (args.output_dir/"test_roster.json").write_text("[]")
    with pytest.raises(ValueError):r.check_manifest(args.output_dir,"seed_inference",ids)


def test_heldout_feature_map_preserves_phase9_gate():
    from src.phase5d_optimization import feature_pair
    rng=np.random.default_rng(1)
    a=rng.uniform(-2,2,(3,4,4,4)).astype(np.float32)
    x=Partition(a,a,np.zeros((3,4),int),np.array(["t","u","v"]),np.array(["1","2","3"]))
    v=Partition(a,a,x.y,np.array(["a","b","c"]),np.array(["4","5","6"]))
    _,_,meta=feature_pair("qstgnn_angle_a",x,v,[1]*4,42,2,False)
    ideal=p9._frozen_feature_map(a,meta,42,CASES[0],"test")
    np.testing.assert_allclose(ideal,p9.feature_map(a,meta,42,CASES[0]),atol=1e-6,rtol=0)
    # Exact same frozen circuit, independent partition-specific shot stream.
    a1=p9._frozen_feature_map(a,meta,42,CASES[2],"test")
    a2=p9._frozen_feature_map(a,meta,42,CASES[2],"danas")
    assert not np.array_equal(a1,a2)
    with pytest.raises(ValueError):p9.feature_map(a,meta,42,CASES[0],"test")
