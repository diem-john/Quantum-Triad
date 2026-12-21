"""Exact B compute/uncompute algebra, independent reference and sampling."""
import numpy as np
import pytest
from src.phase8b_noise import (MODELS,SEEDS,profiles,conditions,survival,direct_probabilities,reference_probs,
    forward_density,inverse_effect,effect_physicality,physicality,sample_survival,ZERO)

X=np.random.default_rng(81).uniform(-np.pi,np.pi,(7,4))
L=np.random.default_rng(82).uniform(-np.pi,np.pi,(7,4))

def test_roster():
    assert len(profiles())==5 and len(conditions())==17
    assert len({c["id"] for c in conditions()})==17
    assert len(MODELS)*len(SEEDS)*len(conditions())==153

@pytest.mark.parametrize("name",list(profiles()))
def test_adjoint_survival_matches_full_circuit(name):
    r=profiles()[name]
    p=survival(X,L,r,chunk=3,force_density=True)
    direct=direct_probabilities(X,L,r)
    np.testing.assert_allclose(p.diagonal(),direct[:,0],atol=1e-12,rtol=0)
    np.testing.assert_allclose(p,survival(X,L,r,chunk=5),atol=1e-12,rtol=0)
    physicality(forward_density(X,r));effect_physicality(inverse_effect(L,r))
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1

def test_ideal_self_fidelity_and_noisy_not_state_overlap():
    np.testing.assert_allclose(survival(X,X,ZERO).diagonal(),1,atol=1e-12)
    rates=profiles()["moderate"]
    p=survival(X,X,rates)
    hs=np.sum(abs(forward_density(X,rates))**2,axis=(1,2))
    assert np.max(abs(p.diagonal()-hs))>1e-4
    assert np.max(abs(p.diagonal()-1))>1e-4

@pytest.mark.parametrize("name",list(profiles()))
def test_independent_pennylane_full_joint(name):
    pytest.importorskip("pennylane")
    r=profiles()[name]
    actual=direct_probabilities(X[:2],L[:2],r)
    ref=reference_probs(X[:2],L[:2],r)
    np.testing.assert_allclose(actual,ref,rtol=0,atol=1e-8)
    np.testing.assert_allclose(survival(X[:2],L[:2],r).diagonal(),ref[:,0],rtol=0,atol=1e-8)

def test_shots_independent_and_repeatable():
    p=np.full((100,32),.5)
    a=sample_survival(p,42,"moderate",2048,1)
    b=sample_survival(p,42,"moderate",8192,1)
    np.testing.assert_array_equal(a,sample_survival(p,42,"moderate",2048,1))
    assert not np.array_equal(a,sample_survival(p,42,"moderate",2048,2))
    assert not np.array_equal(a[:,0],a[:,1])
    np.testing.assert_allclose(a*2048,np.round(a*2048))
    assert np.mean((b-p)**2)<np.mean((a-p)**2)
    np.testing.assert_array_equal(sample_survival(np.array([[0.,1.]]),42,"ideal",2048,1),[[0.,1.]])


def test_original_threshold_ties_roundtrip(tmp_path):
    from src.classical_baselines import Partition,score_outputs
    from scripts.run_phase8b import check_ideal
    name=MODELS[2]
    x=np.zeros((2,4,4,4),np.float32)
    scores=np.full((2,4),np.float32(.46159884),np.float32)
    y=np.array([[0,1,0,1],[1,0,1,0]],dtype=np.uint8)
    val=Partition(x,x,y,np.array(["v1","v2"]),np.array(["v1@1","v2@1"]))
    fitted=dict(scores=scores,score_kind="probability",default_threshold=.5,fit_seconds=0.,
                validation_inference_seconds=0.,balance_policy="fixture")
    result,pred,_=score_outputs(name,fitted,val,np.arange(1,5))
    folder=tmp_path/"models"/name;folder.mkdir(parents=True)
    pred.to_csv(folder/"validation_predictions.csv",index=False)
    assert check_ideal(tmp_path,result,scores,val,np.arange(1,5))["boundary_disagreements"]=={"default":0,"validation_selected":0}
