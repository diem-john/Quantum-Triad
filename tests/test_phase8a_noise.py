import numpy as np
import pytest
from src.phase8a_noise import (SEEDS,MODELS,profiles,conditions,probabilities,density,physicality,
    expectation,shot_expectation,reference_probs,readout,ZERO,_noise)
from src.phase5b_screen import a_exact
from src.phase5c_features import A

ROWS=np.random.default_rng(8).uniform(-np.pi,np.pi,(7,4))

def test_roster():
    assert len(profiles())==28 and len(conditions())==52
    assert len({c["id"] for c in conditions()})==52
    assert len(conditions())*len(SEEDS)*len(MODELS)==312

@pytest.mark.parametrize("seed",SEEDS)
def test_ideal_contract(seed):
    p=probabilities(ROWS,seed,ZERO)
    rho=density(ROWS,seed,ZERO);physicality(rho)
    np.testing.assert_allclose(p,np.diagonal(rho,axis1=1,axis2=2).real,atol=1e-12)
    np.testing.assert_allclose(expectation(p),a_exact(ROWS,A,seed),atol=1e-12)

@pytest.mark.parametrize("profile",list(profiles()))
def test_physical_profile(profile):
    rates=profiles()[profile]
    rho=density(ROWS,42,rates);physicality(rho)
    p=probabilities(ROWS,42,rates,chunk=3)
    np.testing.assert_allclose(p,readout(np.diagonal(rho,axis1=1,axis2=2).real,rates[-1]),atol=1e-12)
    assert p.min()>=0 and np.allclose(p.sum(1),1)

def test_known_channels():
    rho=np.zeros((1,16,16),complex);rho[0,15,15]=1
    a=_noise(rho,(0,),(.03,0,0,0,0))
    assert a[0,7,7].real==pytest.approx(.02)
    b=_noise(rho,(0,1),(0,.03,0,0,0))
    assert b[0,3,3].real==pytest.approx(.008)
    g=_noise(rho,(0,),(0,0,.03,0,0))
    assert g[0,7,7].real==pytest.approx(.03)
    p=np.zeros((1,16));p[0,0]=1
    r=readout(p,.03)
    assert r[0,0]==pytest.approx(.97**4)
    assert r[0,15]==pytest.approx(.03**4)

def test_joint_shots_and_repeatability():
    # Only all-zero and all-one bitstrings: every Z must be identical per occurrence.
    p=np.zeros((100,16));p[:,0]=p[:,15]=.5
    a=shot_expectation(p,42,"ideal",128,1)
    np.testing.assert_array_equal(a,np.repeat(a[:,:1],4,axis=1))
    np.testing.assert_array_equal(a,shot_expectation(p,42,"ideal",128,1))
    assert not np.array_equal(a,shot_expectation(p,42,"ideal",128,2))
    assert np.unique(a).size>1
    np.testing.assert_allclose(a*64,np.round(a*64))
    b=shot_expectation(p,42,"ideal",8192,1)
    assert np.mean(b*b)<np.mean(a*a)

@pytest.mark.parametrize("profile",list(profiles()))
def test_pennylane_reference(profile):
    pytest.importorskip("pennylane")
    p=probabilities(ROWS[:2],43,profiles()[profile])
    q=reference_probs(ROWS[:2],43,profiles()[profile])
    np.testing.assert_allclose(p,q,rtol=0,atol=1e-8)


def test_cudaq_probe_controlled_gate_registration():
    # Mock the runtime to check the v0.16 registration contract without CUDA-Q.
    from unittest.mock import Mock
    from scripts.check_phase8a_cudaq import register_channel
    noise = Mock()
    channel = object()
    register_channel(noise,"x",[0,1],channel,1)
    noise.add_all_qubit_channel.assert_called_once_with("x",channel,1)
    noise.add_channel.assert_not_called()
    noise.reset_mock()
    register_channel(noise,"x",[0],channel)
    noise.add_channel.assert_called_once_with("x",[0],channel)
    noise.add_all_qubit_channel.assert_not_called()
