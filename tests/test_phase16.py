import itertools
import numpy as np
from src.phase16_analysis import (midpoint_indices,fit_projection,project,readout_unitary,born_probability,
    sets_and_metrics,active_edges,edge_plan,components,walk_components,component_audit)

def test_middle_snapshot_selection_without_labels():
    storms=np.array(["b","a","a","b","a"])
    assert midpoint_indices(storms,[7,3,2,1,9]).tolist()==[1,0]
    assert midpoint_indices(storms,[7,3,2,1,9],np.array([0,1,1,1,0],bool)).tolist()==[1,3]

def test_fit_only_projection_and_quantum_readout():
    rng=np.random.default_rng(5)
    x=rng.normal(size=(40,12));p=fit_projection(x)
    assert project(x,p).shape==(40,4)
    assert abs(project(x*100,p)).max()<=np.pi+1e-9
    states=np.eye(16,dtype=complex);labels=np.r_[np.zeros(8,int),np.ones(8,int)]
    u,e=readout_unitary(states,labels)
    assert np.allclose(u@u.conj().T,np.eye(16))
    assert np.allclose(born_probability(states,u),labels)

def test_binary_discrete_conformal_and_storm_rank():
    y=np.tile([0,1],(14,1));cp=np.tile([.1,.9],(14,1))
    # max nonconformity over 14 storms must be the largest of 14 maxima.
    cp[-1]=[.2,.8]
    codes,m=sets_and_metrics(cp,y,np.array([[.1,.9],[.5,.5]]),np.array([[0,1],[0,1]]))
    assert np.isclose(m["q"],.2)
    assert codes.tolist()==[[1,2],[0,0]]
    assert m["coverage"]==.5 and m["simultaneous_snapshot_coverage"]==.5
    assert m["singleton"]==.5 and m["empty"]==.5 and m["mean_size"]==.5

def move(i,p,d,f):
    if ((i>>p)^(i>>5))&1:i^=(1<<p)|(1<<5)
    if i&32:i^=d
    return i^f

def test_all_two_level_gray_mappings():
    for a,b in itertools.combinations(range(64),2):
        p,d,f=edge_plan(a,b)
        target=[i for i in range(64) if move(i,p,d,f)&31==31]
        assert set(target)=={a,b}

def test_directed_edges_and_isolated_bus_policy():
    e=np.array([[0,1,1,2],[1,0,2,1]])
    assert active_edges(e)==[(1,2),(2,3)]
    assert active_edges(e,[2])==[]
    p=np.eye(33);p[0,1]=p[1,0]=.01
    matches=walk_components(p,.002)
    assert matches==components([(1,2)])
    assert component_audit(matches,matches)["exact_match"]
    assert not component_audit(matches,components([]))["exact_match"]

def test_cudaq_nvidia_actual_two_state_and_measurement():
    import pytest
    cudaq=pytest.importorskip("cudaq")
    if cudaq.num_available_gpus()<1:pytest.skip("NVIDIA CUDA-Q GPU absent")
    from src import phase16_cudaq as q
    q.configure(42)
    v=q.walk_exact([(1,2)],1,8,.7)
    assert np.isclose(v[2],np.sin(.7)**2,atol=2e-4)
    n=q.walk_sample([(1,2)],1,8,.7,8192)
    assert abs(n[2]/8192-v[2])<.025 and n[1]+n[2]==8192
