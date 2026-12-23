import itertools
import numpy as np
from src.phase16_analysis import (midpoint_indices,fit_projection,project,readout_unitary,born_probability,
    sets_and_metrics,active_edges,edge_plan,components,walk_components,component_audit,sample_count_vector,readout_sample_options)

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

class SparseSampleResult:
    """CUDA-Q-like items() interface, deliberately no dict.get()."""
    def __init__(self,entries):
        self.entries=entries
    def items(self):
        return self.entries


def test_cudaq_sparse_sample_counts_and_endianness():
    counts=sample_count_vector(SparseSampleResult([("0000",5),("1000",7),("0100",3)]),4,15)
    assert counts.tolist()==[5,7,3]+[0]*13
    assert counts[1::2].sum()==7
    walk=sample_count_vector(SparseSampleResult([("100000",8),("010000",12)]),6,20)
    assert walk[1]==8 and walk[2]==12 and walk.sum()==20
    assert np.count_nonzero(walk)==2


def test_cudaq_sample_count_audit_rejects_wrong_width_and_missing_shots():
    for items,shots in [([("101",10)],10),([("0000",8)],10),([("0000",-1),("1000",11)],10)]:
        try:
            sample_count_vector(SparseSampleResult(items),4,shots)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid sample accepted")


def test_readout_sampling_attaches_noise_context_only_when_needed():
    made=[]
    def empty_noise_model():
        model=object()
        made.append(model)
        return model
    assert readout_sample_options(0.,20000,empty_noise_model)=={"shots_count":20000}
    assert made==[]
    options=readout_sample_options(.15,20000,empty_noise_model)
    assert options=={"shots_count":20000,"noise_model":made[0]}
    assert len(made)==1
    options=readout_sample_options(.02,1024,empty_noise_model)
    assert options=={"shots_count":1024,"noise_model":made[1]}
    assert len(made)==2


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
