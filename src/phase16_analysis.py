"""Classical fit-only readout construction, shot QCP and partition auditing.

Quantum states and measurement counts must be supplied by CUDA-Q. No quantum
simulation, synthetic Bernoulli draws or PennyLane in this module.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, fbeta_score
from src.qcp import conformal_quantile


def readout_sample_options(noise,shots,noise_model_factory):
    """Attach the runtime noise context only to noisy CUDA-Q sampling.

    The kernel injects its own bit-flip channel at the readout, so no
    gate-attached channels are added to the new NoiseModel.
    """
    if not 0<=float(noise)<=1 or int(shots)!=shots or shots<=0:
        raise ValueError("Invalid readout noise probability or shot count")
    options={"shots_count":int(shots)}
    if noise>0:
        options["noise_model"]=noise_model_factory()
    return options


def sample_count_vector(result,nqubits,shots):
    """Convert CUDA-Q SampleResult.items() to little-endian basis counts.

    CUDA-Q reports qubit 0 first in each measurement key. Unobserved
    outcomes are zero, and malformed registers fail the shot audit.
    """
    out=np.zeros(1<<nqubits,dtype=np.int64)
    seen=set()
    for key,value in result.items():
        if not isinstance(key,str) or len(key)!=nqubits or set(key)-set("01"):
            raise ValueError(f"Unexpected CUDA-Q measurement key: {key!r}")
        if key in seen or int(value)!=value or value<0:
            raise ValueError(f"Invalid CUDA-Q measurement count: {key!r}: {value!r}")
        seen.add(key)
        out[int(key[::-1],2)]=int(value)
    if int(out.sum())!=shots:
        raise ValueError(f"Bad CUDA-Q shot count: expected {shots}, got {out.sum()}")
    return out


def midpoint_indices(storms, timestamps, eligible=None):
    storms, timestamps = np.asarray(storms), np.asarray(timestamps)
    ix = np.arange(len(storms)) if eligible is None else np.flatnonzero(eligible)
    return np.array([r[len(r)//2] for s in sorted(set(storms[ix]))
                     for r in [ix[storms[ix] == s][np.argsort(timestamps[ix[storms[ix] == s]])]]], dtype=int)


def read_parts(dataset,fit_ids):
    """Load frozen partitions and restore the Phase15 attention edge order.

    Candidate-v3 stores only physical links. Phase11A through Phase15 use
    the same directed links followed by one self-loop per bus. Check both
    source graphs before adding loops; CTQW excludes the attention loops.
    """
    from src.grid_geometry import BUS_IDS,fixed_edge_index
    from src.phase11_kernel import canonical_edges
    from src.phase14_kernel import validate_graph
    keys=("X_angle","y","storm_id","snapshot_id","origin_utc_s")
    parts={}
    with np.load(dataset/"historical.npz",allow_pickle=False) as z:
        physical=z["edge_index"].copy();bus=z["bus_id"].copy()
        if not np.array_equal(physical,fixed_edge_index()) or not np.array_equal(bus,BUS_IDS):
            raise ValueError("Historical physical graph mismatch")
        e=canonical_edges(physical,len(bus))
        validate_graph(e,bus)
        fit=np.isin(z["snapshot_id"].astype(str),list(fit_ids))
        if not np.all(z["partition"][fit]=="train") or sum(fit)!=len(fit_ids):raise ValueError("Invalid Phase15 fit IDs")
        for name,mask in (("fit",fit),("calibration",z["partition"]=="calibration"),
                          ("historical_test",z["partition"]=="test")):
            ix=midpoint_indices(z["storm_id"],z["origin_utc_s"],mask)
            parts[name]={k:z[k][ix].copy() for k in keys}
    with np.load(dataset/"danas.npz",allow_pickle=False) as z:
        if not np.array_equal(physical,z["edge_index"]) or not np.array_equal(bus,z["bus_id"]):raise ValueError("Danas graph mismatch")
        ix=midpoint_indices(z["storm_id"],z["origin_utc_s"])
        parts["danas"]={k:z[k][ix].copy() for k in keys}
    for i,a in enumerate(parts.values()):
        for b in list(parts.values())[i+1:]:
            if set(a["storm_id"])&set(b["storm_id"]):raise ValueError("Storm leakage")
    if len(parts["calibration"]["y"])!=14 or len(parts["historical_test"]["y"])!=20 or len(parts["danas"]["y"])!=1:
        raise ValueError("Unexpected fixed assessment roster")
    return parts,e,bus

def fit_projection(h):
    sc = StandardScaler().fit(h)
    pca = PCA(n_components=4, svd_solver="full").fit(sc.transform(h))
    scale = np.maximum(np.sqrt(pca.explained_variance_), 1e-8)
    return dict(mean=sc.mean_, scale=sc.scale_, pca_mean=pca.mean_,
                components=pca.components_, pca_scale=scale)


def project(h, fit):
    z = ((h-fit["mean"])/fit["scale"]-fit["pca_mean"]) @ fit["components"].T
    return np.clip(z/fit["pca_scale"], -3, 3)*np.pi/3


def readout_unitary(states, labels):
    """Balanced rank-8 projective readout from training state densities.
    Odd LSB indices encode class 1. Fit only; not a calibrated probability.
    """
    states=np.asarray(states,complex); labels=np.asarray(labels)
    if states.ndim!=2 or states.shape[1]!=16 or labels.shape!=(len(states),) or set(labels)!={0,1}:
        raise ValueError("Need two-class 4-qubit fit states")
    if not np.allclose((abs(states)**2).sum(1),1,atol=5e-5):
        raise ValueError("Unnormalized state")
    rho=[states[labels==c].T @ states[labels==c].conj()/sum(labels==c) for c in (0,1)]
    eig, vec=np.linalg.eigh(rho[1]-rho[0])
    u=np.empty((16,16),complex)
    u[::2]=vec[:,:8].conj().T
    u[1::2]=vec[:,8:].conj().T
    if not np.allclose(u @ u.conj().T,np.eye(16),atol=1e-9):raise ValueError("Non-unitary readout")
    return u,eig


def born_probability(states,u):
    return (abs(np.asarray(states)@u.T)**2)[:,1::2].sum(1)


def sets_and_metrics(cal_p,cal_y,test_p,test_y,alpha=.1,method="storm_max"):
    """A discrete empirical-mass score 1 - N_y/M applied to real shots.
    Each row is one fixed snapshot per storm; storm_max is cluster-level.
    """
    cal_p,cal_y,test_p,test_y=map(np.asarray,(cal_p,cal_y,test_p,test_y))
    if cal_p.shape!=cal_y.shape or test_p.shape!=test_y.shape or cal_y.ndim!=2 or test_y.ndim!=2:
        raise ValueError("Expected one snapshot x bus tensor")
    if not all(np.isfinite(x).all() and ((x>=0)&(x<=1)).all() for x in (cal_p,test_p)):
        raise ValueError("Probability out of bounds")
    if not np.isin(cal_y,[0,1]).all() or not np.isin(test_y,[0,1]).all():
        raise ValueError("Binary labels required")
    scores=np.where(cal_y==1,1-cal_p,cal_p)
    if method=="storm_max":scores=scores.max(1)
    elif method=="pooled_bus":scores=scores.ravel()
    else:raise ValueError("Unknown conformal rule")
    q=float(conformal_quantile(scores,alpha))
    codes=(test_p<=q).astype(np.uint8)+2*((1-test_p)<=q).astype(np.uint8)
    covered=(codes&(1<<test_y.astype(np.uint8)))>0
    size=(codes&1>0).astype(int)+(codes&2>0).astype(int)
    singleton=(size==1)
    y=test_y.ravel();p=test_p.ravel();pred=p>=.5
    return codes,dict(method=method,alpha=alpha,n_cal=len(scores),q=q,
        AP=float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,
        AUROC=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
        F1=float(f1_score(y,pred,zero_division=0)), F2=float(fbeta_score(y,pred,beta=2,zero_division=0)),
        accuracy=float((y==pred).mean()),coverage=float(covered.mean()),
        simultaneous_snapshot_coverage=float(covered.all(1).mean()),
        positive_coverage=float(covered[test_y==1].mean()) if (test_y==1).any() else None,
        negative_coverage=float(covered[test_y==0].mean()) if (test_y==0).any() else None,
        singleton=float(singleton.mean()),mean_size=float(size.mean()),ambiguous=float((size==2).mean()),
        empty=float((size==0).mean()),singleton_accuracy=float(covered[singleton].mean()) if singleton.any() else None)


def active_edges(edge_index, failed=()):
    failed=set(map(int,failed))
    if not failed.issubset(range(1,34)):raise ValueError("Unknown bus")
    return sorted({tuple(sorted((int(u)+1,int(v)+1))) for u,v in np.asarray(edge_index).T
                   if u!=v and int(u)+1 not in failed and int(v)+1 not in failed})


def edge_plan(u,v):
    """Basis-index two-level rotation: swap pivot to bit5, CNOT xor
    differences from bit5, invert zero controls, then controlled RX on bit5.
    """
    if u==v or not (0<=u<64 and 0<=v<64):raise ValueError("Bad edge")
    d=u^v;p=(d&-d).bit_length()-1
    def swapbit(x):
        if ((x>>p)^(x>>5))&1:x ^= (1<<p)|(1<<5)
        return x
    a,b=swapbit(u),swapbit(v);diff=(a^b)&31
    base=(a&31)^ (diff if (a>>5)&1 else 0)
    return p,diff,31^base


def components(edges,n=33):
    parent=list(range(n+1))
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    for u,v in edges:
        if not 1<=u<=n or not 1<=v<=n:raise ValueError("Invalid bus index")
        a,b=root(u),root(v)
        if a!=b:parent[b]=a
    groups={}
    for i in range(1,n+1):groups.setdefault(root(i),[]).append(i)
    return sorted(tuple(v) for v in groups.values())


def walk_components(prob,threshold=.002):
    prob=np.asarray(prob)
    if prob.shape!=(33,33) or not np.isfinite(prob).all() or (prob<0).any():
        raise ValueError("Bad transition matrix")
    return components([(i+1,j+1) for i in range(33) for j in range(i+1,33)
            if max(prob[i,j],prob[j,i])>threshold])


def component_audit(candidate,reference):
    c,r=map(lambda x:{frozenset(i) for i in x},(candidate,reference))
    pairs=lambda a:{(u,v) for g in a for u in g for v in g if u<v}
    cp,rp=pairs(c),pairs(r);n=33*32//2
    return dict(exact_match=c==r,components=len(candidate),reference_components=len(reference),
                pair_agreement=1-len(cp^rp)/n,main_grid_buses=len(next(g for g in candidate if 1 in g)))
