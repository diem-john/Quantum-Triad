"""Phase 11A: explicit pairwise Branch B fidelity on physical graph edges."""
from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.phase5b_screen import b_state, normalized_angles
from src.phase5c_features import B
from src.phase8b_noise import forward_density, inverse_effect, direct_probabilities, profiles

MODELS=("plain_attention","rbf_attention","separable_attention","quantum_kernel_attention")
SEEDS=(42,43,44)
FLOOR=.001
STRENGTH=1.
GAMMA=1/32
SHOTS=8192
REPLICATES=(1,2,3)
CONDITIONS=tuple(dict(model=m,id="ideal",profile="ideal",shots=0,replicate=0) for m in MODELS)+(
    dict(model=MODELS[-1],id="moderate",profile="moderate",shots=0,replicate=0),)+tuple(
    dict(model=MODELS[-1],id=f"moderate_shots8192_r{r}",profile="moderate",shots=SHOTS,replicate=r)
    for r in REPLICATES)
BOOTSTRAP_DRAWS=2000
BOOTSTRAP_SEED=11003

def canonical_edges(edge_index,n):
    """Source -> destination. Exactly the original physical graph plus self loops."""
    e=np.asarray(edge_index)
    if e.ndim!=2 or e.shape[0]!=2 or not np.issubdtype(e.dtype,np.integer) or n<2 or (e<0).any() or (e>=n).any():
        raise ValueError("Invalid physical edge index")
    pairs=[tuple(x) for x in e.T.tolist()]
    if any(a==b for a,b in pairs) or len(set(pairs))!=len(pairs) or not pairs:
        raise ValueError("Expected unique non-self physical links")
    if any((b,a) not in set(pairs) for a,b in pairs):
        raise ValueError("Physical graph must contain both link directions")
    return np.array(pairs+[(i,i) for i in range(n)],dtype=np.int64).T

def _geometry(x,edges):
    x=np.asarray(x)
    e=np.asarray(edges)
    if x.ndim!=4 or x.shape[-1]!=4 or not len(x) or not np.isfinite(x).all() or e.ndim!=2 or e.shape[0]!=2:
        raise ValueError("Expected snapshot,node,time,4 tensor and aligned edges")
    if not np.issubdtype(e.dtype,np.integer) or (e<0).any() or (e>=x.shape[1]).any():
        raise ValueError("Invalid edge geometry")
    pairs=set(map(tuple,e.T.tolist()))
    if len(pairs)!=e.shape[1] or not all((i,i) in pairs for i in range(x.shape[1])):
        raise ValueError("Expected exactly one self loop per node")
    return x,e

def _prob(p):
    if not np.isfinite(p).all() or np.max(np.abs(np.imag(p)))>1e-9 or np.min(np.real(p))<-1e-9 or np.max(np.real(p))>1+1e-9:
        raise ValueError("Unphysical edge fidelity/survival probability")
    return np.clip(np.real(p),0,1)

def ideal_edges(x,edges):
    """Pairwise fidelity of the interacting four-qubit B map, only existing links."""
    x,e=_geometry(x,edges)
    s=b_state(x.reshape(-1,4),B).reshape(*x.shape[:-1],16)
    a,b=e
    p=np.abs(np.einsum("betd,betd->bet",s[:,a],s[:,b].conj()))**2
    p=_prob(p).transpose(0,2,1)
    p[...,a==b]=1.
    return np.ascontiguousarray(p,dtype=np.float32)

def separable_edges(x,edges):
    """Exactly the zero-ZZ coupling quantum fidelity, classically closed form."""
    x,e=_geometry(x,edges)
    t,_=normalized_angles(x.reshape(-1,4),B["span"]);t=t.reshape(x.shape)
    a,b=e
    p=np.prod(np.cos((t[:,a]-t[:,b])/2)**2,axis=-1).transpose(0,2,1)
    p[...,a==b]=1.
    return np.ascontiguousarray(_prob(p),dtype=np.float32)

def rbf_edges(x,edges,scaler):
    """Gamma 1/32; caller fits scaler exclusively on fit-fold rows."""
    x,e=_geometry(x,edges)
    t=scaler.transform(x.reshape(-1,4)).reshape(x.shape)
    a,b=e
    p=np.exp(-GAMMA*np.sum((t[:,a]-t[:,b])**2,axis=-1)).transpose(0,2,1)
    p[...,a==b]=1.
    return np.ascontiguousarray(_prob(p),dtype=np.float32)

def fold_rbf(x,edges,fit_indices):
    ix=np.asarray(fit_indices)
    if ix.ndim!=1 or not len(ix) or not np.issubdtype(ix.dtype,np.integer) or (ix<0).any() or (ix>=len(x)).any():
        raise ValueError("Invalid fit-fold indices")
    scaler=StandardScaler().fit(x[ix].reshape(-1,4))
    return rbf_edges(x,edges,scaler),dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),fitted_snapshots=len(ix))

def noisy_edges(x,edges,profile="moderate",chunk=4):
    """Directed compute-uncompute survival on non-self links; no full Gram matrix.

    Prepare U(x_source), apply noisy inverse U(x_destination). The adjoint
    effect contraction is exact for the inherited logical-gate channels.
    Self-loop priors remain one in all models by explicit design.
    """
    x,e=_geometry(x,edges)
    if profile not in ("ideal","moderate") or chunk<1:raise ValueError("Unknown edge noise condition")
    rates=profiles()[profile];a,b=e;non=a!=b
    out=[]
    for i in range(0,len(x),chunk):
        z=x[i:i+chunk];rows=z.reshape(-1,4)
        rho=forward_density(rows,rates).reshape(*z.shape[:-1],16,16)
        effect=inverse_effect(rows,rates).reshape(*z.shape[:-1],16,16)
        if not np.allclose(np.trace(rho,axis1=-2,axis2=-1),1,atol=1e-10,rtol=0):
            raise ValueError("Non-unit forward density trace")
        prob=_prob(np.einsum("betij,betji->bet",rho[:,a[non]],effect[:,b[non]]))
        arr=np.ones((len(z),z.shape[2],len(a)),np.float32)
        arr[...,non]=prob.transpose(0,2,1)
        out.append(arr)
    return np.concatenate(out)

def shot_edges(p,edges,seed,replicate):
    """Independent Bernoulli measurements per directed edge/time/snapshot."""
    p=np.asarray(p)
    non=edges[0]!=edges[1]
    if seed not in SEEDS or replicate not in REPLICATES or p.ndim!=3 or p.shape[-1]!=len(non):
        raise ValueError("Unknown edge shot stream")
    _prob(p)
    if not np.all(p[...,~non]==1):raise ValueError("Self-loop prior must be one")
    rng=np.random.default_rng(np.random.SeedSequence([11001,seed,SHOTS,replicate]))
    result=p.copy()
    result[...,non]=rng.binomial(SHOTS,p[...,non])/SHOTS
    return result.astype(np.float32)

def parity_probe(x,edges):
    """Check new edge-index contraction against original full paired circuit."""
    x,e=_geometry(x,edges)
    a,b=e[:,e[0]!=e[1]]
    if not len(a):raise ValueError("No physical links in probe")
    a,b=a[:min(8,len(a))],b[:min(8,len(b))]
    rows=x[:1,a,:1].reshape(-1,4);landmarks=x[:1,b,:1].reshape(-1,4)
    checks={}
    for prof in ("ideal","moderate"):
        expected=direct_probabilities(rows,landmarks,profiles()[prof])[:,0]
        got=noisy_edges(x[:1],edges,prof)[0,0,np.flatnonzero(e[0]!=e[1])[:len(rows)]]
        err=float(np.max(abs(expected-got)))
        if err>1e-6:raise ValueError("Direct compute-uncompute parity failed")
        checks[prof]=err
    err=float(np.max(abs(ideal_edges(x[:1],edges)-noisy_edges(x[:1],edges,"ideal"))))
    if err>1e-6:raise ValueError("Ideal fidelity/density parity failed")
    return {**checks,"ideal_statevector_density":err,"passed":True}
