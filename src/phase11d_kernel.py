"""Four-step data-reupload fidelity, fixed fit-only landmarks and Nyström features.

The noisy map is directed compute-uncompute survival, not a PSD noisy Gram.
Only the ideal fit-landmark Gram determines the frozen whitening transform.
"""
from __future__ import annotations
from time import perf_counter
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.phase5b_screen import normalized_angles, _reupload
from src.phase5_diagnostics import BITS, ZZ_RING
from src.phase8a_noise import _unitary, _noise, readout
from src.phase8b_noise import _ry, _zz, _noise_adjoint, profiles, effect_physicality
from src.phase11_kernel import _prob, SHOTS, SEEDS, REPLICATES

LANDMARKS=16
RIDGE=.05
COUPLING=.75
GAMMA=1/16
MODELS=("trajectory_plain","trajectory_rbf","trajectory_separable","trajectory_quantum")

def histories(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(4,4) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite ordered [trajectory,time=4,channel=4] histories")
    normalized_angles(x.reshape(-1,4),"full")
    return x

def angles(x,coupling):
    x=histories(x)
    if coupling not in (0.,COUPLING):raise ValueError("Unregistered trajectory coupling")
    t,u=normalized_angles(x.reshape(-1,4),"full")
    return t.reshape(x.shape), (np.pi*u/2).reshape(x.shape), (2*coupling*u*np.roll(u,-1,axis=1)).reshape(x.shape)

def states(x,coupling):
    ry,rz,zz=angles(x,coupling)
    p=np.zeros((len(x),16),complex);p[:,0]=1
    for t in range(4):
        p=_reupload(p,ry[:,t],"RY")
        p*=np.exp(-.5j*(rz[:,t]@(1-2*BITS).T+zz[:,t]@ZZ_RING.T))
    return p

def _rz(a):
    u=np.zeros((len(a),2,2),complex);u[:,0,0]=np.exp(-.5j*a);u[:,1,1]=u[:,0,0].conj()
    return u

def operations(x,coupling):
    ry,rz,zz=angles(x,coupling)
    ops=[]
    for t in range(4):
        for w in range(4):ops.append(("ry",w,ry[:,t,w],(w,)))
        for w in range(4):ops.append(("rz",w,rz[:,t,w],(w,)))
        # For separable ideal states zero ZZ is exactly the identity. Noise is
        # evaluated only on the interacting circuit with these logical gates.
        for w in range(4):ops.append(("zz",w,zz[:,t,w],(w,(w+1)%4)))
    return ops

def conjugate(rho,kind,w,a):
    if kind=="zz":return _zz(rho,a,w)
    return _unitary(rho,(_ry if kind=="ry" else _rz)(a),w)

def density(x,coupling,rates):
    rho=np.zeros((len(x),16,16),complex);rho[:,0,0]=1.
    for kind,w,a,wires in operations(x,coupling):
        rho=_noise(conjugate(rho,kind,w,a),wires,rates)
    if not np.allclose(np.trace(rho,axis1=-2,axis2=-1),1,atol=1e-9,rtol=0):raise ValueError("Non-unit trace")
    return rho

def effect(x,coupling,rates):
    weight=BITS.sum(axis=1);r=rates[-1];diag=(1-r)**(4-weight)*r**weight
    e=np.broadcast_to(np.diag(diag).astype(complex),(len(x),16,16)).copy()
    for kind,w,a,wires in operations(x,coupling):
        e=conjugate(_noise_adjoint(e,wires,rates),kind,w,a)
    return e

def direct(x,l,coupling,rates):
    if len(x)!=len(l):raise ValueError("Paired histories required")
    rho=density(x,coupling,rates)
    for kind,w,a,wires in reversed(operations(l,coupling)):
        rho=_noise(conjugate(rho,kind,w,-a),wires,rates)
    return _prob(readout(np.diagonal(rho,axis1=-2,axis2=-1).real,rates[-1])[:,0])

def ideal_kernel(x,l,coupling):
    return _prob(abs(states(x,coupling)@states(l,coupling).conj().T)**2)

def noisy_kernel(x,l,profile="moderate",chunk=128,on_chunk=None):
    x,l=histories(x),histories(l)
    if chunk<1:raise ValueError("Positive chunk required")
    rates=profiles()[profile];e=effect(l,COUPLING,rates);effect_physicality(e)
    out=[]
    for start in range(0,len(x),chunk):
        rho=density(x[start:start+chunk],COUPLING,rates)
        out.append(_prob(np.einsum("aij,bji->ab",rho,e,optimize=True)))
        if on_chunk:on_chunk(min(start+chunk,len(x)),len(x))
    return np.concatenate(out)

def parity(x,l):
    x,l=histories(x),histories(l)
    n=min(4,len(x),len(l));x=x[:n];l=l[:n]
    out={}
    for prof in ("ideal","moderate"):
        calc=noisy_kernel(x,l,prof,chunk=2)
        ref=direct(x,l,COUPLING,profiles()[prof])
        out[prof+"_direct"]=float(abs(np.diag(calc)-ref).max())
        if prof=="ideal":out["ideal_statevector"]=float(abs(calc-ideal_kernel(x,l,COUPLING)).max())
    if max(out.values())>1e-8:raise ValueError("Trajectory circuit parity failed")
    return {**out,"passed":True}

def landmark_bank(x,fit):
    """Deterministic maximin in standardized unrolled trajectories, no labels.
    Fit-only center, scaler and candidate selection; ties use stable flat order.
    """
    x=np.asarray(x)
    if x.ndim!=4 or x.shape[2:]!=(4,4):raise ValueError("Expected snapshot,node,time,channel")
    fit=np.asarray(fit)
    if fit.ndim!=1 or not np.issubdtype(fit.dtype,np.integer) or len(set(fit))!=len(fit) or (fit<0).any() or (fit>=len(x)).any():
        raise ValueError("Invalid fit membership")
    n=x.shape[1]
    f=histories(x[np.sort(fit)].reshape(-1,4,4));flat=f.reshape(-1,16)
    if len(f)<LANDMARKS:raise ValueError("Too few fit trajectories")
    scaler=StandardScaler().fit(flat);z=scaler.transform(flat)
    selected=[int(np.argmin(np.sum(z*z,axis=1)))];dist=np.sum((z-z[selected[0]])**2,axis=1)
    for _ in range(1,LANDMARKS):
        dist[selected]=-1
        j=int(np.argmax(dist));selected.append(j)
        dist=np.minimum(dist,np.sum((z-z[j])**2,axis=1))
    ids=np.column_stack([np.sort(fit)[np.asarray(selected)//n],np.asarray(selected)%n])
    return f[selected],ids,scaler

def whitening(w):
    w=np.asarray(w,dtype=np.float64)
    if w.shape!=(LANDMARKS,LANDMARKS) or not np.allclose(w,w.T,atol=1e-10,rtol=0):raise ValueError("Invalid landmark Gram")
    v,u=np.linalg.eigh(w)
    if v.min()<-1e-8:raise ValueError("Ideal Gram is not PSD")
    return (u*(np.maximum(v,0)+RIDGE)**-.5)@u.T,v

def transform(k,white):
    k=_prob(k)
    if k.shape[-1]!=LANDMARKS or white.shape!=(LANDMARKS,LANDMARKS):raise ValueError("Landmark dimension mismatch")
    result=np.asarray(k@white,np.float32)
    if not np.isfinite(result).all():raise ValueError("Invalid Nyström feature")
    return result

def rbf(x,l,scaler):
    a=scaler.transform(histories(x).reshape(-1,16));b=scaler.transform(histories(l).reshape(-1,16))
    return np.exp(-GAMMA*np.maximum(0,np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*a@b.T))

def maps(x,fit,assess,on_stage=None):
    """Return aligned features only for the requested fit and assessment rows.
    Others are NaN sentinels, so accidental access outside this fold fails.
    """
    fit=np.asarray(fit);assess=np.asarray(assess);x=np.asarray(x)
    if len(set(assess))!=len(assess) or not len(assess) or (assess<0).any() or (assess>=len(x)).any() or set(fit)&set(assess):
        raise ValueError("Invalid assessment membership")
    start=perf_counter();l,ids,scaler=landmark_bank(x,fit);ix=np.concatenate([fit,assess]);rows=x[ix].reshape(-1,4,4)
    data={};meta={};n=x.shape[1]
    for model in MODELS:
        if on_stage:on_stage(model)
        if model==MODELS[0]:
            f=np.zeros((len(rows),LANDMARKS),np.float32);white=None;stats={}
        else:
            fun=(lambda a,b:rbf(a,b,scaler)) if model==MODELS[1] else (lambda a,b:ideal_kernel(a,b,COUPLING if model==MODELS[-1] else 0.))
            raw=fun(rows,l);white,eig=whitening(fun(l,l));f=transform(raw,white)
            stats=dict(gram_eigenvalues=eig.tolist(),fit_affinity_mean=float(raw[:len(fit)*n].mean()),
                       fit_affinity_std=float(raw[:len(fit)*n].std()),fit_feature_std=float(f[:len(fit)*n].std()),
                       ideal_fit_pairs=int(len(fit)*n*LANDMARKS),ideal_assessment_pairs=int(len(assess)*n*LANDMARKS),
                       ideal_gram_pairs=LANDMARKS**2)
        v=np.full((*x.shape[:2],LANDMARKS),np.nan,np.float32);v[ix]=f.reshape(len(ix),n,LANDMARKS);data[model]=v
        meta[model]=dict(whitening=None if white is None else white.tolist(),**stats)
    return data,dict(landmark_indices=ids.tolist(),landmark_histories=l.tolist(),rbf_mean=scaler.mean_.tolist(),
                     rbf_scale=scaler.scale_.tolist(),models=meta,seconds=perf_counter()-start)

def shot(raw,seed,fold,rep):
    if seed not in SEEDS or fold not in range(4) or rep not in REPLICATES:raise ValueError("Invalid shot domain")
    return np.random.default_rng(np.random.SeedSequence([11401,seed,fold,rep,SHOTS])).binomial(SHOTS,_prob(raw))/SHOTS
