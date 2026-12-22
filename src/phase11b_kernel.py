"""Phase 11B: configurable explicit four-qubit fidelity on spatial and temporal pairs.

All maps use only observed historical windows. No fitting to assessment features.
Noisy pair affinities use measured diagonal survival, not artificially perfect self
loops; common attenuation cancels in the attention softmax (up to the log floor).
"""
from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler
from src.phase5b_screen import normalized_angles, _product, _reupload
from src.phase5_diagnostics import BITS, ZZ_RING
from src.phase8b_noise import _ry, _zz, _noise_adjoint, profiles
from src.phase8a_noise import _unitary, _noise, readout
from src.phase11_kernel import _geometry, _prob, SHOTS, SEEDS, REPLICATES

def parameters(rows, cfg):
    theta,u=normalized_angles(rows,cfg["span"])
    # A common deterministic feature scaling, not fit to assessment labels.
    scale=np.asarray(cfg["feature_scale"],float)
    if scale.shape!=(4,) or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError("Bad encoding scale")
    theta=theta*scale
    z=2*cfg["coupling"]*u*np.roll(u,-1,axis=1)
    if cfg["depth"] not in (1,2):raise ValueError("Unregistered depth")
    return theta,z

def states(rows,cfg):
    theta,z=parameters(rows,cfg)
    phase=np.exp(-.5j*z@ZZ_RING.T)
    p=_product(theta,"RY")*phase
    for _ in range(1,cfg["depth"]):
        p=_reupload(p,theta,"RY")*phase
    return p

def densities(rows,cfg,rates):
    theta,z=parameters(rows,cfg)
    rho=np.zeros((len(rows),16,16),complex);rho[:,0,0]=1
    for _ in range(cfg["depth"]):
        for w in range(4):rho=_noise(_unitary(rho,_ry(theta[:,w]),w),(w,),rates)
        for w in range(4):rho=_noise(_zz(rho,z[:,w],w),(w,(w+1)%4),rates)
    if not np.allclose(np.trace(rho,axis1=-2,axis2=-1),1,atol=1e-10,rtol=0):raise ValueError("Density trace changed")
    return rho

def effects(rows,cfg,rates):
    theta,z=parameters(rows,cfg);w=BITS.sum(axis=1);r=rates[-1]
    diag=(1-r)**(4-w)*r**w
    e=np.broadcast_to(np.diag(diag).astype(complex),(len(rows),16,16)).copy()
    for _ in range(cfg["depth"]):
        for i in range(4):e=_unitary(_noise_adjoint(e,(i,),rates),_ry(theta[:,i]),i)
        for i in range(4):e=_zz(_noise_adjoint(e,(i,(i+1)%4),rates),z[:,i],i)
    return e

def direct(rows,dest,cfg,rates):
    rho=densities(rows,cfg,rates);theta,z=parameters(dest,cfg)
    for _ in range(cfg["depth"]):
        for i in reversed(range(4)):rho=_noise(_zz(rho,-z[:,i],i),(i,(i+1)%4),rates)
        for i in reversed(range(4)):rho=_noise(_unitary(rho,_ry(-theta[:,i]),i),(i,),rates)
    return readout(np.diagonal(rho,axis1=1,axis2=2).real,rates[-1])[:,0]

def exact_maps(x,edges,cfg):
    x,e=_geometry(x,edges);a,b=e
    p=states(x.reshape(-1,4),cfg).reshape(*x.shape[:-1],16)
    sp=_prob(abs(np.einsum("betd,betd->bet",p[:,a],p[:,b].conj()))**2).transpose(0,2,1)
    tm=_prob(abs(np.einsum("bntd,bnd->bnt",p,p[:,:,-1].conj()))**2)
    sp[...,a==b]=1;tm[:,:,-1]=1
    return tuple(np.ascontiguousarray(v,np.float32) for v in (sp,tm))

def rbf_maps(x,edges,fit,gamma):
    x,e=_geometry(x,edges)
    scaler=StandardScaler().fit(x[fit].reshape(-1,4))
    z=scaler.transform(x.reshape(-1,4)).reshape(x.shape);a,b=e
    sp=np.exp(-gamma*np.sum((z[:,a]-z[:,b])**2,axis=-1)).transpose(0,2,1)
    tm=np.exp(-gamma*np.sum((z-z[:,:,-1:])**2,axis=-1))
    return tuple(np.ascontiguousarray(v,np.float32) for v in (sp,tm))

def plain_maps(x,edges):
    return np.ones((len(x),x.shape[2],edges.shape[1]),np.float32),np.ones(x.shape[:3],np.float32)

def noisy_maps(x,edges,cfg,profile="moderate",chunk=4,on_chunk=None):
    x,e=_geometry(x,edges);rates=profiles()[profile];a,b=e;sp=[];tm=[]
    for i in range(0,len(x),chunk):
        z=x[i:i+chunk];rows=z.reshape(-1,4)
        rho=densities(rows,cfg,rates).reshape(*z.shape[:-1],16,16)
        eff=effects(rows,cfg,rates).reshape(*z.shape[:-1],16,16)
        sp.append(_prob(np.einsum("betij,betji->bet",rho[:,a],eff[:,b])).transpose(0,2,1))
        tm.append(_prob(np.einsum("bntij,bnji->bnt",rho,eff[:,:,-1])))
        if on_chunk is not None:on_chunk(min(i+chunk,len(x)),len(x))
    return tuple(np.ascontiguousarray(np.concatenate(v),np.float32) for v in (sp,tm))

def shot_maps(maps,seed,fold,rep):
    if seed not in SEEDS or fold not in range(4) or rep not in REPLICATES:raise ValueError("Bad shot domain")
    return tuple((np.random.default_rng(np.random.SeedSequence([11101,seed,fold,rep,i,SHOTS]))
                  .binomial(SHOTS,_prob(p))/SHOTS).astype(np.float32) for i,p in enumerate(maps))

def parity(x,edges,cfg):
    a,b=edges[:,:min(4,edges.shape[1])]
    pairs=(x[0,a,0],x[0,b,0])
    result={}
    for prof in ("ideal","moderate"):
        rates=profiles()[prof]
        v=_prob(np.einsum("bij,bji->b",densities(pairs[0],cfg,rates),effects(pairs[1],cfg,rates)))
        truth=direct(*pairs,cfg,rates)
        result[prof]=float(np.max(abs(v-truth)))
    maps=noisy_maps(x[:1],edges,cfg,"ideal")
    expected=exact_maps(x[:1],edges,cfg)
    result["ideal_maps"]=max(float(np.max(abs(p-q))) for p,q in zip(maps,expected))
    if max(result.values())>1e-6:raise ValueError("Phase 11B circuit parity failed")
    return {**result,"passed":True}
