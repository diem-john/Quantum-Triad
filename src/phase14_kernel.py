"""Topology-conditioned fidelity features for synthetic radial grid, fit-only.
No future observations, actual load flow, or measured outages are introduced.
"""
from __future__ import annotations
import numpy as np
from time import perf_counter
from types import SimpleNamespace
from src.grid_geometry import BRANCHES,BUS_IDS,fixed_edge_index
from src.phase12_kernel import (histories,landmark_bank,whitening,transform,LANDMARKS,RIDGE,
    _prob,SHOTS,A_SEED,A_WIDTH,A,a_exact,probabilities,expectation,readout,
    _unitary,_noise,a_density,profiles,_ry,_noise_adjoint,effect_physicality,_rz,BITS,Z,
    alignment,diagnostic,balanced_rows,classic,a_feature,noisy_shots as shots12,ALIGN_PER_CLASS)
TRIALS=24
PAIRS=((0,1),(0,2),(0,3),(1,3))
SOURCES={"topo":("rbf","poly","sep","quantum"),"local":("rbf","quantum"),"scrambled":("quantum",)}
SCRAMBLE=np.r_[0,np.random.default_rng(14021).permutation(np.arange(1,33))]

def validate_graph(e,bus):
    from src.phase11_kernel import canonical_edges
    canonical=canonical_edges(fixed_edge_index(),33)
    if not np.array_equal(bus,BUS_IDS) or np.asarray(e).shape!=canonical.shape or set(map(tuple,np.asarray(e).T))!=set(map(tuple,canonical.T)):
        raise ValueError("Phase14 requires approved canonical active grid")

def weights(scrambled=False):
    """Path weights use sums of positive branch impedance magnitudes.
    This is an electrical-distance proxy, not equivalent circuit impedance."""
    perm=SCRAMBLE if scrambled else np.arange(33)
    adj=[[] for _ in range(33)]
    for u,v,r,x,kind in BRANCHES:
        if kind!="Fixed":continue
        u,v=perm[u-1],perm[v-1];z=float(np.hypot(r,x))
        adj[u].append((v,z));adj[v].append((u,z))
    parent=np.full(33,-1);distance=np.zeros(33);parent[0]=0;queue=[0];edge=np.zeros(33)
    for u in queue:
        for v,z in adj[u]:
            if parent[v]<0:parent[v]=u;distance[v]=distance[u]+z;edge[v]=z;queue.append(v)
    if len(queue)!=33:raise ValueError("Disconnected graph")
    up=np.zeros((33,33));down=up.copy();child=up.copy();anc=up.copy();count=np.zeros(33)
    for v in range(1,33):
        u=parent[v];child[u,v]=1/edge[v];anc[v,u]=1
        while True:
            w=1/(distance[v]-distance[u]);up[v,u]=w;down[u,v]=w
            if u==0:break
            u=parent[u]
    count=(down>0).sum(1);anc[0,0]=1
    for m in (up,down,child):
        empty=np.flatnonzero(m.sum(1)==0);m[empty,empty]=1;m/=m.sum(1)[:,None]
    return up,down,anc,child,count

def descriptor(x,scrambled=False):
    x=np.asarray(x)
    if x.ndim!=4 or x.shape[1:]!=(33,4,4) or not np.isfinite(x).all() or abs(x).max()>np.pi+1e-6:
        raise ValueError("Invalid bounded bus histories")
    up,down,anc,child,count=weights(scrambled);w=x[:,:,:,0].astype(float)
    mix=lambda m:np.einsum("ij,sjt->sit",m,w)
    static=np.broadcast_to(np.pi*(2*count/32-1)[None,:,None],w.shape)
    return np.clip(np.stack([mix(up),mix(down),(mix(anc)-mix(child))/2,static],axis=-1),-np.pi,np.pi)

def topology_record():
    return dict(channels=["ancestor_wind","descendant_wind","parent_minus_children_wind_half","descendant_fraction"],
        path_weight="inverse sum of branch impedance magnitudes",scramble_bus_indices=SCRAMBLE.tolist(),
        active_branches=[list(v) for v in BRANCHES if v[-1]=="Fixed"],interaction_pairs=[list(v) for v in PAIRS])

BASE=np.array([1.,1.,1.,1.,.75,.75,.75,.75])

def ops(x,p,interacting=True):
    x=histories(x);p=np.asarray(p,float)
    if p.shape!=(8,) or not np.isfinite(p).all() or (p<0).any():raise ValueError("Bad circuit parameters")
    u=x/np.pi;out=[]
    for t in range(4):
        for j in range(4):
            # Fourth descriptor is static; all three dynamic channels reupload.
            if t and j==3:continue
            out += [("ry",(j,),np.pi*(u[:,t,j]+1)/2*p[j]),
                    ("rz",(j,),np.pi*u[:,t,j]/2*p[j])]
        if interacting:
            for k,(i,j) in enumerate(PAIRS):out.append(("zz",(i,j),2*p[4+k]*u[:,t,i]*u[:,t,j]))
    return out

def state(x,p,interacting=True,n=4):
    if n!=4:raise ValueError("Unregistered diagnostic width")
    x=histories(x);bits=((np.arange(2**n)[:,None]>>np.arange(n-1,-1,-1))&1);z=1-2*bits
    v=np.zeros((len(x),2**n),complex);v[:,0]=1
    seq=ops(x,p,interacting)
    for kind,w,a in seq:
        if kind=="ry":
            j=w[0];zero=np.flatnonzero(bits[:,j]==0);one=zero^(1<<(n-1-j))
            c=np.cos(a[:,None]/2);s=np.sin(a[:,None]/2);l,r=v[:,zero].copy(),v[:,one].copy()
            v[:,zero]=c*l-s*r;v[:,one]=s*l+c*r
        else:
            sign=z[:,w[0]] if len(w)==1 else z[:,w[0]]*z[:,w[1]]
            v*=np.exp(-.5j*a[:,None]*sign[None,:])
    return v

def fidelity(x,l,p,interacting=True,n=4):
    return _prob(abs(state(x,p,interacting,n)@state(l,p,interacting,n).conj().T)**2)

def conj(rho,kind,w,a):
    if kind=="zz":
        d=np.exp(-.5j*a[:,None]*(Z[:,w[0]]*Z[:,w[1]])[None,:])
        return rho*d[:,:,None]*d[:,None,:].conj()
    return _unitary(rho,(_ry if kind=="ry" else _rz)(a),w[0])

def density(x,p,rates):
    r=np.zeros((len(x),16,16),complex);r[:,0,0]=1
    for kind,w,a in ops(x,p):r=_noise(conj(r,kind,w,a),w,rates)
    if not np.allclose(np.trace(r,axis1=1,axis2=2),1,atol=1e-9):raise ValueError("Density trace")
    return r

def effect(l,p,rates):
    weight=BITS.sum(axis=1);q=rates[-1];diag=(1-q)**(4-weight)*q**weight
    r=np.broadcast_to(np.diag(diag).astype(complex),(len(l),16,16)).copy()
    for kind,w,a in ops(l,p):r=conj(_noise_adjoint(r,w,rates),kind,w,a)
    return r

def survival(x,l,p,profile="moderate",chunk=128,on_chunk=None):
    rates=profiles()[profile];e=effect(l,p,rates);effect_physicality(e);out=[]
    for i in range(0,len(x),chunk):
        r=density(x[i:i+chunk],p,rates)
        out.append(_prob(np.einsum("aij,bji->ab",r,e,optimize=True)))
        if on_chunk:on_chunk(min(i+chunk,len(x)),len(x))
    return np.concatenate(out)

def parity(x,l,p):
    n=min(len(x),len(l),4);x=x[:n];l=l[:n];res={}
    for prof in ("ideal","moderate"):
        rates=profiles()[prof];r=density(x,p,rates)
        for kind,w,a in reversed(ops(l,p)):r=_noise(conj(r,kind,w,-a),w,rates)
        direct=readout(np.diagonal(r,axis1=1,axis2=2).real,rates[-1])[:,0]
        v=survival(x,l,p,prof);res[prof+"_direct"]=float(abs(v.diagonal()-direct).max())
        if prof=="ideal":res["ideal_statevector"]=float(abs(v-fidelity(x,l,p)).max())
    if max(res.values())>1e-8:raise ValueError("Phase14 circuit parity failed")
    return {**res,"passed":True}


def kernel(x,l,p,scaler,family):
    return classic(x,l,p,scaler,family) if family in ("rbf","poly") else fidelity(x,l,p,family=="quantum")

def candidate_search(x,y,scaler,family,seed):
    """24 deterministic derivative-free objective calls per family, no assessment
    labels; start with fixed reference, then bounded random/coordinate updates."""
    rng=np.random.default_rng(seed);best=None;score=-np.inf;trace=[]
    for i in range(TRIALS):
        if family in ("sep","quantum"):
            base=BASE.copy();dim=4 if family=="sep" else 8
            lo=np.full(dim,.25);hi=np.full(dim,2.)
        else:
            base=np.ones(5);dim=5;lo=np.full(dim,.25);hi=np.full(dim,4.)
        if i==0:p=base
        elif i<8:p=base.copy();p[:dim]=np.exp(rng.uniform(np.log(lo),np.log(hi)))
        else:
            p=best.copy();j=int(rng.integers(dim));p[j]=np.clip(p[j]*np.exp(rng.normal(0,.35)),lo[j],hi[j])
        if family=="sep":p[4:]=0.
        k=kernel(x,x,p,scaler,family);obj=alignment(k,y)
        trace.append(dict(trial=i,params=p.tolist(),alignment=obj))
        if obj>score:best=p.copy();score=obj
    k=kernel(x,x,best,scaler,family);return best,trace,diagnostic(k,y),k


def prepare(part,fit,assess,seed,on_stage=None,scaling=False):
    fit=np.asarray(fit);assess=np.asarray(assess);x=part.X_angle;n=x.shape[1];ix=np.r_[fit,assess]
    if set(fit)&set(assess) or set(part.storm_id[fit])&set(part.storm_id[assess]):raise ValueError("Storm leakage")
    def align(f,width):
        v=np.full((*x.shape[:2],width),np.nan,np.float32);v[ix]=f.reshape(len(ix),n,width);return v
    r=x[ix].reshape(-1,4,4);am={a:align(a_feature(r,a),A_WIDTH) for a in ("zero","classical","quantum")}
    bm={"zero":align(np.zeros((len(r),LANDMARKS)),LANDMARKS)}
    _,y,qi=balanced_rows(part,fit,seed);banks={}
    for source,fs in SOURCES.items():
        z=descriptor(x,source=="scrambled") if source!="local" else x
        l,ids,scaler=landmark_bank(z,fit);q=z[qi[:,0],qi[:,1]];r=z[ix].reshape(-1,4,4)
        meta={};grams={}
        for f in fs:
            if on_stage:on_stage(f"alignment {source} / {f}")
            t=perf_counter();p,trace,diag,k=candidate_search(q,y,scaler,f,seed);grams[f]=k
            gram=kernel(l,l,p,scaler,f);white,eig=whitening(gram)
            bm[source+"_"+f]=align(transform(kernel(r,l,p,scaler,f),white),LANDMARKS)
            meta[f]=dict(params=p.tolist(),trace=trace,diagnostic=diag,gram_eigenvalues=eig.tolist(),whitening=white.tolist(),
                seconds=perf_counter()-t,fit_pairs=len(fit)*n*LANDMARKS,assessment_pairs=len(assess)*n*LANDMARKS,
                gram_pairs=LANDMARKS**2,alignment_pair_evaluations=TRIALS*len(q)**2)
        if "rbf" in grams:
            center=lambda k:k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()
            c=center(grams["rbf"])
            for f,k in grams.items():
                g=center(k);meta[f]["diagnostic"]["centered_rbf_similarity"]=float(np.sum(c*g)/max(np.linalg.norm(c)*np.linalg.norm(g),1e-15))
        if source=="topo":
            bm["topo_linear"]=align(scaler.transform(r.reshape(-1,16)),16)
        banks[source]=dict(landmark_indices=ids.tolist(),landmark_histories=l.tolist(),rbf_mean=scaler.mean_.tolist(),rbf_scale=scaler.scale_.tolist(),
            alignment_indices=qi.tolist(),alignment_labels=y.tolist(),models=meta)
    return am,bm,dict(sources=banks,topology=topology_record())

def noisy_shots(ap,raw,bank,seed,fold,rep,shape):
    return shots12(ap,raw,bank["sources"]["topo"],seed,fold,rep,shape)

def noise_maps(part,va,bank,fold,stage=None):
    local=part.X_angle[va].reshape(-1,4,4);x=descriptor(part.X_angle)[va].reshape(-1,4,4);bank=bank["sources"]["topo"];l=np.array(bank["landmark_histories"]);p=np.array(bank["models"]["quantum"]["params"])
    if stage:stage("noise parity")
    par=parity(l[:4],l[4:8],p)
    # A reference parity with ideal density and exact expectations on unlabeled local rows.
    a_ref=local[:2].reshape(-1,4);ap=np.diagonal(a_density(a_ref,A_SEED,profiles()["ideal"]),axis1=1,axis2=2).real
    error=float(abs(expectation(ap)-a_exact(a_ref,A,A_SEED)).max())
    if error>1e-8:raise ValueError("Branch A ideal parity")
    t=perf_counter()
    ap=[]
    for i in range(0,len(x),128):
        ap.append(probabilities(local[i:i+128].reshape(-1,4),A_SEED,profiles()["moderate"]))
        if stage:stage(f"A noise {min(i+128,len(x))}/{len(x)} trajectories")
    ap=np.concatenate(ap)
    raw=survival(x,l,p,on_chunk=lambda d,n:stage(f"B noise {d}/{n} trajectories") if stage else None)
    white=np.array(bank["models"]["quantum"]["whitening"]);shape=part.y[va].shape
    ma=expectation(ap).reshape(*shape,A_WIDTH).astype(np.float32);mb=transform(raw,white).reshape(*shape,LANDMARKS)
    meta=dict(parity=par,a_ideal_error=error,seconds=perf_counter()-t,a_circuits=len(ap),b_pairs=raw.size,
              a_shots_per_replicate=len(ap)*SHOTS,b_shots_per_replicate=raw.size*SHOTS,channel_rates=list(profiles()["moderate"]),
              b_single_qubit_logical_gates_per_pair=52,b_two_qubit_logical_gates_per_pair=32)
    return ma,mb,ap,raw,meta

