"""Physics-guided trainable fidelity and matched classical kernels, fit-only.

Four-qubit production circuit. 6/8-wire ideal-only diagnostics are an
explicit conditional scaling probe, not candidates promoted to the final model.
"""
from __future__ import annotations
import numpy as np
from time import perf_counter
from types import SimpleNamespace
from src.phase11d_kernel import histories,landmark_bank,whitening,transform,LANDMARKS,RIDGE
from src.phase11_kernel import _prob,SHOTS
from src.phase5b_screen import a_exact,classical_a
from src.phase5c_features import A,SINE
from src.phase5_diagnostics import BITS,Z
from src.phase8a_noise import probabilities,expectation,shot_expectation,readout,_unitary,_noise,density as a_density
from src.phase8b_noise import profiles,_ry,_noise_adjoint,effect_physicality
from src.phase11d_kernel import _rz

FAMILIES=("rbf","poly","sep","quantum")
TRIALS=24
ALIGN_PER_CLASS=64
A_SEED=42
A_WIDTH=16
PAIRS=((0,1),(0,2),(0,3),(1,2))
FIXED_A_CONTROL=SINE
# Four local scales plus four interaction scales (wind/delta, wind/distance,
# wind/coast, delta/distance); each shared across chronological uploads.
BASE=np.array([1.,1.,1.,1.,.75,.75,.75,.75])

def ops(x,p,interacting=True):
    x=histories(x);p=np.asarray(p,float)
    if p.shape!=(8,) or not np.isfinite(p).all() or (p<0).any():raise ValueError("Bad circuit parameters")
    u=x/np.pi;out=[]
    for t in range(4):
        for j in range(4):
            # Delta-wind and coastal exposure repeat in benchmark; upload once.
            if t and j in (1,3):continue
            out += [("ry",(j,),np.pi*(u[:,t,j]+1)/2*p[j]),
                    ("rz",(j,),np.pi*u[:,t,j]/2*p[j])]
        if interacting:
            for k,(i,j) in enumerate(PAIRS):out.append(("zz",(i,j),2*p[4+k]*u[:,t,i]*u[:,t,j]))
    return out

def state(x,p,interacting=True,n=4):
    if n not in (4,6,8):raise ValueError("Unregistered diagnostic width")
    x=histories(x);bits=((np.arange(2**n)[:,None]>>np.arange(n-1,-1,-1))&1);z=1-2*bits
    v=np.zeros((len(x),2**n),complex);v[:,0]=1
    seq=ops(x,p,interacting)
    # Additional diagnostic wires encode wind/distance change at observed times;
    # no additional information beyond same trajectories.
    if n>4:
        u=x/np.pi
        for j in range(4,n):
            t=1+(j-4)//2;c=0 if j%2==0 else 2
            delta=u[:,t,c]-u[:,t-1,c]
            seq += [("ry",(j,),np.pi*delta),("rz",(j,),np.pi*u[:,t,c]/2)]
            if interacting:seq.append(("zz",(c,j),2*p[4]*u[:,t,c]*delta))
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
    if max(res.values())>1e-8:raise ValueError("Phase12 circuit parity failed")
    return {**res,"passed":True}

def alignment(k,y):
    """Centered alignment on a balanced storm-weighted sample, not outer labels."""
    y=np.asarray(y,float);v=2*y-1;v-=v.mean()
    z=k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()
    norm=np.linalg.norm(z)*np.dot(v,v)
    return float(v@z@v/norm) if norm>1e-15 else 0.

def diagnostic(k,y):
    ev=np.linalg.eigvalsh((k+k.T)/2);ev=np.maximum(ev,0);d=ev.sum()**2/max(np.sum(ev**2),1e-15)
    off=~np.eye(len(k),dtype=bool);same=(y[:,None]==y)&off;diff=(y[:,None]!=y)&off
    return dict(alignment=alignment(k,y),effective_rank=float(d),off_mean=float(k[off].mean()),
                off_std=float(k[off].std()),within=float(k[same].mean()),between=float(k[diff].mean()))

def balanced_rows(part,fit,seed):
    y=part.y[fit].ravel();storms=np.repeat(part.storm_id[fit],part.y.shape[1]);rng=np.random.default_rng(seed)
    n=min(ALIGN_PER_CLASS,int(y.sum()),int((1-y).sum()))
    if n<2:raise ValueError("Insufficient both-class fit trajectories")
    out=[]
    for c in (0,1):
        ix=np.flatnonzero(y==c);_,inv,count=np.unique(storms[ix],return_inverse=True,return_counts=True)
        w=1/count[inv];out.extend(rng.choice(ix,n,replace=False,p=w/w.sum()).tolist())
    out=np.asarray(out,int)
    return part.X_angle[fit].reshape(-1,4,4)[out],y[out],np.column_stack([fit[out//part.y.shape[1]],out%part.y.shape[1]])

def classic(x,l,p,scaler,family):
    # Four physically grouped learned channel scales and overall bandwidth.
    # Standardize using fit only, flatten every observed timestep.
    a=scaler.transform(histories(x).reshape(-1,16))*np.tile(np.asarray(p[:4]),4)
    b=scaler.transform(histories(l).reshape(-1,16))*np.tile(np.asarray(p[:4]),4)
    if family=="rbf":
        dist=np.maximum(0,(a*a).sum(1)[:,None]+(b*b).sum(1)[None,:]-2*a@b.T)
        return np.exp(-p[4]*dist/16)
    # normalized degree-2 homogeneous polynomial on augmented vectors; PSD,
    # [0,1], diagonal 1, with fitted channel scaling and offset.
    a=np.column_stack([a,np.full(len(a),p[4])]);b=np.column_stack([b,np.full(len(b),p[4])])
    a/=np.linalg.norm(a,axis=1)[:,None];b/=np.linalg.norm(b,axis=1)[:,None]
    return _prob((a@b.T)**2)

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

def scaling_probe(x,y,p):
    """Fixed selected 4q parameter scaling diagnostic on fit rows only."""
    out=[]
    for n in (4,6,8):
        t=perf_counter();k=fidelity(x,x,p,True,n)
        out.append(dict(qubits=n,seconds=perf_counter()-t,**diagnostic(k,y)))
    return out

def a_feature(x,kind):
    x=histories(x);rows=x.reshape(-1,4)
    if kind=="zero":return np.zeros((len(x),A_WIDTH),np.float32)
    if kind=="quantum":f=a_exact(rows,A,A_SEED)
    elif kind=="classical":f=classical_a(rows,FIXED_A_CONTROL,A_SEED)
    else:raise ValueError("Unknown A pathway")
    return f.reshape(len(x),A_WIDTH).astype(np.float32)

def prepare(part,fit,assess,seed,on_stage=None,scaling=False):
    """Train all four kernels on the SAME balanced fit sample; fit-only bank.
    Store raw coordinates and traces for independent verification."""
    fit=np.asarray(fit);assess=np.asarray(assess);x=part.X_angle;n=x.shape[1]
    if set(fit)&set(assess) or set(part.storm_id[fit])&set(part.storm_id[assess]):raise ValueError("Storm leakage")
    start=perf_counter();l,ids,scaler=landmark_bank(x,fit);q,y,qi=balanced_rows(part,fit,seed)
    ix=np.concatenate([fit,assess]);r=x[ix].reshape(-1,4,4);Amap={};Bmap={};meta={};grams={}
    def align(f,width):
        v=np.full((*x.shape[:2],width),np.nan,np.float32);v[ix]=f.reshape(len(ix),n,width);return v
    for a in ("zero","classical","quantum"):Amap[a]=align(a_feature(r,a),A_WIDTH)
    Bmap["zero"]=align(np.zeros((len(r),LANDMARKS)),LANDMARKS)
    for f in FAMILIES:
        if on_stage:on_stage("alignment "+f)
        t=perf_counter();p,trace,diag,k=candidate_search(q,y,scaler,f,seed);grams[f]=k
        gram=kernel(l,l,p,scaler,f);white,eig=whitening(gram)
        braw=kernel(r,l,p,scaler,f);Bmap[f]=align(transform(braw,white),LANDMARKS)
        meta[f]=dict(params=p.tolist(),trace=trace,diagnostic=diag,gram_eigenvalues=eig.tolist(),whitening=white.tolist(),
            seconds=perf_counter()-t,fit_pairs=len(fit)*n*LANDMARKS,assessment_pairs=len(assess)*n*LANDMARKS,
            gram_pairs=LANDMARKS**2,alignment_pair_evaluations=TRIALS*len(q)**2)
    # Relative centered Gram similarity to tuned RBF; not a hardness proof.
    def centered(k):return k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()
    c=centered(grams["rbf"])
    for f in FAMILIES:
        g=centered(grams[f]);meta[f]["diagnostic"]["centered_rbf_similarity"]=float(np.sum(c*g)/max(np.linalg.norm(c)*np.linalg.norm(g),1e-15))
    # Fit-only fixed 11D kernel and Branch A geometry for context.
    from src.phase11d_kernel import ideal_kernel,COUPLING
    a_diag={}
    for name in ("classical","quantum"):
        af=a_feature(q,name).astype(float);a_diag[name]=diagnostic(af@af.T/af.shape[1],y)
    bank=dict(landmark_indices=ids.tolist(),landmark_histories=l.tolist(),rbf_mean=scaler.mean_.tolist(),rbf_scale=scaler.scale_.tolist(),
              alignment_indices=qi.tolist(),alignment_labels=y.tolist(),models=meta,a_diagnostics=a_diag,
              fixed_11d=diagnostic(ideal_kernel(q,q,COUPLING),y),
              scaling=scaling_probe(q,y,np.array(meta["quantum"]["params"])) if scaling else [],
              seconds=perf_counter()-start)
    return Amap,Bmap,bank

def noise_maps(part,va,bank,fold,stage=None):
    x=part.X_angle[va].reshape(-1,4,4);l=np.array(bank["landmark_histories"]);p=np.array(bank["models"]["quantum"]["params"])
    if stage:stage("noise parity")
    par=parity(l[:4],l[4:8],p)
    # A reference parity with ideal density and exact expectations on fit landmarks.
    ap=np.diagonal(a_density(l[:2].reshape(-1,4),A_SEED,profiles()["ideal"]),axis1=1,axis2=2).real
    error=float(abs(expectation(ap)-a_exact(l[:2].reshape(-1,4),A,A_SEED)).max())
    if error>1e-8:raise ValueError("Branch A ideal parity")
    t=perf_counter()
    ap=[]
    for i in range(0,len(x),128):
        ap.append(probabilities(x[i:i+128].reshape(-1,4),A_SEED,profiles()["moderate"]))
        if stage:stage(f"A noise {min(i+128,len(x))}/{len(x)} trajectories")
    ap=np.concatenate(ap)
    raw=survival(x,l,p,on_chunk=lambda d,n:stage(f"B noise {d}/{n} trajectories") if stage else None)
    white=np.array(bank["models"]["quantum"]["whitening"]);shape=part.y[va].shape
    ma=expectation(ap).reshape(*shape,A_WIDTH).astype(np.float32);mb=transform(raw,white).reshape(*shape,LANDMARKS)
    meta=dict(parity=par,a_ideal_error=error,seconds=perf_counter()-t,a_circuits=len(ap),b_pairs=raw.size,
              a_shots_per_replicate=len(ap)*SHOTS,b_shots_per_replicate=raw.size*SHOTS,channel_rates=list(profiles()["moderate"]),
              b_single_qubit_logical_gates_per_pair=40,b_two_qubit_logical_gates_per_pair=32)
    return ma,mb,ap,raw,meta

def noisy_shots(ap,raw,bank,seed,fold,rep,shape):
    domain=int(np.random.SeedSequence([12041,seed,fold,rep]).generate_state(1)[0])
    a=shot_expectation(ap,domain,"moderate",SHOTS,rep).reshape(*shape,A_WIDTH).astype(np.float32)
    r=np.random.default_rng(np.random.SeedSequence([12042,seed,fold,rep])).binomial(SHOTS,_prob(raw))/SHOTS
    b=transform(r,np.array(bank["models"]["quantum"]["whitening"])).reshape(*shape,LANDMARKS)
    return a,b
