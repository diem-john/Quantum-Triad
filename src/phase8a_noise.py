"""Frozen four-wire A circuit: exact density simulation and joint shot sampling.

Rates are logical-operation error probabilities, not hardware calibration.
Depolarization uses total nonidentity Pauli probability (1 or 2 wires).
"""
from __future__ import annotations
import numpy as np
from src.phase5b_screen import normalized_angles,_product,_reupload,_layer_matrix
from src.phase5_diagnostics import BASIS,BITS,Z,_rz,_ry

RATES=(.001,.005,.01,.02,.05)
CHANNELS=("depol1","depol2","amplitude","phase","readout")
SHOTS=(128,512,2048,8192)
SEEDS=(42,43,44)
MODELS=("qstgnn_angle_a__all__fixed","qstgnn_angle_a__all__bo")
MILD=(.001,.005,.001,.001,.005)
MODERATE=(.005,.02,.005,.005,.02)
ZERO=(0.,)*5

def profiles():
    out={"ideal":ZERO}
    for i,c in enumerate(CHANNELS):
        for p in RATES:
            out[f"{c}_{p:g}"]=tuple(p if i==j else 0. for j in range(5))
    out.update(mild=MILD,moderate=MODERATE)
    return out

def conditions():
    out=[dict(id=n,profile=n,shots=0,replicate=0) for n in profiles()]
    out += [dict(id=f"{p}_shots{n}_r{r}",profile=p,shots=n,replicate=r)
            for p in ("ideal","moderate") for n in SHOTS for r in range(1,4)]
    return out

def _flip(w):
    return BASIS^(1<<(3-w))

def _unitary(rho,u,w):
    """Apply U rho U† on one wire; u can be per-row or constant."""
    n=len(rho)
    a=rho.reshape((n,)+(2,)*8)
    for ax,m in ((1+w,u),(5+w,u.conj())):
        a=np.moveaxis(a,ax,-1)
        if m.ndim==2: a=a@m.T
        else: a=np.einsum("n...i,nji->n...j",a,m,optimize=True)
        a=np.moveaxis(a,-1,ax)
    return a.reshape(n,16,16)

def _rx(theta):
    u=np.empty((len(theta),2,2),dtype=complex)
    u[:,0,0]=u[:,1,1]=np.cos(theta/2)
    u[:,0,1]=u[:,1,0]=-1j*np.sin(theta/2)
    return u

def _twirl(rho,w):
    # Fully depolarizing local map I/2 tensor partial trace.
    flip=_flip(w)
    sign=(BITS[:,w,None]==BITS[None,:,w])
    return .5*sign*(rho+rho[:,flip,:][:,:,flip])

def _noise(rho,wires,rates):
    p=rates[0] if len(wires)==1 else rates[1]
    if p:
        mixed=rho
        for w in wires: mixed=_twirl(mixed,w)
        d=4**len(wires)
        alpha=p*d/(d-1)
        rho=(1-alpha)*rho+alpha*mixed
    gamma,phase=rates[2:4]
    for w in wires:
        if gamma:
            z=np.flatnonzero(BITS[:,w]==0);o=_flip(w)[z]
            k=np.where(BITS[:,w],np.sqrt(1-gamma),1.)
            result=rho*k[None,:,None]*k[None,None,:]
            result[:,z[:,None],z]+=gamma*rho[:,o[:,None],o]
            rho=result
        if phase:
            s=1-2*BITS[:,w]
            rho=rho*((1-phase)+phase*s[:,None]*s[None,:])
    return rho

def density(rows,seed,rates):
    rates=tuple(rates)
    if len(rates)!=5 or not np.isfinite(rates).all() or any(not 0<=p<=.05 for p in rates):
        raise ValueError("Unregistered logical error rates.")
    theta,_=normalized_angles(rows,"half")
    rho=np.zeros((len(theta),16,16),complex);rho[:,0,0]=1
    weights=np.random.RandomState(seed).standard_normal((2,4,3))
    for layer in range(2):
        for w in range(4):
            rho=_noise(_unitary(rho,_rx(theta[:,w]),w),(w,),rates)
        for w,(a,b,c) in enumerate(weights[layer]):
            rho=_noise(_unitary(rho,_rz(c)@_ry(b)@_rz(a),w),(w,),rates)
        for w in range(4):
            j=(w+layer+1)%4
            perm=BASIS^(BITS[:,w]<<(3-j))
            rho=_noise(rho[:,perm,:][:,:,perm],(w,j),rates)
    return rho

def physicality(rho,atol=1e-9):
    err={"trace_error":float(np.max(np.abs(np.trace(rho,axis1=1,axis2=2)-1))),
         "hermiticity_error":float(np.max(np.abs(rho-rho.conj().transpose(0,2,1)))),
         "minimum_eigenvalue":float(np.min(np.linalg.eigvalsh(rho)))}
    if err["trace_error"]>atol or err["hermiticity_error"]>atol or err["minimum_eigenvalue"] < -atol:
        raise ValueError(f"Nonphysical density matrix: {err}")
    return err

def readout(probs,p):
    for w in range(4):
        if p: probs=(1-p)*probs+p*probs[:,_flip(w)]
    return probs

def validate_probs(p):
    if p.ndim!=2 or p.shape[1]!=16 or not np.isfinite(p).all() or p.min() < -1e-10 or not np.allclose(p.sum(1),1,atol=1e-10,rtol=0):
        raise ValueError("Invalid joint probability distribution.")
    p=np.maximum(p,0)
    return p/p.sum(1,keepdims=True)

def probabilities(rows,seed,rates,chunk=256):
    if chunk<1:raise ValueError("Positive chunk required.")
    if tuple(rates)==ZERO:
        theta,_=normalized_angles(rows,"half")
        weights=np.random.RandomState(seed).standard_normal((2,4,3))
        state=_product(theta,"RX")@_layer_matrix(weights,0)
        state=_reupload(state,theta,"RX")@_layer_matrix(weights,1)
        return validate_probs(abs(state)**2)
    blocks=[]
    for i in range(0,len(rows),chunk):
        rho=density(rows[i:i+chunk],seed,rates)
        if not np.allclose(np.trace(rho,axis1=1,axis2=2),1,atol=1e-10,rtol=0):
            raise ValueError("Density trace changed.")
        diag=np.diagonal(rho,axis1=1,axis2=2)
        if np.max(abs(diag.imag))>1e-10:raise ValueError("Complex joint probabilities.")
        blocks.append(readout(diag.real,rates[-1]))
    return validate_probs(np.concatenate(blocks))

def expectation(p):
    return validate_probs(p)@Z

def shot_expectation(p,seed,profile,shots,replicate):
    """Independent draws per occurrence, shared bitstrings across all four Zs."""
    p=validate_probs(p)
    if profile not in ("ideal","moderate") or shots not in SHOTS or replicate not in (1,2,3):
        raise ValueError("Unregistered shot scenario.")
    rng=np.random.default_rng(np.random.SeedSequence([8501,seed,int(profile=="moderate"),shots,replicate]))
    # Sequential conditional binomials exactly implement a multinomial,
    # without requiring NumPy's newer vectorized multinomial interface.
    counts=np.empty_like(p,dtype=np.int64)
    remaining=np.full(len(p),shots,dtype=np.int64)
    for j in range(15):
        mass=p[:,j:].sum(1)
        q=np.divide(p[:,j],mass,out=np.zeros_like(mass),where=mass>0)
        counts[:,j]=rng.binomial(remaining,np.clip(q,0,1))
        remaining-=counts[:,j]
    counts[:,15]=remaining
    return counts@Z/shots

def reference_probs(rows,seed,rates):
    """Independent PennyLane default.mixed with explicit two-wire Kraus operators."""
    import pennylane as qml
    theta,_=normalized_angles(rows,"half")
    weights=np.random.RandomState(seed).standard_normal((2,4,3))
    pauli=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    p1,p2,g,f,r=rates
    kraus=[np.sqrt(1-p2)*np.eye(4)]+[np.sqrt(p2/15)*np.kron(a,b) for i,a in enumerate(pauli) for j,b in enumerate(pauli) if i or j]
    def noise(wires):
        if len(wires)==1 and p1:qml.DepolarizingChannel(p1,wires=wires[0])
        if len(wires)==2 and p2:qml.QubitChannel(kraus,wires=wires)
        for w in wires:
            if g:qml.AmplitudeDamping(g,wires=w)
            if f:qml.PhaseFlip(f,wires=w)
    @qml.qnode(qml.device("default.mixed",wires=4))
    def circuit(t):
        for layer in range(2):
            for w in range(4):
                qml.RX(t[w],wires=w);noise([w])
            for w,(a,b,c) in enumerate(weights[layer]):
                qml.Rot(a,b,c,wires=w);noise([w])
            for w in range(4):
                j=(w+layer+1)%4
                qml.CNOT(wires=[w,j]);noise([w,j])
        for w in range(4):
            if r:qml.BitFlip(r,wires=w)
        return qml.probs(wires=range(4))
    return validate_probs(np.stack([circuit(t) for t in theta]))
