"""Noisy compute-uncompute survival probabilities for the frozen B map.

The adjoint of the noisy inverse circuit acts on the readout effect. Its
contraction with the forward noisy state is exactly the sequential-circuit
probability, not the Hilbert-Schmidt overlap of two noisy prepared states.
Logical IsingZZ gates receive the same two-wire channel convention as 8A.
"""
from __future__ import annotations
import numpy as np
from src.phase5b_screen import normalized_angles,b_state
from src.phase4_features import fidelity_features
from src.phase5c_features import B
from src.phase5_diagnostics import BITS,ZZ_RING
from src.phase8a_noise import (_unitary,_noise,_twirl,_flip,readout,validate_probs,
    physicality,ZERO,MILD,MODERATE,SEEDS)

MODELS=("qstgnn_b32","qstgnn_angle_b32","qstgnn_angle_ab32")
SHOTS=(2048,8192)
def profiles():
    return {"ideal":ZERO,"mild":MILD,"moderate":MODERATE,
            "amplitude_0.05":(0.,0.,.05,0.,0.),"phase_0.05":(0.,0.,0.,.05,0.)}

def conditions():
    out=[dict(id=n,profile=n,shots=0,replicate=0) for n in profiles()]
    out += [dict(id=f"{p}_shots{n}_r{r}",profile=p,shots=n,replicate=r)
            for p in ("ideal","moderate") for n in SHOTS for r in range(1,4)]
    return out

def _rates(rates):
    rates=tuple(rates)
    if rates not in profiles().values():raise ValueError("Unregistered 8B profile.")
    return rates

def _ry(theta):
    c,s=np.cos(theta/2),np.sin(theta/2)
    u=np.empty((len(theta),2,2),complex)
    u[:,0,0]=u[:,1,1]=c;u[:,0,1]=-s;u[:,1,0]=s
    return u

def _zz(rho,a,w):
    d=np.exp(-.5j*a[:,None]*ZZ_RING[None,:,w])
    return rho*d[:,:,None]*d[:,None,:].conj()

def _angles(rows):
    theta,u=normalized_angles(rows,B["span"])
    return theta,2*B["coupling"]*u*np.roll(u,-1,axis=1)

def _noise_adjoint(e,wires,rates):
    """Reverse order and adjoint of each CPTP component in 8A's channel."""
    gamma,phase=rates[2:4]
    for w in reversed(wires):
        if phase:
            s=1-2*BITS[:,w];e=e*((1-phase)+phase*s[:,None]*s[None,:])
        if gamma:
            z=np.flatnonzero(BITS[:,w]==0);o=_flip(w)[z]
            k=np.where(BITS[:,w],np.sqrt(1-gamma),1.)
            result=e*k[None,:,None]*k[None,None,:]
            result[:,o[:,None],o]+=gamma*e[:,z[:,None],z]
            e=result
    p=rates[0] if len(wires)==1 else rates[1]
    if p:
        mixed=e
        for w in wires:mixed=_twirl(mixed,w)
        d=4**len(wires);a=p*d/(d-1);e=(1-a)*e+a*mixed
    return e

def forward_density(rows,rates):
    rates=_rates(rates);theta,z=_angles(rows)
    rho=np.zeros((len(theta),16,16),complex);rho[:,0,0]=1
    for w in range(4):rho=_noise(_unitary(rho,_ry(theta[:,w]),w),(w,),rates)
    for w in range(4):rho=_noise(_zz(rho,z[:,w],w),(w,(w+1)%4),rates)
    return rho

def inverse_effect(landmarks,rates):
    """Effect E_l = (noisy inverse U_l)^†(readout POVM for 0000)."""
    rates=_rates(rates);theta,z=_angles(landmarks)
    # Final readout is independent symmetric classical bit flip.
    w=BITS.sum(axis=1);r=rates[-1]
    diag=(1-r)**(4-w)*r**w
    e=np.broadcast_to(np.diag(diag).astype(complex),(len(theta),16,16)).copy()
    # Inverse circuit runs reversed ZZ then reversed RY; adjoint reverses
    # that order and applies noise adjoint BEFORE conjugating with U_l.
    for i in range(4):e=_unitary(_noise_adjoint(e,(i,),rates),_ry(theta[:,i]),i)
    for i in range(4):e=_zz(_noise_adjoint(e,(i,(i+1)%4),rates),z[:,i],i)
    return e

def effect_physicality(e,atol=1e-9):
    herm=float(np.max(abs(e-e.conj().transpose(0,2,1))))
    eig=np.linalg.eigvalsh(e);lo=float(eig.min());hi=float(eig.max())
    if herm>atol or lo<-atol or hi>1+atol:raise ValueError("Nonphysical survival POVM.")
    return dict(effect_hermiticity_error=herm,effect_minimum_eigenvalue=lo,effect_maximum_eigenvalue=hi)

def direct_probabilities(rows,landmarks,rates):
    """Direct full circuit for paired inputs (small independent algorithm check)."""
    if len(rows)!=len(landmarks):raise ValueError("Pair lengths differ.")
    rho=forward_density(rows,rates);theta,z=_angles(landmarks)
    for i in reversed(range(4)):rho=_noise(_zz(rho,-z[:,i],i),(i,(i+1)%4),rates)
    for i in reversed(range(4)):rho=_noise(_unitary(rho,_ry(-theta[:,i]),i),(i,),rates)
    physicality(rho)
    return validate_probs(readout(np.diagonal(rho,axis1=1,axis2=2).real,rates[-1]))

def survival(rows,landmarks,rates,chunk=256,force_density=False):
    rates=_rates(rates)
    if chunk<1:raise ValueError("Positive chunk required.")
    if rates==ZERO and not force_density:
        return fidelity_features(b_state(rows,B),b_state(landmarks,B))
    e=inverse_effect(landmarks,rates);effect_physicality(e)
    ef=e.transpose(0,2,1).reshape(len(e),256).T
    out=[]
    for i in range(0,len(rows),chunk):
        rho=forward_density(rows[i:i+chunk],rates)
        if not np.allclose(np.trace(rho,axis1=1,axis2=2),1,atol=1e-10,rtol=0):
            raise ValueError("Invalid forward trace.")
        p=rho.reshape(len(rho),256)@ef
        if not np.isfinite(p).all() or np.max(abs(p.imag))>1e-10 or p.real.min()<-1e-10 or p.real.max()>1+1e-10:
            raise ValueError("Unphysical compute-uncompute probability.")
        out.append(np.clip(p.real,0,1))
    return np.concatenate(out)

def sample_survival(p,seed,profile,shots,replicate):
    """Each row occurrence/landmark pair has independent Bernoulli survival shots."""
    p=np.asarray(p,float)
    if p.ndim!=2 or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
        raise ValueError("Invalid survival probabilities.")
    if seed not in SEEDS or profile not in ("ideal","moderate") or shots not in SHOTS or replicate not in (1,2,3):
        raise ValueError("Invalid shot protocol.")
    rng=np.random.default_rng(np.random.SeedSequence([8601,seed,int(profile=="moderate"),shots,replicate]))
    return rng.binomial(shots,p)/shots

def reference_probs(rows,landmarks,rates):
    """Independent PennyLane full compute/uncompute with explicit Kraus channels."""
    import pennylane as qml
    rates=_rates(rates);x,ux=_angles(rows);l,ul=_angles(landmarks)
    if len(x)!=len(l):raise ValueError("Pair lengths differ.")
    pauli=[np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    p1,p2,g,f,r=rates
    kraus=[np.sqrt(1-p2)*np.eye(4)]+[np.sqrt(p2/15)*np.kron(a,b) for i,a in enumerate(pauli) for j,b in enumerate(pauli) if i or j]
    def noise(w):
        if len(w)==1 and p1:qml.DepolarizingChannel(p1,wires=w[0])
        if len(w)==2 and p2:qml.QubitChannel(kraus,wires=w)
        for i in w:
            if g:qml.AmplitudeDamping(g,wires=i)
            if f:qml.PhaseFlip(f,wires=i)
    @qml.qnode(qml.device("default.mixed",wires=4))
    def circ(a,b,c,d):
        for i in range(4):qml.RY(a[i],wires=i);noise([i])
        for i in range(4):
            w=[i,(i+1)%4];qml.IsingZZ(b[i],wires=w);noise(w)
        for i in reversed(range(4)):
            w=[i,(i+1)%4];qml.IsingZZ(-d[i],wires=w);noise(w)
        for i in reversed(range(4)):qml.RY(-c[i],wires=i);noise([i])
        for i in range(4):
            if r:qml.BitFlip(r,wires=i)
        return qml.probs(wires=range(4))
    return validate_probs(np.stack([circ(a,b,c,d) for a,b,c,d in zip(x,ux,l,ul)]))
