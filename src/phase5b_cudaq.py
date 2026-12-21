"""CUDA-Q execution of shortlisted Phase 5B ideal circuits."""
import numpy as np
import cudaq
from cudaq import spin

from src.phase5b_screen import normalized_angles


@cudaq.kernel
def a_kernel(theta:list[float],weights:list[float],axis:int,depth:int,reupload:int):
    q=cudaq.qvector(4)
    for i in range(4):
        if axis==0:
            rx(theta[i],q[i])
        else:
            ry(theta[i],q[i])
    for layer in range(depth):
        if layer>0:
            if reupload==1:
                for i in range(4):
                    if axis==0:
                        rx(theta[i],q[i])
                    else:
                        ry(theta[i],q[i])
        for i in range(4):
            offset=layer*12+i*3
            rz(weights[offset],q[i])
            ry(weights[offset+1],q[i])
            rz(weights[offset+2],q[i])
        for i in range(4):
            j=(i+layer+1)%4
            x.ctrl(q[i],q[j])


@cudaq.kernel
def b_kernel(theta:list[float],couplings:list[float],interaction:int):
    q=cudaq.qvector(4)
    for i in range(4):
        ry(theta[i],q[i])
    if interaction==1:
        for i in range(4):
            j=(i+1)%4
            x.ctrl(q[i],q[j])
            rz(couplings[i],q[j])
            x.ctrl(q[i],q[j])


def configure(target):
    if target not in ("nvidia","qpp-cpu") or not cudaq.has_target(target):
        raise ValueError("Explicit available CUDA-Q target required.")
    if target=="nvidia" and cudaq.num_available_gpus()<1:
        raise RuntimeError("NVIDIA GPU requested but no GPU is visible.")
    cudaq.set_target(target)


def a_features(rows,c,seed):
    theta,_=normalized_angles(rows,c["span"])
    w=np.random.RandomState(seed).standard_normal((2,4,3)).reshape(-1).tolist()
    return np.asarray([[cudaq.observe(a_kernel,spin.z(i),q.tolist(),w,0 if c["axis"]=="RX" else 1,
                       c["depth"],int(c["reupload"])).expectation() for i in range(4)] for q in theta],dtype=float)


def b_states(rows,c):
    theta,u=normalized_angles(rows,c["span"])
    coupling=2*c["coupling"]*(u*np.roll(u,-1,axis=1))
    basis=[format(i,"04b") for i in range(16)]
    return np.stack([np.asarray(cudaq.get_state(b_kernel,q.tolist(),z.tolist(),int(c["coupling"]!=0)).amplitudes(basis),
                    dtype=np.complex128) for q,z in zip(theta,coupling)])
