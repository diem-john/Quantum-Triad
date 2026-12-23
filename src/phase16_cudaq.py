"""All quantum executions here use CUDA-Q 0.16; no PennyLane fallback."""
import cudaq
import numpy as np
from tqdm import tqdm
from src.phase5b_cudaq import a_kernel
from src.phase5b_screen import normalized_angles
from src.phase16_analysis import edge_plan,born_probability

@cudaq.kernel
def topo_state(row:list[float],p:list[float]):
    q=cudaq.qvector(4)
    for t in range(4):
        for j in range(4):
            if t==0 or j!=3:
                u=row[t*4+j]/3.141592653589793
                ry(3.141592653589793*(u+1.0)*p[j]/2.0,q[j])
                rz(3.141592653589793*u*p[j]/2.0,q[j])
        x.ctrl(q[0],q[1])
        rz(2.0*p[4]*(row[t*4]/3.141592653589793)*(row[t*4+1]/3.141592653589793),q[1])
        x.ctrl(q[0],q[1])
        x.ctrl(q[0],q[2])
        rz(2.0*p[5]*(row[t*4]/3.141592653589793)*(row[t*4+2]/3.141592653589793),q[2])
        x.ctrl(q[0],q[2])
        x.ctrl(q[0],q[3])
        rz(2.0*p[6]*(row[t*4]/3.141592653589793)*(row[t*4+3]/3.141592653589793),q[3])
        x.ctrl(q[0],q[3])
        x.ctrl(q[1],q[3])
        rz(2.0*p[7]*(row[t*4+1]/3.141592653589793)*(row[t*4+3]/3.141592653589793),q[3])
        x.ctrl(q[1],q[3])

@cudaq.kernel
def embed_readout(q:cudaq.qview,angle:list[float]):
    for i in range(4):
        ry(angle[i],q[i])
        rz(angle[i]*0.5,q[i])
    for i in range(4):
        x.ctrl(q[i],q[(i+1)%4])
    for i in range(4):
        ry(angle[i]*0.5,q[i])
        rz(angle[i],q[i])
    x.ctrl(q[1],q[3])
    x.ctrl(q[0],q[2])

@cudaq.kernel
def head_state(angle:list[float]):
    q=cudaq.qvector(4)
    embed_readout(q,angle)

@cudaq.kernel
def edge_evolve(q:cudaq.qview,plan:list[int],offset:int,angle:float):
    pivot=plan[offset]
    if pivot!=5:
        swap(q[pivot],q[5])
    for k in range(5):
        if plan[offset+1+k]==1:
            x.ctrl(q[5],q[k])
    for k in range(5):
        if plan[offset+6+k]==1:
            x(q[k])
    rx.ctrl(angle,[q[0],q[1],q[2],q[3],q[4]],q[5])
    for k in range(5):
        if plan[offset+6+k]==1:
            x(q[k])
    for k in range(5):
        if plan[offset+1+k]==1:
            x.ctrl(q[5],q[k])
    if pivot!=5:
        swap(q[pivot],q[5])

@cudaq.kernel
def walk_kernel(start:list[int],plan:list[int],steps:int,angle:float):
    q=cudaq.qvector(6)
    for i in range(6):
        if start[i]==1:
            x(q[i])
    for step in range(steps):
        for j in range(len(plan)//11):
            edge_evolve(q,plan,11*j,angle)

def configure(seed):
    if not cudaq.has_target("nvidia") or cudaq.num_available_gpus()<1:
        raise RuntimeError("Phase16 requires CUDA-Q NVIDIA GPU; no CPU/PennyLane fallback")
    cudaq.set_target("nvidia")
    cudaq.set_random_seed(seed)
    if cudaq.get_target().name!="nvidia":
        raise RuntimeError("CUDA-Q target mismatch")


def state(kernel,n,*args):
    v=np.asarray(cudaq.get_state(kernel,*args).amplitudes([format(i,f"0{n}b")[::-1] for i in range(2**n)]),complex)
    if v.shape!=(2**n,) or abs(np.vdot(v,v).real-1)>5e-5:raise ValueError("CUDA-Q state norm")
    return v


def a_features(rows,desc="A CUDA-Q"):
    a,_=normalized_angles(rows,"half")
    w=np.random.RandomState(42).standard_normal((2,4,3)).reshape(-1).tolist()
    z=1-2*((np.arange(16)[:,None]>>np.arange(4))&1)
    # One circuit state per four-feature time vector; deduplicate exact rows.
    unique,inv=np.unique(a,axis=0,return_inverse=True)
    result=np.array([abs(state(a_kernel,4,v.tolist(),w,0,2,1))**2 @ z
                     for v in tqdm(unique,desc=desc,unit="circuit")])
    return result[inv]


def topo_states(rows,p,desc="B CUDA-Q"):
    arr=np.asarray(rows,float).reshape(-1,16)
    unique,inv=np.unique(arr,axis=0,return_inverse=True)
    result=np.stack([state(topo_state,4,r.tolist(),list(map(float,p))) for r in tqdm(unique,desc=desc,unit="circuit")])
    return result[inv]


def head_states(angles,desc="Readout fit CUDA-Q"):
    return np.stack([state(head_state,4,r.tolist()) for r in tqdm(angles,desc=desc,unit="circuit")])


def register_head(u,probe_angles):
    # CUDA-Q custom operations are row-major. The two endian conventions
    # are tested by exact state parity before measuring any class labels.
    reverse=[int(format(i,"04b")[::-1],2) for i in range(16)]
    cudaq.register_operation("p16_direct_readout",np.asarray(u,complex).ravel())
    cudaq.register_operation("p16_reversed_readout",np.asarray(u[np.ix_(reverse,reverse)],complex).ravel())

    @cudaq.kernel
    def direct(angle:list[float],noise:float):
        q=cudaq.qvector(4)
        embed_readout(q,angle)
        p16_direct_readout(q[0],q[1],q[2],q[3])
        if noise>0.0:
            cudaq.apply_noise(cudaq.BitFlipChannel,noise,q[0])

    @cudaq.kernel
    def reversed_order(angle:list[float],noise:float):
        q=cudaq.qvector(4)
        embed_readout(q,angle)
        p16_reversed_readout(q[0],q[1],q[2],q[3])
        if noise>0.0:
            cudaq.apply_noise(cudaq.BitFlipChannel,noise,q[0])

    expected=born_probability(head_states(probe_angles,"Readout parity"),u)
    errors={}
    for name,k in [("direct",direct),("reversed",reversed_order)]:
        try:
            # Verify quantum operation using exact observable probability.
            got=np.array([(1-cudaq.observe(k,cudaq.spin.z(0),a.tolist(),0.0).expectation())/2 for a in probe_angles])
            errors[name]=float(np.max(abs(expected-got)))
            if errors[name]<2e-4:return k,name,errors
        except Exception as ex:
            errors[name]=str(ex)
    raise RuntimeError(f"CUDA-Q readout parity failed: {errors}")


def sample_unit(k,angle,noise,shots):
    result=cudaq.sample(k,angle.tolist(),float(noise),shots_count=int(shots))
    counts={format(i,"04b")[::-1]:int(result.get(format(i,"04b")[::-1],0)) for i in range(16)}
    if sum(counts.values())!=shots or any(len(key)!=4 or set(key)-set("01") for key in counts):
        raise ValueError(f"Unexpected CUDA-Q measurement register {counts}")
    return sum(v for key,v in counts.items() if key[0]=="1")


def measure_head(k,angles,noise,shots,desc):
    return np.array([sample_unit(k,a,noise,shots) for a in tqdm(angles,desc=desc,unit="circuit")],dtype=np.int32)


def walk_args(edges,start,steps,t):
    plan=[]
    for u,w in edges:
        p,d,f=edge_plan(u,w)
        plan.extend([p]+[(d>>i)&1 for i in range(5)]+[(f>>i)&1 for i in range(5)])
    bits=[(int(start)>>i)&1 for i in range(6)]
    return bits,plan,int(steps),float(2*t/steps)


def walk_exact(edges,start,steps,t):
    return abs(state(walk_kernel,6,*walk_args(edges,start,steps,t)))**2


def walk_sample(edges,start,steps,t,shots):
    res=cudaq.sample(walk_kernel,*walk_args(edges,start,steps,t),shots_count=shots)
    out=np.zeros(64,dtype=int)
    for i in range(64):
        out[i]=int(res.get(format(i,"06b")[::-1],0))
    if out.sum()!=shots:raise ValueError("Bad shot count")
    return out
