"""Independent PennyLane and CUDA-Q comparisons for shortlisted circuits."""
import numpy as np

from src.phase4_features import fidelity_features
from src.phase5b_screen import normalized_angles,a_exact,b_state,product_kernel


def pennylane_a(rows,c,seed):
    import pennylane as qml
    theta,_=normalized_angles(rows,c["span"])
    w=np.random.RandomState(seed).standard_normal((2,4,3))
    dev=qml.device("default.qubit",wires=4)
    @qml.qnode(dev)
    def kernel(q):
        def encode():
            for j in range(4):
                (qml.RX if c["axis"]=="RX" else qml.RY)(q[j],wires=j)
        encode()
        for layer in range(c["depth"]):
            if layer and c["reupload"]:encode()
            for j in range(4):qml.Rot(*w[layer,j],wires=j)
            for j in range(4):qml.CNOT(wires=[j,(j+layer+1)%4])
        return [qml.expval(qml.PauliZ(j)) for j in range(4)]
    return np.stack([np.asarray(kernel(q),dtype=float) for q in theta])


def pennylane_b(rows,c):
    import pennylane as qml
    theta,u=normalized_angles(rows,c["span"])
    coupling=2*c["coupling"]*(u*np.roll(u,-1,axis=1))
    dev=qml.device("default.qubit",wires=4)
    @qml.qnode(dev)
    def kernel(q,z):
        for j in range(4):qml.RY(q[j],wires=j)
        if c["coupling"]!=0:
            for j in range(4):qml.IsingZZ(z[j],wires=[j,(j+1)%4])
        return qml.state()
    return np.stack([np.asarray(kernel(q,z),dtype=np.complex128) for q,z in zip(theta,coupling)])


def parity_candidate(c,rows,seed,atol,backend="pennylane",target=None):
    if backend not in ("pennylane","cudaq"):raise ValueError("Unknown simulator.")
    if backend=="cudaq":
        from src import phase5b_cudaq as cq
        cq.configure(target)
    elif target is not None:raise ValueError("PennyLane has no CUDA-Q target.")
    if c["family"]=="a_quantum":
        exact=a_exact(rows,c,seed)
        ref=pennylane_a(rows,c,seed)
        other=cq.a_features(rows,c,seed) if backend=="cudaq" else ref
        metric="Pauli-Z expectation"
        closed_error=float(np.abs(exact-np.cos(normalized_angles(rows,c["span"])[0])).max()) if c["depth"]==0 else None
    elif c["family"]=="b_quantum":
        state=b_state(rows,c);exact=fidelity_features(state,state)
        p=pennylane_b(rows,c);ref=fidelity_features(p,p)
        if backend=="cudaq":
            q=cq.b_states(rows,c);other=fidelity_features(q,q)
        else:other=ref
        metric="pure-state fidelity Gram"
        closed_error=float(np.abs(exact-product_kernel(rows,rows,c["span"])).max()) if c["coupling"]==0 else None
    else:raise ValueError("Only quantum candidates require circuit parity.")
    errors={"analytic_vs_pennylane_max_abs_error":float(np.abs(exact-ref).max()),
            "backend_vs_analytic_max_abs_error":float(np.abs(other-exact).max()),
            "backend_vs_pennylane_max_abs_error":float(np.abs(other-ref).max())}
    passed=all(np.isfinite(v) and v<=atol for v in errors.values()) and (closed_error is None or closed_error<=atol)
    return {"candidate_id":c["id"],"seed":seed,"rows":len(rows),"metric":metric,"backend":backend,"target":target,
            **errors,"classical_equivalent_closed_form_max_abs_error":closed_error,"tolerance":atol,"passed":bool(passed)}
