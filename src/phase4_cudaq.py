"""CUDA-Q statevector implementation of the four-qubit fidelity map."""
import numpy as np
import cudaq


@cudaq.kernel
def zz_feature_state(features: list[float], couplings: list[float]):
    q = cudaq.qvector(4)
    for i in range(4):
        h(q[i])
        rz(2.0 * features[i], q[i])
    for i in range(4):
        j = (i + 1) % 4
        x.ctrl(q[i], q[j])
        rz(couplings[i], q[j])
        x.ctrl(q[i], q[j])


BASIS = [format(i, "04b") for i in range(16)]


def fidelity_state(row):
    row = np.asarray(row,dtype=np.float64)
    if row.shape!=(4,) or not np.isfinite(row).all():
        raise ValueError("Expected four finite input angles.")
    couplings=2*(np.pi-row)*(np.pi-np.roll(row,-1))
    result=cudaq.get_state(zz_feature_state,row.tolist(),couplings.tolist())
    return np.asarray(result.amplitudes(BASIS),dtype=np.complex128)
