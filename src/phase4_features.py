"""Ideal A/B quantum representations and dimension-matched classical controls.

One circuit per unique four-angle node/time row; exact state overlaps, not
sampling-based estimates. Train-only landmarks and RBF scaler. CUDA-Q and
PennyLane run as separate explicit backends; reference parity is mandatory.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler
from time import perf_counter

MODELS = ("qstgnn_a", "qstgnn_b", "qstgnn_ab", "stgnn_rbf_landmarks", "stgnn_angle_rbf")


def validate_config(cfg):
    # Keep this first ideal comparison deliberately fixed and auditable.
    if (cfg.get("phase") != 4 or cfg.get("schema_version") != 1 or
        cfg.get("seeds") != [42, 43, 44] or cfg.get("n_qubits") != 4 or
        cfg.get("layers") != 2 or cfg.get("entangling_type") != "StronglyEntangling" or
        cfg.get("n_landmarks") != 8 or cfg.get("fusion_width") != 4 or
        cfg.get("fusion_b_weight") != .5 or cfg.get("parity_atol") != 1e-5 or
        cfg.get("shots") is not None or cfg.get("noise") != "none" or
        tuple(cfg.get("models", [])) != MODELS):
        raise ValueError("Unsupported fixed Phase 4 ideal protocol.")
    return cfg


def rows_of(x):
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 4 or not all(arr.shape) or arr.shape[-1] != 4 or not np.isfinite(arr).all():
        raise ValueError("Expected finite (snapshot,bus,time,4) angle tensor.")
    return arr.reshape(-1, 4)


def select_landmarks(train, seed, count=8):
    rows = rows_of(train)
    unique, first = np.unique(rows, axis=0, return_index=True)
    if len(unique) < count:
        raise ValueError("Not enough distinct training angle vectors for landmark bank.")
    chosen = np.random.default_rng(seed).choice(len(unique), count, replace=False)
    indices = first[chosen]
    return indices, rows[indices].copy()


def rbf_features(rows, landmarks, mean, scale):
    rows, landmarks = np.asarray(rows), np.asarray(landmarks)
    distances = np.square(((rows[:, None, :] - mean)/scale) - ((landmarks[None, :, :] - mean)/scale)).sum(-1)
    return np.exp(-distances/4.)


def fidelity_features(states, landmark_states):
    # For normalized pure states, overlap is invariant to global phase and
    # common basis permutation. No dense N x N Gram matrix is constructed.
    s, l = np.asarray(states, dtype=np.complex128), np.asarray(landmark_states, dtype=np.complex128)
    for a in (s, l):
        if a.ndim != 2 or a.shape[1] != 16 or not np.isfinite(a).all():
            raise ValueError("Invalid four-qubit statevectors.")
        if not np.allclose(np.linalg.norm(a, axis=1), 1, rtol=0, atol=1e-5):
            raise ValueError("Non-normalized ideal quantum states.")
    s = s/np.linalg.norm(s, axis=1, keepdims=True)
    l = l/np.linalg.norm(l, axis=1, keepdims=True)
    return np.clip(np.abs(s @ l.conj().T)**2, 0, 1)


class IdealMaps:
    """A uses existing QKN; B independently executes the existing ZZ map."""
    def __init__(self, cfg, seed, backend, target=None):
        from src.qkn_backend import create_qkn
        self.backend, self.target = backend, target
        kwargs = dict(n_qubits=4, layers=cfg["layers"], entangling_type=cfg["entangling_type"], seed=seed)
        if backend == "pennylane":
            if target is not None:
                raise ValueError("PennyLane reference has no CUDA-Q target.")
            from src.qkn_kernel import QuantumFidelityKernel
            self.a = create_qkn(backend, **kwargs)
            self.b = QuantumFidelityKernel(n_qubits=4)
            self.state = self.b.state
        elif backend == "cudaq":
            import cudaq
            if target not in ("qpp-cpu", "nvidia"):
                raise ValueError("Explicit ideal CUDA-Q target required: qpp-cpu or nvidia.")
            if target == "nvidia" and cudaq.num_available_gpus() < 1:
                raise RuntimeError("NVIDIA simulator requested but no GPU visible.")
            self.a = create_qkn(backend, target=target, **kwargs)
            from src.phase4_cudaq import fidelity_state
            self.state = fidelity_state
        else:
            raise ValueError("Unknown Phase 4 simulator backend.")

    def expectation(self, row):
        a = np.asarray(self.a.extract_quantum_features(row), dtype=np.float64)
        if a.shape != (4,) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1+1e-5:
            raise ValueError("Invalid ideal Pauli-Z expectation features.")
        return np.clip(a, -1, 1)


def check_parity(maps, train, landmarks, cfg, seed):
    """Mandatory real-row parity before any complete extraction on CUDA-Q.

    PennyLane cross-checks direct fidelity evaluate vs state-overlap matrix;
    CUDA-Q compares both branches to PennyLane on the same data/parameters.
    """
    rows = rows_of(train)
    ids = np.random.default_rng(seed+10000).choice(len(rows), min(12,len(rows)), replace=False)
    sample = np.concatenate([rows[ids], landmarks])
    ref = IdealMaps(cfg, seed, "pennylane") if maps.backend == "cudaq" else maps
    a = np.stack([maps.expectation(r) for r in sample]); b = np.stack([maps.state(r) for r in sample])
    ar = np.stack([ref.expectation(r) for r in sample])
    br = np.stack([ref.state(r) for r in sample])
    gram = fidelity_features(b,b); expected = fidelity_features(br,br)
    direct = np.array([ref.b.evaluate(sample[i],sample[-1]) for i in range(len(sample))])
    ae = float(np.max(np.abs(a-ar))); be = float(np.max(np.abs(gram-expected)))
    direct_error = float(np.max(np.abs(gram[:,-1]-direct)))
    if not np.array_equal(np.asarray(maps.a.weights), np.asarray(ref.a.weights)):
        raise ValueError("Branch A circuit weights differ from reference.")
    if max(ae,be,direct_error) > cfg["parity_atol"] or not np.allclose(np.diag(gram),1,atol=1e-5) or np.linalg.eigvalsh(gram).min() < -1e-5:
        raise RuntimeError(f"Ideal backend parity failed: A={ae}, B={be}, direct={direct_error}")
    return {"reference":"pennylane", "sample_size":len(sample), "expectation_max_abs_error":ae,
            "fidelity_gram_max_abs_error":be, "direct_fidelity_max_abs_error":direct_error,
            "tolerance":cfg["parity_atol"], "passed":True}


def extract_partition(x, maps, landmarks, landmark_states, scaler, progress=None):
    shape = x.shape[:-1]
    rows = rows_of(x)
    unique, inv = np.unique(rows, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    start = perf_counter()
    a = np.empty((len(unique),4)); bstate = np.empty((len(unique),16),dtype=np.complex128)
    for i,row in enumerate(unique):
        a[i] = maps.expectation(row)
        bstate[i] = maps.state(row)
        if progress and ((i+1)%max(1,len(unique)//20)==0 or i+1==len(unique)):
            progress(i+1,len(unique))
    b = fidelity_features(bstate,landmark_states)
    quantum_seconds = perf_counter()-start
    start = perf_counter()
    r = rbf_features(unique,landmarks,scaler.mean_,scaler.scale_)
    classical_seconds = perf_counter()-start
    arrays = {name: np.ascontiguousarray(data[inv].reshape(*shape,data.shape[-1]),dtype=np.float32)
              for name,data in (("a",a),("b",b),("rbf",r))}
    return arrays, {"rows":len(rows), "unique_rows":len(unique), "quantum_seconds":quantum_seconds,
                    "classical_rbf_seconds":classical_seconds}


def train_rbf_scaler(train):
    return StandardScaler().fit(rows_of(train))


def model_input(model, angle, features, cfg):
    if model == "qstgnn_a": return features["a"], None
    if model == "qstgnn_b": return features["b"], None
    if model == "stgnn_rbf_landmarks": return features["rbf"], None
    if model in ("qstgnn_ab", "stgnn_angle_rbf"):
        a,b = (features["a"],features["b"]) if model=="qstgnn_ab" else (angle,features["rbf"])
        fusion = {"in_channels":cfg["fusion_width"], "fusion_a_channels":4,
                  "fusion_b_channels":cfg["n_landmarks"], "fusion_b_weight":cfg["fusion_b_weight"]}
        return np.concatenate([a,b],axis=-1), fusion
    raise ValueError("Unknown Phase 4 model.")
