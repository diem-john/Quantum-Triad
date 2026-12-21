"""Frozen matched, train-only landmark features for the Phase 5C graph study."""
from __future__ import annotations

from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits

from src.phase4_features import rows_of, fidelity_features
from src.phase5b_screen import (a_exact, b_state, classical_a, product_kernel,
                                record, rbf_match, select_banks)

SEEDS = (42, 43, 44)
A = record(dict(family="a_quantum", span="half", axis="RX", depth=2, reupload=True))
SINE = record(dict(family="a_control", span="half", kind="sin"))
B = record(dict(family="b_quantum", strategy="coverage", span="half", coupling=.25, landmarks=32))
ZERO = record({**B, "coupling":0.0})
RBF16 = record(dict(family="b_control", strategy="coverage", gamma=.03125, landmarks=16))
RBF32 = record({**RBF16, "landmarks":32})
MODELS = {
    "stgnn_angle": ("angle",),
    "qstgnn_b32": ("b32",),
    "stgnn_rbf32": ("rbf32",),
    "stgnn_product32": ("product32",),
    "stgnn_rbf16": ("rbf16",),
    "qstgnn_angle_b32": ("angle", "b32"),
    "stgnn_angle_rbf32": ("angle", "rbf32"),
    "stgnn_angle_product32": ("angle", "product32"),
    "stgnn_angle_rbf16": ("angle", "rbf16"),
    "qstgnn_angle_a": ("angle", "a"),
    "stgnn_angle_sine": ("angle", "sine"),
    "qstgnn_angle_ab32": ("angle", "a", "b32"),
    "stgnn_angle_sine_rbf32": ("angle", "sine", "rbf32"),
}
WIDTHS = {"angle":4, "a":4, "sine":4, "b32":32, "product32":32, "rbf32":32, "rbf16":16}
# Paired controls with exactly shared network widths, plus informative
# unequal-width and incremental comparisons (reported as such).
PAIRS = (
    ("qstgnn_b32","stgnn_rbf32"),
    ("qstgnn_b32","stgnn_product32"),
    ("qstgnn_b32","stgnn_rbf16"),
    ("qstgnn_angle_b32","stgnn_angle_rbf32"),
    ("qstgnn_angle_b32","stgnn_angle_product32"),
    ("qstgnn_angle_b32","stgnn_angle_rbf16"),
    ("qstgnn_angle_b32","stgnn_angle"),
    ("qstgnn_angle_a","stgnn_angle_sine"),
    ("qstgnn_angle_a","stgnn_angle"),
    ("qstgnn_angle_ab32","stgnn_angle_sine_rbf32"),
    ("qstgnn_angle_ab32","qstgnn_angle_b32"),
    ("qstgnn_angle_ab32","stgnn_angle"),
)
EXPECTED = {
    "schema_version":1, "phase":"5C", "seeds":list(SEEDS),
    "candidates":{"a":A,"sine":SINE,"b32":B,"product32":ZERO,"rbf32":RBF32,"rbf16":RBF16},
    "models":{k:list(v) for k,v in MODELS.items()},
    "pairs":[list(p) for p in PAIRS], "parity_rows":12, "parity_atol":1e-5,
    "feature_engine":"independent_exact_numpy", "noise":"none", "shots":None,
    "fusion":"direct_channel_concatenation", "landmark_strategy":"coverage",
    "risk_threshold":.43,
}


def validate_config(cfg):
    if cfg != EXPECTED or list(cfg["models"]) != list(MODELS):
        raise ValueError("Unsupported fixed Phase 5C experiment.")
    return cfg


def verify_shortlist(shortlist):
    if any(shortlist.get(k) != v for k,v in (
        ("a_quantum_interaction",A),("a_control",SINE),("b_quantum",B),
        ("b_quantum_interaction",B),("b_control",RBF16))):
        raise ValueError("Phase 5B shortlist differs from approved Phase 5C candidates.")


def width(model):
    return sum(WIDTHS[k] for k in MODELS[model])


def landmark_bank(train):
    """Only training feature rows enter this deterministic coverage routine."""
    rows = rows_of(train.X_angle)
    banks, scaler = select_banks(rows, np.arange(len(rows)), SEEDS[0], 32)
    indices = banks["coverage"]
    return indices, rows[indices], scaler


def build_arrays(parts, threads=2):
    """Build common B/controls once, seed-specific A only; no labels in maps."""
    if set(parts) != {"train", "validation"} or threads < 1:
        raise ValueError("Only train/validation features and positive threads allowed.")
    with threadpool_limits(limits=threads):
        start = perf_counter()
        ids, landmarks, scaler = landmark_bank(parts["train"])
        lstates = b_state(landmarks, B)
        timing = {"bank_seconds":perf_counter()-start, "partitions":{}}
        arrays = {"landmark_indices":ids, "landmarks":landmarks,
                  "rbf_mean":scaler.mean_, "rbf_scale":scaler.scale_}
        for seed in SEEDS:
            arrays[f"a_weights_{seed}"] = np.random.RandomState(seed).standard_normal((2,4,3))
        for name in ("train", "validation"):
            part = parts[name]
            rows = rows_of(part.X_angle)
            shape = part.X_angle.shape[:-1]
            arrays[f"{name}_snapshot_id"] = part.snapshot_id
            t = timing["partitions"][name] = {}
            funcs = {
                "b32":lambda: fidelity_features(b_state(rows,B),lstates),
                "product32":lambda: product_kernel(rows,landmarks,B["span"]),
                "rbf32":lambda: rbf_match(rows,landmarks,scaler,RBF32["gamma"]),
                "sine":lambda: classical_a(rows,SINE,SEEDS[0]),
            }
            funcs.update({f"a_{seed}":lambda seed=seed: a_exact(rows,A,seed) for seed in SEEDS})
            for key, func in funcs.items():
                start = perf_counter()
                data = func()
                arrays[f"{name}_{key}"] = np.asarray(data.reshape(*shape,-1),dtype=np.float32)
                t[key] = perf_counter()-start
    return arrays,timing


def parity_checks(train, arrays, backend, target, atol=1e-5):
    """Independent circuits on real full-training landmarks and sampled rows."""
    from src.phase5b_parity import parity_candidate
    rows = rows_of(train.X_angle)
    bank = arrays["landmark_indices"]
    reports = []
    for seed in SEEDS:
        ids = np.random.default_rng(seed+53000).choice(len(rows),size=min(12,len(rows)),replace=False)
        r = parity_candidate(A, rows[ids],seed,atol,backend,target)
        r["sample_row_indices"] = ids.tolist()
        reports.append(r)
    ids = np.unique(np.r_[bank,np.random.default_rng(53042).choice(len(rows),size=min(12,len(rows)),replace=False)])
    for candidate in (B,ZERO):
        r = parity_candidate(candidate,rows[ids],SEEDS[0],atol,backend,target)
        r["sample_row_indices"] = ids.tolist()
        reports.append(r)
    return reports


def cache_contract(arrays, parts, threads=2):
    """Reconstruct all ideal cached features and check exact IDs and ordering."""
    expect, _ = build_arrays(parts,threads)
    if set(arrays) != set(expect):
        raise ValueError("Cache array inventory differs.")
    error = {}
    for k, expected in expect.items():
        actual = arrays[k]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"Cache shape/dtype mismatch: {k}")
        if k.endswith("snapshot_id") or k == "landmark_indices" or k.startswith("a_weights"):
            if not np.array_equal(actual,expected): raise ValueError(f"Cache order/weights changed: {k}")
        else:
            if not np.isfinite(actual).all(): raise ValueError(f"Nonfinite cache: {k}")
            delta = float(np.max(np.abs(actual-expected)))
            if delta > 1e-6: raise ValueError(f"Cache numeric mismatch: {k}: {delta}")
            error[k] = delta
    return error


def model_input(model, part, arrays, partition, seed):
    if model not in MODELS or partition not in ("train","validation") or seed not in SEEDS:
        raise ValueError("Unknown model, partition or seed.")
    def component(k):
        if k == "angle": return part.X_angle
        if k == "a": return arrays[f"{partition}_a_{seed}"]
        if k == "rbf16": return arrays[f"{partition}_rbf32"][...,:16]
        return arrays[f"{partition}_{k}"]
    out = np.ascontiguousarray(np.concatenate([component(k) for k in MODELS[model]],axis=-1),dtype=np.float32)
    if out.shape != (*part.X_angle.shape[:-1],width(model)) or not np.isfinite(out).all():
        raise ValueError("Invalid aligned Phase 5C model input.")
    return out
