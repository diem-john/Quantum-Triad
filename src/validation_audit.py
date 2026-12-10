"""Scientific integrity helpers, independent of Streamlit."""
from itertools import combinations
import numpy as np
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import balanced_accuracy_score


def sample_snapshots(storm_ids, budget, seed=42):
    ids = np.asarray(storm_ids).reshape(-1)
    groups = np.unique(ids)
    budget = min(int(budget), len(ids))
    if not len(ids) or budget < len(groups):
        raise ValueError("Budget must cover every eligible storm.")
    rng = np.random.default_rng(seed)
    mandatory = np.array([rng.choice(np.flatnonzero(ids == g)) for g in groups])
    remaining = np.setdiff1d(np.arange(len(ids)), mandatory)
    return rng.permutation(np.concatenate((mandatory, rng.choice(
        remaining, budget - len(mandatory), replace=False)))).astype(int)


def proxy_rows(x, mask):
    x = np.asarray(x)
    mask = np.asarray(mask, dtype=bool)
    if x.ndim != 4 or mask.shape != (x.shape[-1],) or not mask.any():
        raise ValueError("Expected graph tensor and nonempty feature mask.")
    return x[..., mask].reshape(x.shape[0] * x.shape[1], -1)


def chaos(initial=0.731, iterations=50):
    if not 0 < initial < 1 or initial in (0.25, 0.5, 0.75):
        raise ValueError("Degenerate logistic-map seed.")
    z = initial
    for _ in range(iterations):
        z = 4 * z * (1 - z)
        if not 0 < z < 1:
            raise ValueError("Degenerate logistic-map trajectory.")
        yield z


def optimize_cgwo(x_train, y_train, x_val, y_val, seed=42, iterations=50, progress=None):
    """No calibration/test inputs: fit training, score validation only."""
    x_train, x_val = np.asarray(x_train), np.asarray(x_val)
    y_train, y_val = np.asarray(y_train), np.asarray(y_val)
    if x_train.ndim != 4 or x_val.ndim != 4 or x_train.shape[1:] != x_val.shape[1:]:
        raise ValueError("Incompatible graph tensors.")
    if y_train.shape != x_train.shape[:2] or y_val.shape != x_val.shape[:2]:
        raise ValueError("Labels must align with graph tensors.")
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_val)) != {0, 1}:
        raise ValueError("Training and validation must contain both classes.")
    f = x_train.shape[-1]
    if f < 2 or iterations < 1:
        raise ValueError("Need at least two features and one iteration.")
    rng = np.random.default_rng(seed)
    cache = {}

    def score(mask):
        key = tuple(map(int, mask))
        if key not in cache:
            clf = RidgeClassifier(class_weight="balanced")
            clf.fit(proxy_rows(x_train, mask), y_train.ravel())
            cache[key] = float(balanced_accuracy_score(y_val.ravel(),
                clf.predict(proxy_rows(x_val, mask))))
        return cache[key]

    def repair(mask):
        mask = np.array(mask, dtype=int, copy=True)
        missing = max(0, 2 - int(mask.sum()))
        if missing:
            mask[rng.choice(np.flatnonzero(mask == 0), missing, replace=False)] = 1
        return mask

    wolves = np.stack([repair(x) for x in rng.integers(0, 2, (5, f))])
    leaders = []
    history = []
    for step, z in enumerate(chaos(iterations=iterations)):
        leaders += [(score(w), tuple(w)) for w in wolves]
        leaders = sorted(set(leaders), key=lambda r: (-r[0], sum(r[1]), r[1]))[:3]
        top = [np.array(r[1]) for r in leaders]
        while len(top) < 3:
            top.append(top[-1])
        a = 2 * (1 - step / iterations) * z
        for i, wolf in enumerate(wolves):
            proposals = [leader - (2*a*rng.random(f)-a) *
                         np.abs(2*rng.random(f)*leader-wolf) for leader in top]
            p = 1 / (1 + np.exp(-10 * (np.mean(proposals, axis=0) - 0.5)))
            wolves[i] = repair(rng.random(f) < p)
        history.append({"iteration": step+1, "chaos": z, "best_balanced_accuracy": leaders[0][0]})
        if progress:
            progress((step+1)/iterations)
    exact_score = None
    if f <= 10:
        for k in range(2, f+1):
            for cols in combinations(range(f), k):
                mask = np.zeros(f, dtype=int)
                mask[list(cols)] = 1
                s = score(mask)
                exact_score = s if exact_score is None else max(s, exact_score)
    return {"mask": np.array(leaders[0][1]), "score": leaders[0][0],
            "exact_score": exact_score, "history": history}


def binary_metrics(y, p):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    if y.shape != p.shape or not len(y) or not np.isin(y, [0,1]).all() or not np.isin(p, [0,1]).all():
        raise ValueError("Expected nonempty aligned binary labels.")
    tp = int(np.sum((y == 1) & (p == 1)))
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    def div(a,b):
        return a/b if b else 0.0
    return {"Acc": div(tp+tn,len(y)), "Pre": div(tp,tp+fp), "Rec": div(tp,tp+fn),
            "F1": div(2*tp,2*tp+fp+fn), "TP":tp,"TN":tn,"FP":fp,"FN":fn}


def compare_island_partitions(nodes, quantum_groups, classical_groups):
    """Check exact connectivity, including duplicate or omitted node assignments."""
    nodes = set(nodes)
    q = [frozenset(g) for g in quantum_groups]
    c = [frozenset(g) for g in classical_groups]
    assigned = set().union(*q) if q else set()
    valid = (assigned == nodes and sum(map(len, q)) == len(nodes)
             and all(q))
    return {"exact_match": bool(valid and set(q) == set(c)),
            "valid_partition": bool(valid),
            "ctqw_components": len(q), "classical_components": len(c),
            "missing_nodes": len(nodes - assigned),
            "extra_nodes": len(assigned - nodes),
            "duplicate_assignments": sum(map(len,q)) - len(assigned)}
