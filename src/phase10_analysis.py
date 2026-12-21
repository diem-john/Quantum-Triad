"""Held-out evaluation of frozen scores and conformal thresholds; no fitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from src.classical_baselines import evaluate_scores
from src.phase9_conformal import (
    MODELS, QUANTUM, SEEDS, METHODS, CASES, CONTROLS5D, cases_for,
    diagnostics, prediction_sets, shot_seed,
)
from src.phase8c_analysis import weighted_ap_f2

N_BOOT = 2000
BOOT_SEED = 10003
POINT = ("AveragePrecision", "AUROC", "F1", "F2", "Rec", "Pre", "Acc",
         "Specificity", "BalancedAcc", "Brier")
SET = ("label_coverage", "positive_coverage", "negative_coverage",
       "simultaneous_storm_coverage", "mean_set_size", "singleton_rate",
       "both_rate", "empty_rate", "singleton_accuracy", "failure_only_rate")
BOOT_SET = ("label_coverage", "positive_coverage", "simultaneous_storm_coverage",
            "mean_set_size", "singleton_rate")


def key(r):
    return r["seed"], r["model"], r["id"]


def roster_for(cal_roster, partition, seed=None):
    if partition not in ("test", "danas"):
        raise ValueError("Unauthorized held-out partition")
    expected = [(s, m, c["id"]) for s in SEEDS for m in MODELS for c in cases_for(m)]
    if [key(r) for r in cal_roster] != expected:
        raise ValueError("Calibration roster mismatch")
    result = []
    for r in cal_roster:
        if seed is not None and r["seed"] != seed:
            continue
        result.append({**r, "partition": partition,
                       "calibration_shot_sampling_seed": r["shot_sampling_seed"],
                       "shot_sampling_seed": shot_seed(r["seed"], partition) if r["shots"] else None})
    return result


def calibrator_index(fits, cal_roster):
    expected = {(*key(r), method) for r in cal_roster for method in METHODS}
    index = {}
    for f in fits:
        k = (*key(f), f["method"])
        if k in index or not 0 <= f["q_hat"] <= 1:
            raise ValueError("Duplicate or invalid frozen calibrator")
        index[k] = f
    if set(index) != expected:
        raise ValueError("Missing frozen calibrator")
    for r in cal_roster:
        for method in METHODS:
            if any(index[*key(r), method].get(k) != v for k, v in r.items()):
                raise ValueError("Calibrator/score binding mismatch")
    return index


def run_metrics(scores, part, roster, fits):
    if scores.shape != (len(roster), *part.y.shape):
        raise ValueError("Incomplete or misaligned held-out score tensor")
    point, sets, storm_point, storm_sets = [], [], [], []
    for p, r in zip(scores, roster):
        k = {x: r[x] for x in ("partition", "model", "seed", "id", "profile", "shots", "replicate")}
        for policy, threshold in (("default", .5), ("validation_selected", r["original_threshold"])):
            point.append({**k, "policy": policy, **evaluate_scores(part.y, p, threshold, "probability")})
            for storm in sorted(set(part.storm_id)):
                ix = part.storm_id == storm
                storm_point.append({**k, "policy": policy, "storm_id": storm,
                                    **evaluate_scores(part.y[ix], p[ix], threshold, "probability")})
        for method in METHODS:
            f = fits[*key(r), method]
            m = {**k, "method": method, "q_hat": f["q_hat"], "alpha": f["alpha"],
                 "calibration_units": f["calibration_units"], "calibration_rank": f["rank"]}
            sets.append({**m, **diagnostics(p, part.y, part.storm_id, f["q_hat"])})
            for storm in sorted(set(part.storm_id)):
                ix = part.storm_id == storm
                storm_sets.append({**m, "storm_id": storm,
                                   **diagnostics(p[ix], part.y[ix], part.storm_id[ix], f["q_hat"])})
    return tuple(pd.DataFrame(rows) for rows in (point, sets, storm_point, storm_sets))


def summarize(frame, fields, keys):
    # First average measurement replicate metrics within each seed, not scores or q.
    seeded = frame.groupby([*keys, "seed"], sort=True)[list(fields)].mean()
    agg = seeded.groupby(level=list(range(len(keys))))[list(fields)].agg(["mean", "std", "count"])
    agg.columns = ["_".join(x) for x in agg.columns]
    return agg.reset_index()


def weighted_sets(p, y, groups, w, q):
    y = np.asarray(y).ravel().astype(int)
    g = np.asarray(groups).ravel()
    a = prediction_sets(p, q).reshape(-1, 2)
    covered = a[np.arange(len(y)), y]
    sizes = a.sum(1)
    n = w.shape[1]
    bc = lambda v: np.bincount(g, weights=v, minlength=n)
    def ratio(num, den):
        return np.divide(w @ num, w @ den, out=np.full(len(w), np.nan), where=(w @ den) > 0)
    count = bc(np.ones(len(y)))
    all_covered = bc(covered) == count
    return np.column_stack((
        ratio(bc(covered), count), ratio(bc(covered * y), bc(y)),
        ratio(all_covered.astype(float), np.ones(n)),
        ratio(bc(sizes), count), ratio(bc(sizes == 1), count),
    ))


def paired_bootstrap(scores, part, roster, fits, n_boot=N_BOOT):
    """Shared cluster multiplicities across every seed, condition, and comparison.

    Intervals condition on the fixed training seeds and calibration, not
    independent model-training or calibration samples. Never used on Danas.
    """
    if any(r["partition"] != "test" for r in roster) or len(set(part.storm_id)) < 2:
        raise ValueError("Bootstrap reserved for multi-storm historical test")
    if n_boot < 1:
        raise ValueError("Positive bootstrap draws required")
    names, group = np.unique(part.storm_id, return_inverse=True)
    g = np.repeat(group, part.y.shape[1])
    n = len(names)
    # First draw is the observed sample, then independent resampled storm counts.
    weights = np.vstack((np.ones(n, dtype=int),
                         np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1/n), size=n_boot)))
    arrays = {}
    for p, r in zip(scores, roster):
        k = key(r)
        arrays[k, "point"] = weighted_ap_f2(part.y, p, r["original_threshold"], g, weights)
        for method in METHODS:
            arrays[k, method] = weighted_sets(p, part.y, g, weights, fits[*k, method]["q_hat"])
    def avg(model, profile, shots, method):
        cases = [c["id"] for c in cases_for(model) if c["profile"] == profile and c["shots"] == shots]
        return np.mean([np.mean([arrays[(seed, model, c), method] for c in cases], axis=0)
                        for seed in SEEDS], axis=0)
    rows = []
    for model in QUANTUM:
        for control in CONTROLS5D:
            for profile, shots in (("ideal", 0), ("moderate", 0), ("moderate", 8192)):
                for method, names_metric in (("point", ("AveragePrecision", "F2")),
                                             *((m, BOOT_SET) for m in METHODS)):
                    delta = avg(model, profile, shots, method) - avg(control, "ideal", 0, method)
                    for i, metric in enumerate(names_metric):
                        samples = delta[1:, i]; valid = samples[np.isfinite(samples)]
                        # No hidden omission: report undefined intervals explicitly.
                        ok = len(valid) >= .95*n_boot and np.isfinite(delta[0, i])
                        lo, hi = np.percentile(valid, [2.5, 97.5]) if ok else (np.nan, np.nan)
                        rows.append(dict(model=model, control=control, profile=profile, shots=shots,
                                         method=method, metric=metric, storms=n, delta=delta[0,i],
                                         ci95_low=lo, ci95_high=hi, valid_bootstrap_draws=len(valid),
                                         ci_defined=bool(ok), bootstrap_draws=n_boot))
    return pd.DataFrame(rows)
