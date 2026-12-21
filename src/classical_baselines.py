"""Phase 3 classical baselines: only training and validation model inputs."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from scripts.prepare_phase2 import verify
from src.phase2_data import FEATURE_NAMES
from src.utils import vulnerability_curve
from src.validation_audit import binary_metrics

TABULAR_MODELS = ("majority", "coastal_logistic", "risk_persistence",
                  "logistic_raw", "random_forest_raw", "hist_gb_raw",
                  "rbf_svc_raw", "rbf_svc_angle")
GRAPH_MODELS = ("stgnn_raw", "stgnn_angle")
ALL_MODELS = TABULAR_MODELS + GRAPH_MODELS


@dataclass(frozen=True)
class Partition:
    X_raw: np.ndarray
    X_angle: np.ndarray
    y: np.ndarray
    storm_id: np.ndarray
    snapshot_id: np.ndarray


def read_approved_training_data(root, approval_path):
    """Verify the entire candidate for integrity, then expose ONLY train and val.

    Integrity verification reads held-out metadata/labels to check frozen
    checksums and structural constraints. No held-out model inputs, fitting,
    predictions or model metrics are returned or computed.
    """
    approved = json.loads(Path(approval_path).read_text())
    if approved.get("gate") != 3 or approved.get("status") != "approved":
        raise ValueError("Explicit Gate 3 approval required.")
    meta = verify(root)
    fields = ("dataset_id", "source_sha256", "source_config_sha256",
              "risk_threshold", "historical_shape", "danas_shape",
              "lookback_steps", "cadence_hours", "forecast_horizon_hours",
              "partition_counts")
    for field in fields:
        if meta[field] != approved[field]:
            raise ValueError(f"Candidate differs from approved dataset: {field}")
    if (not meta["candidate_checks_passed"] or
        meta["files_sha256"]["partition_manifest.json"] != approved["partition_manifest_sha256"] or
        meta["files_sha256"]["historical.npz"] != approved["historical_npz_sha256"]):
        raise ValueError("Candidate partition/tensor hashes or checks do not match approval.")
    with np.load(Path(root)/"historical.npz", allow_pickle=False) as z:
        names = z["partition"]
        parts = {}
        for part in ("train", "validation"):
            mask = names == part
            parts[part] = Partition(*(z[k][mask] for k in
                                      ("X_raw","X_angle","y","storm_id","snapshot_id")))
            if not mask.any() or len(np.unique(parts[part].y)) != 2:
                raise ValueError(f"{part} requires both classes.")
        edges = z["edge_index"].copy()
        bus_ids = z["bus_id"].copy()
        if list(z["feature_names"]) != list(FEATURE_NAMES):
            raise ValueError("Unexpected feature order.")
    if set(parts["train"].storm_id) & set(parts["validation"].storm_id):
        raise ValueError("Event leakage between train and validation.")
    cfg = json.loads((Path(root)/"config.json").read_text())
    return parts, edges, bus_ids, meta, cfg


def validate_baseline_config(cfg):
    if (cfg.get("schema_version") != 1 or
        cfg.get("primary_validation_metric") != "average_precision" or
        cfg.get("threshold_selection") != "validation_max_f2_precision_then_higher_threshold_tie_break" or
        cfg.get("threshold_probability_default") != 0.5):
        raise ValueError("Unsupported Phase 3 evaluation protocol.")
    seeds = cfg.get("seeds", [])
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Expected unique valid integer seeds.")
    g = cfg["stgnn"]
    for k in ("conv_out","gat_heads","lstm_hidden","epochs","patience","batch_size"):
        if type(g[k]) is not int or g[k] < 1:
            raise ValueError(f"Invalid neural setting {k}.")
    if not (0 <= g["dropout"] < 1 and g["learning_rate"] > 0 and g["weight_decay"] >= 0):
        raise ValueError("Invalid learning settings.")
    return cfg


def features(part, model):
    """Return only explicitly allowed columns, never IDs, labels or target data."""
    if model == "coastal_logistic":
        return part.X_raw[:, :, -1, 3].reshape(-1, 1)
    array = part.X_angle if model.endswith("_angle") else part.X_raw
    # Per-bus chronological flatten: four observations x four features.
    return array.reshape(-1, array.shape[-2] * array.shape[-1])


def persistence_score(raw, physics):
    """Current risk persistence using only the four observed wind steps.

    This is a transparent heuristic, not a calibrated probability. It
    neither looks at future target wind nor sees the generating risk audit.
    """
    if raw.ndim != 4 or raw.shape[-1] != len(FEATURE_NAMES):
        raise ValueError("Expected physical (snapshot,bus,time,feature) tensor.")
    wind = raw[..., 0]
    fatigue = np.zeros(wind.shape[:2])
    for t in range(wind.shape[-1]):
        fatigue = np.maximum(0, fatigue + np.where(wind[:, :, t] >= physics["fatigue_wind_mps"], 1, -1))
    return (vulnerability_curve(wind[:, :, -1])
            + physics["coastal_weight"] * raw[:, :, -1, 3]
            + np.minimum(physics["fatigue_cap"], fatigue*physics["fatigue_increment"]))


def _aligned(y, score):
    a, b = np.asarray(y).ravel(), np.asarray(score, dtype=float).ravel()
    if a.size == 0 or a.shape != b.shape or not np.isin(a, [0, 1]).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite aligned scores and binary labels.")
    return a, b


def choose_validation_threshold(y, score):
    """Exact search over unique validation scores; ties favor precision then higher threshold."""
    y, score = _aligned(y, score)
    if len(np.unique(y)) != 2:
        raise ValueError("Threshold selection requires both validation classes.")
    order = np.argsort(-score, kind="stable")
    values, labels = score[order], y[order].astype(np.int64)
    # Only endpoints of tie groups correspond to the >= decision rule.
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values)-1]
    tp = np.cumsum(labels)[ends]
    fp = ends + 1 - tp
    fn = int(labels.sum()) - tp
    f2 = 5*tp / (5*tp + 4*fn + fp)
    precision = tp / (tp+fp)
    tied = np.flatnonzero(np.isclose(f2, f2.max(), atol=1e-12, rtol=0))
    tied = tied[np.isclose(precision[tied], precision[tied].max(), atol=1e-12, rtol=0)]
    # Values are descending, so the first remaining threshold is highest.
    best = int(tied[0])
    return float(values[ends[best]])


def evaluate_scores(y, score, threshold, score_kind):
    y, score = _aligned(y, score)
    if not np.isfinite(threshold):
        raise ValueError("Decision threshold must be finite.")
    if score_kind not in ("probability", "decision_function", "risk_score"):
        raise ValueError("Unknown score type.")
    if score_kind == "probability" and (np.any(score < 0) or np.any(score > 1)):
        raise ValueError("Probability score outside [0,1].")
    result = binary_metrics(y, score >= threshold)
    tp, fp, fn, tn = (result[k] for k in ("TP","FP","FN","TN"))
    positives, negatives = tp+fn, tn+fp
    both = bool(positives and negatives)
    result.update({"threshold": float(threshold), "score_kind": score_kind,
                   "labels": int(len(y)), "positive_labels": positives, "negative_labels": negatives,
                   "F2": float(5*tp/(5*tp+4*fn+fp)) if 5*tp+4*fn+fp else 0.0,
                   "Specificity": tn/negatives if negatives else None,
                   "BalancedAcc": (result["Rec"]+tn/negatives)/2 if both else None,
                   "AUROC": float(roc_auc_score(y, score)) if both else None,
                   "AveragePrecision": float(average_precision_score(y, score)) if both else None,
                   "Brier": float(brier_score_loss(y, score)) if score_kind=="probability" else None})
    return result


def fit_tabular(model, train, val, cfg, physics, seed, threads):
    """Fit a fixed classical reference; predict on validation only."""
    if model not in TABULAR_MODELS:
        raise ValueError(f"Unknown tabular model: {model}")
    y = train.y.ravel()
    # All weights/priors calculated only on training labels.
    if model in ("majority", "risk_persistence"):
        fit_seconds = 0.0
        start = perf_counter()
        if model == "majority":
            const = float(y.mean())
            scores, kind, threshold, fitted = np.full(val.y.shape, const), "probability", .5, {"train_prior": const}
        else:
            scores, kind, threshold, fitted = persistence_score(val.X_raw, physics), "risk_score", physics["risk_threshold"], {"physical_rule": "observed-window risk persistence"}
        return {"scores": scores, "score_kind": kind, "default_threshold": threshold,
                "fit_seconds": fit_seconds, "validation_inference_seconds": perf_counter()-start,
                "artifact": fitted, "artifact_type": "json", "history": [],
                "balance_policy": "none; nonlearned reference"}
    x, xv = features(train, model), features(val, model)
    if model in ("coastal_logistic","logistic_raw"):
        estimator = make_pipeline(StandardScaler(), LogisticRegression(
            **cfg["logistic"], class_weight="balanced", random_state=seed))
        balance = "balanced train class weights; scaler fit on train only"
    elif model == "random_forest_raw":
        estimator = RandomForestClassifier(**cfg["random_forest"], class_weight="balanced_subsample",
                                           random_state=seed, n_jobs=threads)
        balance = "balanced_subsample on training bootstrap samples"
    elif model == "hist_gb_raw":
        estimator = HistGradientBoostingClassifier(**cfg["hist_gradient_boosting"],
                    class_weight="balanced", early_stopping=False, random_state=seed)
        balance = "balanced train class weights; internal early stopping disabled"
    else:
        # SVC probability=True would internally calibrate on row-level splits.
        # Keep its raw decision scores for AP/AUC, with no misleading Brier score.
        estimator = make_pipeline(StandardScaler(), SVC(**cfg["rbf_svc"],
                                  class_weight="balanced", probability=False, random_state=seed))
        balance = "balanced train class weights; scaler fit on train only"
    with threadpool_limits(limits=threads):
        start = perf_counter()
        estimator.fit(x, y)
        fit_seconds = perf_counter()-start
        start = perf_counter()
        if model.startswith("rbf_svc_"):
            scores, kind, threshold = estimator.decision_function(xv), "decision_function", 0.0
        else:
            scores, kind, threshold = estimator.predict_proba(xv)[:, 1], "probability", .5
        inference = perf_counter()-start
    return {"scores": np.asarray(scores).reshape(val.y.shape), "score_kind": kind,
            "default_threshold": threshold, "fit_seconds": fit_seconds,
            "validation_inference_seconds": inference, "artifact": estimator,
            "artifact_type": "joblib", "history": [], "balance_policy": balance}


def score_outputs(model, fitted, val, bus_ids):
    scores = np.asarray(fitted["scores"], dtype=float)
    if scores.shape != val.y.shape:
        raise ValueError("Score tensor must match validation labels.")
    default = float(fitted["default_threshold"])
    threshold = choose_validation_threshold(val.y, scores)
    metrics = {"model": model, "score_kind": fitted["score_kind"],
               "default": evaluate_scores(val.y, scores, default, fitted["score_kind"]),
               "validation_selected": evaluate_scores(val.y, scores, threshold, fitted["score_kind"]),
               "fit_seconds": float(fitted["fit_seconds"]),
               "validation_inference_seconds": float(fitted["validation_inference_seconds"]),
               "balance_policy": fitted["balance_policy"]}
    n = len(val.snapshot_id)
    nb = len(bus_ids)
    predictions = pd.DataFrame({"model": model, "partition": "validation",
                                "snapshot_id": np.repeat(val.snapshot_id, nb),
                                "storm_id": np.repeat(val.storm_id, nb),
                                "bus_id": np.tile(bus_ids, n),
                                "label": val.y.ravel(), "score": scores.ravel(),
                                "default_prediction": (scores >= default).ravel().astype(int),
                                "selected_prediction": (scores >= threshold).ravel().astype(int)})
    storm_metrics = []
    for storm in sorted(set(val.storm_id)):
        mask = val.storm_id == storm
        storm_metrics.append({"model": model, "storm_id": str(storm),
                              "snapshots": int(mask.sum()),
                              **evaluate_scores(val.y[mask], scores[mask], threshold, fitted["score_kind"])})
    return metrics, predictions, storm_metrics
