"""Headless Phase 2 candidate dataset. No model fitting or resampling.

All labels are synthetic future vulnerability-score thresholds, not observed
outages. Physical features use only the four observations at/before origin.
Danas is independent of the four historical partitions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.grid_geometry import BUS_IDS, bus_geometry, fixed_edge_index, validate_geometry
from src.utils import haversine, rankine_vortex, vulnerability_curve

FEATURE_NAMES = ("Wind_Speed", "Delta_Wind", "Distance_to_Eye", "Coastal_Exposure")
FEATURE_UNITS = ("m/s", "m/s", "km", "unitless")
PARTITIONS = ("train", "validation", "calibration", "test")
DANAS_ID = "danas:2025"
HISTORY_COLUMNS = {"seq_id", "Date", "lat", "lng", "wind"}
DANAS_COLUMNS = {"Date & Time (UTC)", "Lat (°N)", "Lon (°E)", "USA Wind (kts)"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    if cfg.get("schema_version") != 1:
        raise ValueError("Unsupported dataset configuration schema.")
    expected = {"historical_timestamp_timezone": "UTC", "historical_wind_unit": "knots",
                "zero_historical_wind_policy": "exclude_as_ambiguous",
                "danas_timestamp_timezone": "UTC", "danas_wind_unit": "knots"}
    if cfg.get("source_assumptions") != expected:
        raise ValueError("Source adapter assumptions changed; review and implement explicitly.")
    if type(cfg["cadence_hours"]) is not int or cfg["cadence_hours"] <= 0 or 24 % cfg["cadence_hours"]:
        raise ValueError("Cadence must be a positive integer divisor of 24 hours.")
    if cfg["lookback_steps"] != 4 or type(cfg["lookback_steps"]) is not int:
        raise ValueError("Phase 2 requires exactly four lookback steps.")
    if type(cfg["forecast_horizon_steps"]) is not int or cfg["forecast_horizon_steps"] < 1:
        raise ValueError("Forecast horizon must be a positive integer.")
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("Seed must be a nonnegative integer.")
    bounds = np.asarray(cfg["feature_bounds"], dtype=float)
    if bounds.shape != (4, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Each of the four features requires finite increasing bounds.")
    fractions = cfg["partition_fractions"]
    if set(fractions) != set(PARTITIONS):
        raise ValueError("Exactly four named partitions are required.")
    f = np.array([fractions[p] for p in PARTITIONS], dtype=float)
    if not np.isfinite(f).all() or np.any(f <= 0) or not np.isclose(f.sum(), 1):
        raise ValueError("Partition fractions must be positive and sum to one.")
    for name in ("rankine_radius_km", "rankine_decay", "wind_knots_to_mps",
                 "risk_threshold", "coastal_weight", "fatigue_wind_mps",
                 "fatigue_increment", "fatigue_cap", "label_wind_perturbation_sigma_mps"):
        if not np.isfinite(cfg[name]) or cfg[name] < 0:
            raise ValueError(f"Invalid physical coefficient: {name}")
    if min(cfg["rankine_radius_km"], cfg["rankine_decay"], cfg["wind_knots_to_mps"],
           cfg["risk_threshold"], cfg["fatigue_increment"]) <= 0:
        raise ValueError("Physical radius, exponent, wind conversion, threshold and increment must be positive.")
    if not np.isclose(cfg["wind_knots_to_mps"], 0.51444):
        raise ValueError("Expected declared knots to m/s conversion.")
    region = cfg["origin_region"]
    if not (-90 <= region["lat_min"] < region["lat_max"] <= 90 and
            -180 <= region["lon_min"] < region["lon_max"] <= 180):
        raise ValueError("Invalid geographic selection bounds.")


def read_tracks(path, source, cfg):
    """Normalize schemas and audit every rejection. Never fill invalid records."""
    validate_config(cfg)
    path = Path(path)
    if source not in {"historical", "danas"}:
        raise ValueError("Unknown source adapter.")
    raw = pd.read_csv(path, dtype=str, keep_default_na=True)
    if raw.empty:
        raise ValueError(f"{source}: empty input.")
    required = HISTORY_COLUMNS if source == "historical" else DANAS_COLUMNS
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"{source}: missing columns {missing}")
    if source == "historical":
        ids = raw["seq_id"].str.strip()
        dates, lat, lon, wind = raw["Date"], raw["lat"], raw["lng"], raw["wind"]
        storm = "historical:" + ids
        date_format = "%d/%m/%Y %H:%M"
    else:
        ids = pd.Series(DANAS_ID, index=raw.index)
        dates, lat, lon, wind = (raw["Date & Time (UTC)"], raw["Lat (°N)"],
                                 raw["Lon (°E)"], raw["USA Wind (kts)"])
        storm = ids
        date_format = "%Y-%m-%d %H:%M:%S"
    time = pd.to_datetime(dates, format=date_format, errors="coerce", utc=True)
    lat, lon, wind = [pd.to_numeric(col, errors="coerce") for col in (lat, lon, wind)]
    # Bad reasons can overlap; rejected_rows reports the unique union.
    reasons = {"missing_storm_id": ids.isna() | ids.eq(""),
               "invalid_timestamp": time.isna(),
               "invalid_latitude": ~lat.between(-90, 90),
               "invalid_longitude": ~lon.between(-180, 180),
               "missing_or_nonfinite_wind": ~np.isfinite(wind),
               "nonpositive_wind": wind.le(0).fillna(False),
               "wind_above_quality_limit_250_knots": wind.gt(250).fillna(False)}
    invalid = np.logical_or.reduce([m.to_numpy(dtype=bool) for m in reasons.values()])
    good = pd.DataFrame({"storm_id": storm, "timestamp": time, "latitude": lat,
                         "longitude": lon, "wind_knots": wind}).loc[~invalid].copy()
    keys = ["storm_id", "timestamp"]
    exact_mask = good.duplicated(keep="first")
    exact_duplicates = int(exact_mask.sum())
    good = good.loc[~exact_mask]
    conflict = good.duplicated(keys, keep=False)
    conflict_rows = int(conflict.sum())
    conflict_groups = int(good.loc[conflict, keys].drop_duplicates().shape[0])
    good = good.loc[~conflict].copy()
    # Anchor both sources to the same UTC clock. No interpolation is introduced.
    cadence = cfg["cadence_hours"]
    on_grid = (good.timestamp.dt.hour.mod(cadence).eq(0) &
               good.timestamp.dt.minute.eq(0) & good.timestamp.dt.second.eq(0))
    off_grid = int((~on_grid).sum())
    native = good.sort_values(keys, kind="stable")
    aligned = native.loc[on_grid].reset_index(drop=True)
    assert len(raw) == int(invalid.sum()) + exact_duplicates + conflict_rows + off_grid + len(aligned)
    native_intervals = native.groupby("storm_id")["timestamp"].diff().dropna().dt.total_seconds() / 3600
    counts = native_intervals.value_counts().sort_index()
    report = {
        "source": source, "filename": path.name, "sha256": sha256_file(path),
        "raw_rows": len(raw), "columns": list(raw.columns),
        "unused_source_columns": sorted(set(raw.columns) - required),
        "raw_storm_ids": int(ids.nunique()), "rejected_rows": int(invalid.sum()),
        "rejection_reasons_nonexclusive": {key: int(val.sum()) for key, val in reasons.items()},
        "exact_duplicate_rows_removed": exact_duplicates,
        "conflicting_timestamp_groups_removed": conflict_groups,
        "conflicting_timestamp_rows_removed": conflict_rows,
        "off_cadence_rows_removed": off_grid, "aligned_rows": len(aligned),
        "aligned_storms": int(aligned.storm_id.nunique()),
        "native_interval_hours_counts": {str(k): int(v) for k, v in counts.items()},
        "date_min_utc": None if aligned.empty else aligned.timestamp.min().isoformat(),
        "date_max_utc": None if aligned.empty else aligned.timestamp.max().isoformat(),
        "source_interpolation_flag_counts": ({str(k): int(v) for k, v in raw["intp"].value_counts(dropna=False).items()}
                                             if source == "historical" and "intp" in raw else None),
        "first_valid_native_timestamp": None if native.empty else native.timestamp.min().isoformat(),
        "last_valid_native_timestamp": None if native.empty else native.timestamp.max().isoformat()
    }
    if aligned.empty:
        raise ValueError(f"{source}: no valid aligned observations; audit={report}")
    aligned["wind_mps"] = aligned.wind_knots * cfg["wind_knots_to_mps"]
    native_dates = native.groupby("storm_id").timestamp.agg(["min", "max"])
    aligned.attrs["native_event_ranges"] = {str(storm): (row["min"].isoformat(), row["max"].isoformat())
                                             for storm, row in native_dates.iterrows()}
    return aligned, report


def exclude_danas_overlap(history, danas, danas_report=None):
    """Conservatively exclude historical storms overlapping Danas' lifetime.

    Native (pre-cadence) valid date bounds are used for Danas if provided.
    Whole historical events are dropped; no attempt to match only names.
    """
    low = (pd.Timestamp(danas_report["first_valid_native_timestamp"]) if danas_report
           else danas.timestamp.min())
    high = (pd.Timestamp(danas_report["last_valid_native_timestamp"]) if danas_report
            else danas.timestamp.max())
    native_ranges = history.attrs.get("native_event_ranges")
    if native_ranges:
        overlap = [storm for storm, (start, end) in native_ranges.items()
                   if pd.Timestamp(start) <= high and pd.Timestamp(end) >= low]
    else:
        event_dates = history.groupby("storm_id").timestamp.agg(["min", "max"])
        overlap = event_dates.index[(event_dates["min"] <= high) & (event_dates["max"] >= low)].tolist()
    result = history.loc[~history.storm_id.isin(overlap)].reset_index(drop=True)
    return result, {"danas_lifetime_utc": [low.isoformat(), high.isoformat()],
                    "excluded_historical_storm_ids": sorted(map(str, overlap)),
                    "excluded_aligned_rows": len(history) - len(result)}


def near_region(frame, cfg):
    r = cfg["origin_region"]
    return (frame.latitude.between(r["lat_min"], r["lat_max"]) &
            frame.longitude.between(r["lon_min"], r["lon_max"])).to_numpy()


def _utc_seconds(series):
    return series.astype("datetime64[ns, UTC]").astype("int64").to_numpy() // 1_000_000_000


def _storm_rng(seed, storm_id, timestamp):
    """A reproducible seed per storm/timestamp, independent of iteration order."""
    key = f"{seed}|{storm_id}|{int(timestamp)}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))


def _physics(track, times, coords, exposure, cfg):
    dist = haversine(track.latitude.to_numpy()[:, None], track.longitude.to_numpy()[:, None],
                     coords[None, :, 1], coords[None, :, 0])
    wind = rankine_vortex(track.wind_mps.to_numpy()[:, None], dist,
                          cfg["rankine_radius_km"], cfg["rankine_decay"])
    fatigue_steps = np.zeros((len(track), 33), dtype=float)
    previous = np.zeros(33)
    interval = cfg["cadence_hours"] * 3600
    for i in range(len(track)):
        if i == 0 or times[i] - times[i-1] != interval:
            previous.fill(0)
        previous = np.maximum(0, previous + np.where(wind[i] >= cfg["fatigue_wind_mps"], 1, -1))
        fatigue_steps[i] = previous
    perturbation = np.stack([_storm_rng(cfg["seed"], track.storm_id.iloc[0], t)
                             .normal(0, cfg["label_wind_perturbation_sigma_mps"], 33) for t in times])
    noisy_wind = np.maximum(wind + perturbation, 0)
    fatigue_penalty = np.minimum(cfg["fatigue_cap"], fatigue_steps * cfg["fatigue_increment"])
    score = vulnerability_curve(noisy_wind) + cfg["coastal_weight"] * exposure[None, :] + fatigue_penalty
    return dist, wind, score


def build_snapshots(tracks, cfg):
    """Build complete (snapshot, bus, time, feature) tensors and separate label audit."""
    validate_config(cfg)
    geometry, exposure_by_bus = bus_geometry()
    coords = np.array([geometry[bus] for bus in BUS_IDS], dtype=float)
    exposure = np.array([exposure_by_bus[bus] for bus in BUS_IDS], dtype=float)
    lookback, horizon, step = cfg["lookback_steps"], cfg["forecast_horizon_steps"], cfg["cadence_hours"] * 3600
    bounds = np.asarray(cfg["feature_bounds"], dtype=float)
    X_raw, X_angle, Ys, risk, ids, storms, origins, targets, inputs = [], [], [], [], [], [], [], [], []
    event_audit = []
    clipping = np.zeros((4, 2), dtype=np.int64)
    for storm, group in tracks.groupby("storm_id", sort=True):
        group = group.sort_values("timestamp", kind="stable").reset_index(drop=True)
        times = _utc_seconds(group.timestamp)
        if len(np.unique(times)) != len(times) or (len(times) > 1 and np.any(np.diff(times) <= 0)):
            raise ValueError(f"{storm}: invalid chronology after normalization.")
        near = near_region(group, cfg)
        if not near.any():
            event_audit.append({"storm_id": str(storm), "aligned_rows": len(group),
                                "origin_candidates": 0, "non_contiguous_windows": 0,
                                "boundary_windows": 0, "snapshots": 0,
                                "positive_labels": 0, "negative_labels": 0})
            continue
        dist, wind, scores = _physics(group, times, coords, exposure, cfg)
        accepted, gap_rejects, boundary_rejects, positive = 0, 0, 0, 0
        for origin in np.flatnonzero(near):
            start, target = origin-lookback+1, origin+horizon
            if start < 0 or target >= len(group):
                boundary_rejects += 1
                continue
            if not np.all(np.diff(times[start:target+1]) == step):
                gap_rejects += 1
                continue
            w = wind[start:origin+1].T
            d = dist[start:origin+1].T
            delta = np.broadcast_to((w[:, -1] - w[:, 0])[:, None], w.shape)
            coast = np.broadcast_to(exposure[:, None], w.shape)
            raw = np.stack((w, delta, d, coast), axis=-1)
            clipping[:, 0] += (raw < bounds[:, 0]).sum(axis=(0, 1))
            clipping[:, 1] += (raw > bounds[:, 1]).sum(axis=(0, 1))
            angle = -np.pi + 2*np.pi * ((np.clip(raw, bounds[:, 0], bounds[:, 1]) - bounds[:, 0])
                                       / (bounds[:, 1] - bounds[:, 0]))
            y = (scores[target] >= cfg["risk_threshold"]).astype(np.uint8)
            stamp = int(times[origin])
            X_raw.append(raw.astype(np.float32))
            X_angle.append(angle.astype(np.float32))
            Ys.append(y)
            risk.append(scores[target].copy())
            ids.append(f"{storm}@{stamp}")
            storms.append(str(storm))
            origins.append(stamp)
            targets.append(int(times[target]))
            inputs.append(times[start:origin+1].copy())
            accepted += 1
            positive += int(y.sum())
        event_audit.append({"storm_id": str(storm), "aligned_rows": len(group),
                            "origin_candidates": int(near.sum()),
                            "non_contiguous_windows": gap_rejects,
                            "boundary_windows": boundary_rejects,
                            "snapshots": accepted, "positive_labels": positive,
                            "negative_labels": accepted*33-positive})
    n = len(ids)
    dataset = {"X_raw": np.asarray(X_raw, dtype=np.float32).reshape(n, 33, lookback, 4),
               "X_angle": np.asarray(X_angle, dtype=np.float32).reshape(n, 33, lookback, 4),
               "y": np.asarray(Ys, dtype=np.uint8).reshape(n, 33),
               "snapshot_id": np.asarray(ids, dtype=str), "storm_id": np.asarray(storms, dtype=str),
               "origin_utc_s": np.asarray(origins, dtype=np.int64),
               "target_utc_s": np.asarray(targets, dtype=np.int64),
               "input_utc_s": np.asarray(inputs, dtype=np.int64).reshape(n, lookback),
               "bus_id": np.asarray(BUS_IDS, dtype=np.int64), "edge_index": fixed_edge_index(),
               "feature_names": np.asarray(FEATURE_NAMES, dtype=str)}
    return dataset, np.asarray(risk, dtype=np.float64).reshape(n, 33), event_audit, {
        name: {"below_bound": int(clipping[i, 0]), "above_bound": int(clipping[i, 1])}
        for i, name in enumerate(FEATURE_NAMES)}


def split_storms(storm_ids, cfg):
    """Label-blind, deterministic whole-storm split by event count.

    Snapshot counts and class balance are reported after assignment. Never
    retry a seed or move events to improve held-out metrics/prevalence.
    """
    storms = sorted(set(map(str, storm_ids)))
    if len(storms) < 4:
        raise ValueError(f"Four-way split requires four eligible historical storms; found {len(storms)}.")
    if any(not x.startswith("historical:") for x in storms):
        raise ValueError("Only historical event IDs may enter the four-way split.")
    fractions = np.array([cfg["partition_fractions"][p] for p in PARTITIONS])
    desired = len(storms) * fractions
    counts = np.ones(4, dtype=int)
    while counts.sum() < len(storms):
        counts[int(np.argmax(desired - counts))] += 1
    # Seeded stable ordering is independent of row order and of labels.
    order = sorted(storms, key=lambda storm: hashlib.sha256(
        f"{cfg['seed']}|partition|{storm}".encode()).digest())
    mapping = {}
    i = 0
    for name, count in zip(PARTITIONS, counts):
        mapping[name] = sorted(order[i:i+count])
        i += count
    by_storm = {storm: p for p, groups in mapping.items() for storm in groups}
    assignment = np.asarray([by_storm[str(storm)] for storm in storm_ids], dtype=str)
    return assignment, mapping


def validate_dataset(dataset, risk, cfg, *, case_study=False):
    """Structural, temporal, geographic, feature and label invariants."""
    n = len(dataset["snapshot_id"])
    lookback = cfg["lookback_steps"]
    step = cfg["cadence_hours"] * 3600
    if n < 1 or any(len(dataset[k]) != n for k in
                     ("X_raw", "X_angle", "y", "storm_id", "origin_utc_s", "target_utc_s", "input_utc_s", "partition")):
        raise ValueError("Dataset has no snapshots or inconsistent sample axes.")
    for key in ("X_raw", "X_angle"):
        if dataset[key].shape != (n, 33, lookback, 4) or not np.isfinite(dataset[key]).all():
            raise ValueError(f"Invalid {key} tensor.")
    if risk.shape != (n, 33) or not np.isfinite(risk).all():
        raise ValueError("Invalid label audit scores.")
    if dataset["y"].shape != (n, 33) or not np.isin(dataset["y"], [0, 1]).all():
        raise ValueError("Invalid binary bus labels.")
    if not np.array_equal(dataset["y"], risk >= cfg["risk_threshold"]):
        raise ValueError("Labels do not match the declared synthetic risk rule.")
    if len(set(dataset["snapshot_id"])) != n or len(set(zip(dataset["storm_id"], dataset["origin_utc_s"]))) != n:
        raise ValueError("Duplicate snapshot identities.")
    expected_ids = [f"{s}@{int(t)}" for s, t in zip(dataset["storm_id"], dataset["origin_utc_s"])]
    if not np.array_equal(dataset["snapshot_id"], expected_ids):
        raise ValueError("Snapshot identity differs from its event/origin.")
    if (dataset["input_utc_s"].shape != (n, lookback) or
        not np.all(np.diff(dataset["input_utc_s"], axis=1) == step) or
        not np.array_equal(dataset["input_utc_s"][:, -1], dataset["origin_utc_s"]) or
        not np.all(dataset["input_utc_s"] % step == 0) or
        not np.all(dataset["target_utc_s"] - dataset["origin_utc_s"] == step*cfg["forecast_horizon_steps"])):
        raise ValueError("Temporal leakage or irregular cadence/lead time.")
    if not np.array_equal(dataset["bus_id"], BUS_IDS) or not np.array_equal(dataset["edge_index"], fixed_edge_index()):
        raise ValueError("Invalid topology/bus ordering.")
    if not np.array_equal(dataset["feature_names"], FEATURE_NAMES):
        raise ValueError("Unexpected model input feature set.")
    raw, angles = dataset["X_raw"], dataset["X_angle"]
    bounds = np.asarray(cfg["feature_bounds"], dtype=float)
    expected_angles = -np.pi + 2*np.pi * (np.clip(raw, bounds[:, 0], bounds[:, 1]) - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
    if not np.allclose(angles, expected_angles, atol=2e-6, rtol=1e-6):
        raise ValueError("Quantum angle features do not match fixed physical scaling.")
    if not np.allclose(raw[:, :, :, 1], (raw[:, :, -1, 0] - raw[:, :, 0, 0])[:, :, None], atol=1e-5):
        raise ValueError("Window wind delta is inconsistent.")
    _, exposure_by_bus = bus_geometry()
    coast = np.array([exposure_by_bus[bus] for bus in BUS_IDS])
    if (np.any(raw[:, :, :, 0] < 0) or np.any(raw[:, :, :, 2] < 0) or
        not np.allclose(raw[:, :, :, 3], coast[None, :, None], atol=1e-6)):
        raise ValueError("Invalid physical feature values.")
    if case_study:
        if set(dataset["storm_id"]) != {DANAS_ID} or set(dataset["partition"]) != {"case_study"}:
            raise ValueError("Danas is not isolated as a separate external case study.")
    else:
        if set(dataset["partition"]) != set(PARTITIONS) or any(not x.startswith("historical:") for x in dataset["storm_id"]):
            raise ValueError("Historical partition is missing or contains non-historical data.")
        expected, _ = split_storms(dataset["storm_id"], cfg)
        if not np.array_equal(dataset["partition"], expected):
            raise ValueError("Partition membership differs from frozen whole-event assignment.")
        for storm in set(dataset["storm_id"]):
            if len(set(dataset["partition"][dataset["storm_id"] == storm])) != 1:
                raise ValueError("Storm leakage across partitions.")
    return True


def distribution(dataset, risk):
    rows = []
    for partition in sorted(set(dataset["partition"])):
        mask = dataset["partition"] == partition
        y = dataset["y"][mask]
        count = int(y.size)
        score = risk[mask]
        rows.append({"partition": partition, "storms": int(len(set(dataset["storm_id"][mask]))),
                     "snapshots": int(mask.sum()), "bus_labels": count,
                     "positive_labels": int(y.sum()), "negative_labels": count-int(y.sum()),
                     "positive_fraction": float(y.mean()),
                     "risk_min": float(score.min()), "risk_max": float(score.max()),
                     "positive_fraction_threshold_0_38": float((score >= 0.38).mean()),
                     "positive_fraction_threshold_0_45": float((score >= 0.45).mean())})
    return rows
