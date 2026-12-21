"""Build/verify a Phase 2 dataset candidate without training any model."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from src.grid_geometry import BUS_IDS, BRANCHES, bus_geometry, validate_geometry
from src.phase2_data import (FEATURE_NAMES, FEATURE_UNITS, PARTITIONS, build_snapshots,
                             distribution, exclude_danas_overlap, load_config,
                             read_tracks, sha256_file, split_storms, validate_config,
                             validate_dataset)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git_metadata():
    def read(*args):
        try:
            return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = read("status", "--porcelain", "--untracked-files=no")
    return {"commit": read("rev-parse", "HEAD"), "tracked_worktree_dirty": None if status is None else bool(status)}


@contextmanager
def staged_directory(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing candidate: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".phase2-", dir=output.parent))
    try:
        yield staging
        if output.exists():
            raise FileExistsError(f"Output appeared during preparation: {output}")
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def export_dataset(root, name, dataset, risk):
    np.savez_compressed(root / f"{name}.npz", **dataset)
    # The future vulnerability score is audit-only, not included in inputs.
    np.savez_compressed(root / f"{name}_label_audit.npz",
                        snapshot_id=dataset["snapshot_id"], risk_score=risk)
    n = len(dataset["snapshot_id"])
    meta = {key: dataset[key] for key in ("snapshot_id", "storm_id", "partition",
                                          "origin_utc_s", "target_utc_s")}
    pd.DataFrame(meta).to_csv(root / f"{name}_snapshots.csv", index=False)
    # Last-step row-wise benchmark view; model inputs explicitly named in manifest.
    # The actual forecasting task uses the complete NPZ tensor.
    columns = {k: np.repeat(v, 33) for k, v in meta.items()}
    columns["bus_id"] = np.tile(dataset["bus_id"], n)
    for i, feature in enumerate(FEATURE_NAMES):
        columns[f"{feature} (rad)"] = dataset["X_angle"][:, :, -1, i].reshape(-1)
    columns["Failure_Label"] = dataset["y"].reshape(-1)
    pd.DataFrame(columns).to_csv(root / f"{name}_row_features.csv", index=False)


def acceptance_issues(distributions):
    return [f"{row['partition']} lacks one of the two modeled classes"
            for row in distributions if row["partition"] in PARTITIONS and
            min(row["positive_labels"], row["negative_labels"]) == 0]


def build(history_path, danas_path, config_path, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing candidate: {output}")
    cfg = load_config(config_path)
    config_hash = sha256_file(config_path)
    source_hashes_before = [sha256_file(history_path), sha256_file(danas_path)]
    history, haudit = read_tracks(history_path, "historical", cfg)
    danas, daudit = read_tracks(danas_path, "danas", cfg)
    history, overlap = exclude_danas_overlap(history, danas, daudit)
    historical, hrisk, hevents, hclip = build_snapshots(history, cfg)
    case, drisk, devents, dclip = build_snapshots(danas, cfg)
    historical["partition"], mapping = split_storms(historical["storm_id"], cfg)
    case["partition"] = np.full(len(case["snapshot_id"]), "case_study", dtype="U10")
    validate_dataset(historical, hrisk, cfg)
    validate_dataset(case, drisk, cfg, case_study=True)
    if set(historical["storm_id"]) & set(case["storm_id"]):
        raise ValueError("Historical and case-study event IDs overlap.")
    hist_counts = distribution(historical, hrisk)
    case_counts = distribution(case, drisk)
    issues = acceptance_issues(hist_counts)
    meta = git_metadata()
    if meta["tracked_worktree_dirty"] is not False:
        issues.append("Tracked worktree is dirty or cannot be verified; rerun from committed code.")
    if meta["commit"] is None:
        issues.append("No Git commit detected; reproducibility cannot be accepted.")
    if source_hashes_before != [sha256_file(history_path), sha256_file(danas_path)] or config_hash != sha256_file(config_path):
        raise RuntimeError("Input/config changed during build; refusing to publish.")
    grid = validate_geometry()
    with staged_directory(output) as root:
        coords, exposure = bus_geometry()
        pd.DataFrame([{"bus_id": b, "longitude": coords[b][0], "latitude": coords[b][1],
                       "coastal_exposure": exposure[b]} for b in BUS_IDS]).to_csv(root / "grid_buses.csv", index=False)
        pd.DataFrame([(i+1, u, v, r, x, kind, kind == "Fixed")
                      for i, (u, v, r, x, kind) in enumerate(BRANCHES)],
                     columns=["branch_id", "from_bus", "to_bus", "resistance_ohm", "reactance_ohm",
                              "type", "normally_closed"]).to_csv(root / "grid_branches.csv", index=False)
        export_dataset(root, "historical", historical, hrisk)
        export_dataset(root, "danas", case, drisk)
        pd.DataFrame(hevents + devents).to_csv(root / "event_audit.csv", index=False)
        pd.DataFrame(hist_counts + case_counts).to_csv(root / "partition_audit.csv", index=False)
        write_json(root / "partition_manifest.json", {"method": "label-blind seeded SHA256 event order; event counts, not row counts",
                                                     "fractions": cfg["partition_fractions"], "seed": cfg["seed"],
                                                     "historical_storms": mapping,
                                                     "independent_case_study": ["danas:2025"]})
        write_json(root / "source_audit.json", {"historical": haudit, "danas": daudit,
                                               "excluded_historical_overlap": overlap})
        write_json(root / "config.json", cfg)
        manifest = {
            "stage": "Phase 2 dataset candidate; not approved for final training",
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "git": meta, "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
            "source_sha256": {"historical": haudit["sha256"], "danas": daudit["sha256"]},
            "source_config_sha256": config_hash,
            "feature_names": list(FEATURE_NAMES), "physical_units": list(FEATURE_UNITS),
            "row_feature_columns": [f"{name} (rad)" for name in FEATURE_NAMES],
            "tensor_order": ["snapshot", "bus", "time", "feature"],
            "lookback_steps": cfg["lookback_steps"], "cadence_hours": cfg["cadence_hours"],
            "forecast_horizon_hours": cfg["cadence_hours"]*cfg["forecast_horizon_steps"],
            "risk_threshold": cfg["risk_threshold"],
            "label_definition": "Synthetic future vulnerability score >= threshold; not measured outages or a calibrated probability",
            "historical_shape": list(historical["X_raw"].shape), "danas_shape": list(case["X_raw"].shape),
            "grid": grid, "partition_counts": hist_counts, "case_study_counts": case_counts,
            "feature_clipping_values": {"historical": hclip, "danas": dclip},
            "structural_validation_passed": True, "candidate_checks_passed": not issues,
            "acceptance_issues": issues, "requires_researcher_approval": True,
            "warnings": ["Historical Date UTC and wind knots assumed from repository convention; confirm provenance.",
                         "Zero/nonpositive wind and invalid records excluded, not interpreted as observed calm.",
                         "Danas wind agency/cadence may differ from historical source; case study is not a fourth training dataset.",
                         "Static coastal score and meteorological perturbation are synthetic label inputs, not quantum noise.",
                         "Normal graph uses fixed radial edges; existing three switchable edges retained as normally open, not full electrical feasibility.",
                         "Class balance audited after label-blind partition allocation; no balancing or label fabrication.",
                         "Do not feed target timestamps, risk_score, IDs, labels or split metadata into the model."],
            "files_sha256": {p.name: sha256_file(p) for p in sorted(root.iterdir())}
        }
        # The dataset identity excludes timestamps, paths and the enclosing manifest.
        identity = {"inputs": manifest["source_sha256"], "config": config_hash,
                    "files": manifest["files_sha256"]}
        manifest["dataset_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        write_json(root / "manifest.json", manifest)
        verify(root)
    return manifest


def verify(root):
    root = Path(root)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    actual = {p.name for p in root.iterdir() if p.is_file() and p.name != "manifest.json"}
    if actual != set(m["files_sha256"]):
        raise ValueError("Candidate file inventory differs from manifest.")
    for name, checksum in m["files_sha256"].items():
        if sha256_file(root / name) != checksum:
            raise ValueError(f"Checksum differs: {name}")
    identity = {"inputs": m["source_sha256"], "config": m["source_config_sha256"],
                "files": m["files_sha256"]}
    if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != m["dataset_id"]:
        raise ValueError("Dataset identity differs from manifest.")
    cfg = load_config(root / "config.json")
    issues = acceptance_issues(m["partition_counts"])
    if m["git"]["tracked_worktree_dirty"] is not False:
        issues.append("Tracked worktree is dirty or cannot be verified; rerun from committed code.")
    if m["git"]["commit"] is None:
        issues.append("No Git commit detected; reproducibility cannot be accepted.")
    if (m["acceptance_issues"] != issues or m["candidate_checks_passed"] != (not issues)
        or m["requires_researcher_approval"] is not True):
        raise ValueError("Candidate acceptance flags are inconsistent.")
    for name in ("historical", "danas"):
        with np.load(root / f"{name}.npz", allow_pickle=False) as npz:
            arrays = dict(npz)
        with np.load(root / f"{name}_label_audit.npz", allow_pickle=False) as audit:
            if not np.array_equal(arrays["snapshot_id"], audit["snapshot_id"]):
                raise ValueError("Label audit IDs differ.")
            validate_dataset(arrays, audit["risk_score"], cfg, case_study=(name=="danas"))
            counts = distribution(arrays, audit["risk_score"])
            if counts != m["partition_counts" if name=="historical" else "case_study_counts"]:
                raise ValueError("Partition label distribution differs from manifest.")
        if list(arrays["X_raw"].shape) != m[f"{name}_shape"]:
            raise ValueError("Tensor shape differs from manifest.")
        if name == "historical":
            _, groups = split_storms(arrays["storm_id"], cfg)
            persisted = json.loads((root / "partition_manifest.json").read_text())
            if groups != persisted["historical_storms"]:
                raise ValueError("Frozen event manifest differs from tensor assignments.")
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, default=Path("data/raw/typhoon_data.csv"))
    p.add_argument("--danas", type=Path, default=Path("data/raw/typhoon_danas.csv"))
    p.add_argument("--config", type=Path, default=Path("configs/phase2.dataset.json"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--output-dir", type=Path)
    group.add_argument("--verify", type=Path)
    args = p.parse_args()
    try:
        m = verify(args.verify) if args.verify else build(args.history, args.danas, args.config, args.output_dir)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(f"Phase 2 failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: m[k] for k in ("dataset_id", "historical_shape", "danas_shape",
                                        "partition_counts", "case_study_counts", "grid",
                                        "candidate_checks_passed", "acceptance_issues",
                                        "requires_researcher_approval")}, indent=2))
    print(f"Candidate location: {args.verify or args.output_dir}")
    return 0 if m["candidate_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
