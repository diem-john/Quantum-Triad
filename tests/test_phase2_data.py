"""Phase 2 dependency-light regressions (also runnable with unittest)."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.prepare_phase2 import build, verify
from src.grid_geometry import BRANCHES, BUS_IDS, ANCHORS, bus_geometry, validate_geometry, fixed_edge_index
from src.phase2_data import (DANAS_ID, build_snapshots, distribution, exclude_danas_overlap,
                             load_config, read_tracks, split_storms, validate_dataset)
from src.utils import haversine, rankine_vortex, vulnerability_curve

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/phase2.dataset.json"
DANAS = ROOT / "data/raw/typhoon_danas.csv"


def history_rows(storm_count=8, n=12):
    rows = []
    for i in range(storm_count):
        for t in range(n):
            date = pd.Timestamp("2018-08-01") + pd.Timedelta(days=i*3, hours=t*3)
            rows.append({"Date": date.strftime("%d/%m/%Y %H:%M"), "seq_id": f"storm-{i}",
                         "lat": 23.48, "lng": 120.12 + .025*t, "wind": 20 if t % 2 == 0 else 110})
    return pd.DataFrame(rows)


class Phase2Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(CFG)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def read_history(self, frame):
        path = self.root / "history.csv"
        frame.to_csv(path, index=False)
        return read_tracks(path, "historical", self.cfg)

    def historical_dataset(self):
        tracks, _ = self.read_history(history_rows())
        arrays, risk, _, _ = build_snapshots(tracks, self.cfg)
        arrays["partition"], _ = split_storms(arrays["storm_id"], self.cfg)
        return arrays, risk

    def test_radial_geometry_is_reproducible_and_anchors_exact(self):
        np.random.seed(1)
        first = bus_geometry()
        np.random.seed(999)
        self.assertEqual(first, bus_geometry())
        self.assertEqual(tuple(first[0]), BUS_IDS)
        for bus, coord in ANCHORS.items():
            self.assertEqual(first[0][bus], coord)
        self.assertTrue(validate_geometry()["radial_connected"])
        self.assertEqual(len(BRANCHES), 35)
        self.assertEqual(fixed_edge_index().shape, (2, 64))

    def test_physics_boundary_and_array_contracts(self):
        np.testing.assert_allclose(haversine(23, 120, [23, 23], [120, 121])[0], 0)
        np.testing.assert_allclose(rankine_vortex(60, [0, 15, 30, 120]), [0, 30, 60, 30])
        np.testing.assert_allclose(vulnerability_curve([0, 15, 30, 100]), [.02, .02, .62, .95])

    def test_danas_source_and_case_study(self):
        frame, audit = read_tracks(DANAS, "danas", self.cfg)
        self.assertEqual(audit["raw_rows"], 39)
        self.assertEqual(audit["aligned_rows"], 39)
        self.assertEqual(set(frame.storm_id), {DANAS_ID})
        arrays, risk, _, _ = build_snapshots(frame, self.cfg)
        arrays["partition"] = np.full(len(risk), "case_study")
        self.assertEqual(arrays["X_raw"].shape, (11, 33, 4, 4))
        self.assertTrue(validate_dataset(arrays, risk, self.cfg, case_study=True))

    def test_malformed_rows_deduplication_and_cadence(self):
        rows = history_rows(1, 12)
        duplicate = rows.iloc[[0]].copy()
        conflict = rows.iloc[[1]].copy()
        conflict["wind"] = 55
        bad = rows.iloc[[2]].copy()
        bad["Date"] = "bad"
        zero = rows.iloc[[3]].copy()
        zero["wind"] = 0
        off = rows.iloc[[4]].copy()
        off["Date"] = "01/08/2018 01:00"
        frame, audit = self.read_history(pd.concat([rows, duplicate, conflict, bad, zero, off]))
        self.assertEqual(audit["raw_rows"], 17)
        self.assertEqual(audit["rejected_rows"], 2)
        self.assertEqual(audit["exact_duplicate_rows_removed"], 1)
        self.assertEqual(audit["conflicting_timestamp_rows_removed"], 2)
        self.assertEqual(audit["off_cadence_rows_removed"], 1)
        self.assertEqual(len(frame), 11)
        self.assertTrue(frame.timestamp.is_monotonic_increasing)
        self.assertAlmostEqual(frame.iloc[0].wind_mps, 20*0.51444)

    def test_invalid_schema_is_not_inferred(self):
        with self.assertRaisesRegex(ValueError, "missing columns"):
            self.read_history(history_rows().drop(columns="wind"))

    def test_danas_overlap_excludes_whole_historical_storm(self):
        frame, _ = self.read_history(history_rows())
        case, report = read_tracks(DANAS, "danas", self.cfg)
        frame.loc[frame.storm_id == "historical:storm-0", "timestamp"] = case.timestamp.iloc[0]
        frame.attrs.clear()
        filtered, overlap = exclude_danas_overlap(frame, case, report)
        self.assertNotIn("historical:storm-0", set(filtered.storm_id))
        self.assertEqual(overlap["excluded_historical_storm_ids"], ["historical:storm-0"])

    def test_no_gaps_in_lookback_or_horizon(self):
        rows = history_rows(1)
        rows = rows.drop(index=5)
        frame, _ = self.read_history(rows)
        data, _, events, _ = build_snapshots(frame, self.cfg)
        self.assertGreater(events[0]["non_contiguous_windows"], 0)
        self.assertTrue(np.all(np.diff(data["input_utc_s"], axis=1) == 10800))
        missing = pd.Timestamp("2018-08-01 15:00", tz="UTC").timestamp()
        self.assertTrue(np.all((data["input_utc_s"][:, 0] > missing) | (data["target_utc_s"] < missing)))

    def test_forecast_inputs_not_affected_by_future_wind(self):
        rows = history_rows(1)
        track, _ = self.read_history(rows)
        a, _, _, _ = build_snapshots(track, self.cfg)
        rows.loc[5, "wind"] = 210
        track, _ = self.read_history(rows)
        b, _, _, _ = build_snapshots(track, self.cfg)
        self.assertEqual(a["snapshot_id"][0], b["snapshot_id"][0])
        np.testing.assert_array_equal(a["X_raw"][0], b["X_raw"][0])
        np.testing.assert_array_equal(a["X_angle"][0], b["X_angle"][0])
        self.assertEqual(a["target_utc_s"][0]-a["origin_utc_s"][0], 21600)

    def test_reproducibility_after_row_shuffle(self):
        rows = history_rows(4)
        track, _ = self.read_history(rows)
        a, ya, _, _ = build_snapshots(track, self.cfg)
        track, _ = self.read_history(rows.sample(frac=1, random_state=42))
        b, yb, _, _ = build_snapshots(track, self.cfg)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        np.testing.assert_array_equal(ya, yb)

    def test_partition_seed_is_label_blind_and_event_disjoint(self):
        storms = np.repeat([f"historical:{i}" for i in range(20)], 3)
        assignments, mapping = split_storms(storms, self.cfg)
        _, reversed_mapping = split_storms(storms[::-1], self.cfg)
        self.assertEqual(mapping, reversed_mapping)
        self.assertEqual([len(mapping[k]) for k in ("train","validation","calibration","test")], [12,3,2,3])
        for s in set(storms):
            self.assertEqual(len(set(assignments[storms == s])), 1)
        with self.assertRaisesRegex(ValueError, "four eligible"):
            split_storms(storms[:3], self.cfg)

    def test_validate_candidate_and_detect_label_or_time_corruption(self):
        arrays, risk = self.historical_dataset()
        self.assertTrue(validate_dataset(arrays, risk, self.cfg))
        changed = dict(arrays)
        changed["y"] = arrays["y"].copy()
        changed["y"][0,0] = 1-changed["y"][0,0]
        with self.assertRaisesRegex(ValueError, "risk rule"):
            validate_dataset(changed, risk, self.cfg)
        changed = dict(arrays)
        changed["target_utc_s"] = arrays["origin_utc_s"].copy()
        with self.assertRaisesRegex(ValueError, "Temporal leakage"):
            validate_dataset(changed, risk, self.cfg)

    def test_corrupted_angle_and_partition_are_rejected(self):
        arrays, risk = self.historical_dataset()
        changed = dict(arrays)
        changed["X_angle"] = arrays["X_angle"].copy()
        changed["X_angle"][0,0,0,0] += 1
        with self.assertRaisesRegex(ValueError, "fixed physical scaling"):
            validate_dataset(changed, risk, self.cfg)
        changed = dict(arrays)
        changed["partition"] = arrays["partition"].copy()
        changed["partition"][0] = "test" if changed["partition"][0] != "test" else "train"
        with self.assertRaisesRegex(ValueError, "frozen"):
            validate_dataset(changed, risk, self.cfg)

    def test_threshold_revision_changes_only_labels_and_retains_storm_split(self):
        self.assertEqual(self.cfg["risk_threshold"], 0.43)
        tracks, _ = self.read_history(history_rows())
        revised, revised_risk, _, _ = build_snapshots(tracks, self.cfg)
        for prior_threshold in (0.40, 0.45):
            prior = {**self.cfg, "risk_threshold": prior_threshold}
            old, old_risk, _, _ = build_snapshots(tracks, prior)
            np.testing.assert_array_equal(revised_risk, old_risk)
            for key in revised:
                if key != "y":
                    np.testing.assert_array_equal(revised[key], old[key])
            np.testing.assert_array_equal(revised["y"], old_risk >= 0.43)
            if prior_threshold < 0.43:
                self.assertTrue(np.all(revised["y"] <= old["y"]))
            else:
                self.assertTrue(np.all(revised["y"] >= old["y"]))
            self.assertEqual(split_storms(revised["storm_id"], self.cfg)[1],
                             split_storms(old["storm_id"], prior)[1])

    def test_calm_coastal_risk_alone_no_longer_creates_positive_label(self):
        # Isolate the calm-wind, zero-fatigue score; remove stochastic wind
        # perturbation in this fixture only, not in the candidate config.
        rows = history_rows(storm_count=1)
        rows["wind"] = 1.0
        tracks, _ = self.read_history(rows)
        revised = {**self.cfg, "label_wind_perturbation_sigma_mps": 0.0}
        prior = {**revised, "risk_threshold": 0.40}
        new_data, score, _, _ = build_snapshots(tracks, revised)
        old_data, old_score, _, _ = build_snapshots(tracks, prior)
        self.assertGreater(len(score), 0)
        np.testing.assert_array_equal(score, old_score)
        np.testing.assert_allclose(score[:, 17], 0.42)
        self.assertAlmostEqual(float(score.max()), 0.42)
        self.assertFalse(np.any(new_data["y"]))
        self.assertTrue(np.all(old_data["y"][:, 17] == 1))

    def test_end_to_end_manifest_and_tamper_detection(self):
        path = self.root / "history.csv"
        history_rows().to_csv(path, index=False)
        out = self.root / "candidate"
        with patch("scripts.prepare_phase2.git_metadata", return_value={"commit":"fixture-sha","tracked_worktree_dirty":False}):
            result = build(path, DANAS, CFG, out)
            second = build(path, DANAS, CFG, self.root / "repeat")
        self.assertEqual(result["dataset_id"], second["dataset_id"])
        self.assertTrue(result["candidate_checks_passed"])
        self.assertEqual(result["dataset_id"], verify(out)["dataset_id"])
        self.assertTrue(result["requires_researcher_approval"])
        with self.assertRaises(FileExistsError):
            build(path, DANAS, CFG, out)
        with (out/"historical_snapshots.csv").open("a") as f:
            f.write("tamper\n")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            verify(out)

if __name__ == "__main__":
    unittest.main()
