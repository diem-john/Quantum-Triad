"""Synthetic SOTA regression tests; no approved held-out data is used."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.classical_baselines import Partition, evaluate_scores
from src.grid_geometry import BUS_IDS, bus_geometry, fixed_edge_index
from src.phase2_data import sha256_file
from scripts.summarize_resq_sota import aggregate

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/"configs/resq.sota.json"
APPROVAL = ROOT/"configs/approved_dataset.json"


class TestSotaProtocol(unittest.TestCase):
    def test_summary_integrity_and_completion(self):
        cfg, approval = json.loads(CONFIG.read_text()), json.loads(APPROVAL.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/"runs"/"seed42"
            run.mkdir(parents=True)
            rows = []
            for policy in ("default", "validation_selected"):
                metrics = evaluate_scores([0, 0, 1, 1], [.1, .3, .7, .9], .5, "probability")
                rows.append(dict(model=cfg["models"][0], seed=42, decision_policy=policy,
                                 fit_seconds=1., validation_inference_seconds=.1, **metrics))
            pd.DataFrame(rows).to_csv(run/"validation_metrics.csv", index=False)
            manifest = {"status": "validation_only_not_final_evaluation", "dataset_id": approval["dataset_id"],
                        "dataset_approval_sha256": sha256_file(APPROVAL), "sota_config_sha256": sha256_file(CONFIG),
                        "model_fit_partitions": ["train"], "model_selection_partitions": ["validation"],
                        "model_prediction_partitions": ["validation"], "heldout_model_predictions_generated": False,
                        "git": {"commit": "fixture", "tracked_worktree_dirty": False},
                        "seed": 42, "models": [cfg["models"][0]],
                        "file_sha256": {"validation_metrics.csv": sha256_file(run/"validation_metrics.csv")}}
            (run/"run_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Missing declared"):
                aggregate(root/"runs", root/"summary")
            result = aggregate(root/"runs", root/"summary", require_complete=False)
            self.assertFalse(result["complete"])
            self.assertEqual(result["observed_model_seed_runs"], 1)
            with (run/"validation_metrics.csv").open("a") as stream:
                stream.write("tamper\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                aggregate(root/"runs", root/"bad", require_complete=False)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch runtime unavailable")
class TestSotaTorch(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(42)
        torch.set_num_threads(1)
        coords, exposure = bus_geometry()
        self.coords = [coords[b] for b in BUS_IDS]
        self.edges = fixed_edge_index()
        rng = np.random.default_rng(15)
        def fixture(n, storm):
            x = rng.normal(0, 1, (n, 33, 4, 4)).astype(np.float32)
            x[..., 3] = np.asarray([exposure[b] for b in BUS_IDS])[None, :, None]
            y = (x[..., -1, 0] > .6).astype(np.int64)
            return Partition(x, x.copy(), y, np.full(n, storm),
                             np.asarray([f"{storm}:{i}" for i in range(n)]))
        self.train, self.val = fixture(8, "train"), fixture(4, "validation")
        self.cfg = json.loads(CONFIG.read_text())
        self.cfg["training"].update(epochs=2, patience=2, batch_size=4)
        self.cfg["network"].update(hidden=8, heads=2)
        self.cfg["cgan"].update(epochs=2, hidden=8, latent=4)

    def test_relations_and_snapshot_isolation(self):
        import torch
        from src.sota_models import MODEL_IDS, build_model, make_relations
        electrical, geo = make_relations(self.edges, self.coords, 3)
        self.assertEqual(int(electrical.sum()), 64)
        self.assertTrue(torch.equal(electrical, electrical.T))
        self.assertTrue(torch.equal(geo, geo.T))
        self.assertFalse(bool(geo.diag().any()))
        self.assertTrue(bool((geo & ~electrical).any()))
        x = torch.tensor(self.train.X_raw[:2])
        for mid in MODEL_IDS:
            model = build_model(mid, features=4, steps=4, hidden=8, heads=2, dropout=.2, cheb_order=3)
            model.eval()
            y = model(x, electrical, geo)
            self.assertEqual(tuple(y.shape), (2, 33))
            self.assertTrue(bool(torch.isfinite(y).all()))
            y2 = model(torch.cat((x[:1], x[1:]+50)), electrical, geo)
            torch.testing.assert_close(y[0], y2[0], atol=1e-5, rtol=1e-5)
            y.sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_train_only_scaler_and_gan_static_features(self):
        import torch
        from src.sota_models import make_relations
        from src.sota_training import standardize, augment_rare_windows, set_seed
        xtr, _, scaler = standardize(self.train.X_raw, self.val.X_raw+1000)
        np.testing.assert_allclose(scaler.mean_, self.train.X_raw.reshape(-1, 4).mean(0, dtype=np.float64))
        set_seed(42, 1)
        adj, _ = make_relations(self.edges, self.coords, 3)
        labels = torch.tensor(self.train.y, dtype=torch.float32)
        xs, ys, ids, info = augment_rare_windows(xtr, labels, adj, self.cfg, 42, torch.device("cpu"))
        self.assertEqual(len(xs), 4)
        torch.testing.assert_close(ys, labels[ids])
        self.assertTrue(bool((ys.sum(-1)>0).all()))
        torch.testing.assert_close(xs[..., 3], xtr[0:1, :, :, 3].expand_as(xs[..., 3]))
        self.assertTrue(bool((xs[..., :3] >= xtr[..., :3].amin(dim=(0,1,2))).all()))
        self.assertTrue(bool((xs[..., :3] <= xtr[..., :3].amax(dim=(0,1,2))).all()))
        self.assertEqual(info["condition_source"], "train_only_positive_containing_maps")

    def test_fit_checkpoint_replay_and_leakage_guard(self):
        import torch
        from src.sota_models import MODEL_IDS, build_model
        from src.sota_training import fit_sota, predict
        for mid in MODEL_IDS:
            result = fit_sota(mid, self.train, self.val, self.edges, self.coords, self.cfg, 42, 1, "cpu")
            self.assertEqual(result["scores"].shape, self.val.y.shape)
            self.assertTrue(np.isfinite(result["scores"]).all())
            artifact = result["artifact"]
            net = build_model(mid, **artifact["architecture"])
            net.load_state_dict(artifact["state_dict"])
            raw = torch.tensor(self.val.X_raw, dtype=torch.float64)
            x = ((raw-artifact["scaler_mean"])/artifact["scaler_scale"]).float()
            replay = predict(net, x, (artifact["electrical"], artifact["geographic"]), 4, torch.device("cpu"))
            np.testing.assert_allclose(replay.numpy(), result["scores"], atol=1e-5)
            if mid == MODEL_IDS[0]:
                self.assertTrue(set(artifact["cgan"]["condition_snapshot_ids"]) <= set(self.train.snapshot_id))
            else:
                self.assertNotIn("cgan", artifact)
        with self.assertRaisesRegex(ValueError, "Storm leakage"):
            fit_sota(MODEL_IDS[0], self.train, replace(self.val, storm_id=np.full(len(self.val.y), "train")),
                     self.edges, self.coords, self.cfg, 42, 1, "cpu")


if __name__ == "__main__":
    unittest.main()
