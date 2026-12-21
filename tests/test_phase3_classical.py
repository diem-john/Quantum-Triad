"""Phase 3 CPU and experiment-protocol tests (synthetic fixtures only)."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.prepare_phase2 import build
from scripts.run_phase3_classical import run
from scripts.summarize_phase3 import aggregate
from src.classical_baselines import (TABULAR_MODELS, choose_validation_threshold,
                                    evaluate_scores, features, fit_tabular,
                                    persistence_score, read_approved_training_data)
from src.phase2_data import load_config

ROOT = Path(__file__).resolve().parents[1]


def fixture_history(path):
    rows = []
    for i in range(8):
        for t in range(12):
            stamp = pd.Timestamp("2018-08-01")+pd.Timedelta(days=i*3, hours=t*3)
            rows.append({"Date":stamp.strftime("%d/%m/%Y %H:%M"),"seq_id":f"fixture-{i}",
                         "lat":23.48,"lng":120.12+.025*t,"wind":20 if t%2==0 else 110})
    pd.DataFrame(rows).to_csv(path,index=False)


class Phase3ClassicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        history = cls.root/"history.csv"
        fixture_history(history)
        cls.dataset = cls.root/"candidate"
        with patch("scripts.prepare_phase2.git_metadata",return_value={"commit":"fixture","tracked_worktree_dirty":False}):
            manifest = build(history,ROOT/"data/raw/typhoon_danas.csv",ROOT/"configs/phase2.dataset.json",cls.dataset)
        assert manifest["candidate_checks_passed"]
        record = {k:manifest[k] for k in ("dataset_id","source_sha256","source_config_sha256","risk_threshold",
                  "historical_shape","danas_shape","lookback_steps","cadence_hours","forecast_horizon_hours","partition_counts")}
        record.update({"gate":3,"status":"approved",
            "partition_manifest_sha256":manifest["files_sha256"]["partition_manifest.json"],
            "historical_npz_sha256":manifest["files_sha256"]["historical.npz"]})
        cls.approval = cls.root/"fixture_approval.json"
        cls.approval.write_text(json.dumps(record))
        cls.config = json.loads((ROOT/"configs/phase3.baselines.json").read_text())
        cls.config["random_forest"]["n_estimators"] = 5
        cls.config["hist_gradient_boosting"]["max_iter"] = 5
        cls.config_path = cls.root/"fixture_baselines.json"
        cls.config_path.write_text(json.dumps(cls.config))
        cls.parts,cls.edges,cls.bus,cls.manifest,cls.physics = read_approved_training_data(cls.dataset,cls.approval)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_gate_and_split_isolation(self):
        self.assertEqual(set(self.parts),{"train","validation"})
        self.assertFalse(set(self.parts["train"].storm_id)&set(self.parts["validation"].storm_id))
        with np.load(self.dataset/"historical.npz",allow_pickle=False) as z:
            held = set(z["snapshot_id"][np.isin(z["partition"],["calibration","test"])])
        self.assertFalse(held & set(self.parts["train"].snapshot_id))
        self.assertFalse(held & set(self.parts["validation"].snapshot_id))
        bad = self.root/"wrong.json"
        approval = json.loads(self.approval.read_text())
        approval["dataset_id"]="wrong"
        bad.write_text(json.dumps(approval))
        with self.assertRaisesRegex(ValueError,"approved dataset"):
            read_approved_training_data(self.dataset,bad)
        approval["status"]="pending"
        bad.write_text(json.dumps(approval))
        with self.assertRaisesRegex(ValueError,"approval required"):
            read_approved_training_data(self.dataset,bad)

    def test_feature_inputs_only_use_explicit_representation(self):
        val=self.parts["validation"]
        np.testing.assert_array_equal(features(val,"rbf_svc_angle"),val.X_angle.reshape(-1,16))
        np.testing.assert_array_equal(features(val,"logistic_raw"),val.X_raw.reshape(-1,16))
        np.testing.assert_array_equal(features(val,"coastal_logistic").ravel(), val.X_raw[:,:,-1,3].ravel())
        # Neither labels nor event identities are used as model features.
        fake=replace(val,y=1-val.y,storm_id=np.full_like(val.storm_id,"unrelated"))
        np.testing.assert_array_equal(features(fake,"logistic_raw"),features(val,"logistic_raw"))

    def test_threshold_search_matches_brute_force_with_ties(self):
        y=np.array([0,0,1,0,1,1,0,1])
        s=np.array([.1,.2,.2,.4,.5,.5,.9,.9])
        t=choose_validation_threshold(y,s)
        scores=[]
        for v in np.unique(s):
            m=evaluate_scores(y,s,float(v),"probability")
            scores.append((m["F2"],m["Pre"],float(v)))
        self.assertEqual(t,max(scores)[2])
        self.assertEqual(choose_validation_threshold(y,np.ones_like(s)*.2),.2)

    def test_metrics_safe_and_score_semantics(self):
        m=evaluate_scores([0,0,1,1],[.1,.7,.8,.3],.5,"probability")
        for k in ("TP","TN","FP","FN"):
            self.assertEqual(m[k],1)
        self.assertAlmostEqual(m["F1"],.5)
        self.assertAlmostEqual(m["BalancedAcc"],.5)
        self.assertIsNotNone(m["Brier"])
        self.assertIsNone(evaluate_scores([0,1],[-1,2],0,"decision_function")["Brier"])
        self.assertIsNone(evaluate_scores([0,0],[.1,.3],.5,"probability")["AUROC"])
        with self.assertRaises(ValueError):
            evaluate_scores([0,1],[-1,2],.5,"probability")

    def test_train_only_scaler_and_persistence(self):
        tr,va=self.parts["train"],self.parts["validation"]
        a=fit_tabular("logistic_raw",tr,replace(va,X_raw=va.X_raw+500),
                      self.config,self.physics,42,1)
        np.testing.assert_allclose(a["artifact"].named_steps["standardscaler"].mean_,
                                   tr.X_raw.reshape(-1,16).mean(axis=0,dtype=np.float64))
        p=persistence_score(va.X_raw,self.physics)
        self.assertEqual(p.shape,va.y.shape)
        self.assertTrue(np.isfinite(p).all())

    def test_end_to_end_tabular_validation_only(self):
        dest=self.root/"run-tabular"
        with patch("scripts.run_phase3_classical.git_metadata",return_value={"commit":"fixture","tracked_worktree_dirty":False}):
            summary=run(self.dataset,dest,TABULAR_MODELS,42,"cpu",1,config_path=self.config_path,approval_path=self.approval)
        self.assertEqual(summary["model_prediction_partitions"],["validation"])
        self.assertFalse(summary["heldout_model_predictions_generated"])
        self.assertEqual(len(summary["results"]),len(TABULAR_MODELS))
        valid=set(self.parts["validation"].snapshot_id)
        for model in TABULAR_MODELS:
            frame=pd.read_csv(dest/"models"/model/"validation_predictions.csv")
            self.assertEqual(set(frame.snapshot_id),valid)
            self.assertEqual(set(frame.partition),{"validation"})
            self.assertEqual(len(frame),self.parts["validation"].y.size)
        self.assertEqual(len(pd.read_csv(dest/"validation_metrics.csv")),2*len(TABULAR_MODELS))
        aggregated=aggregate(self.root,self.root/"summary",approval_path=self.approval,config_path=self.config_path)
        self.assertEqual(aggregated["observed_model_seed_runs"],len(TABULAR_MODELS))
        self.assertFalse(aggregated["all_expected_model_seeds_complete"])
        self.assertTrue(all(m["n_seeds"]==1 and m["AveragePrecision_std"] is None
                            for m in aggregated["validation_summary"]))
        with (dest/"validation_metrics.csv").open("a") as f:
            f.write("tamper\n")
        with self.assertRaisesRegex(ValueError,"checksum mismatch"):
            aggregate(self.root,self.root/"bad-summary",approval_path=self.approval,config_path=self.config_path)
        with self.assertRaises(FileExistsError):
            run(self.dataset,dest,TABULAR_MODELS,42,"cpu",1,config_path=self.config_path,approval_path=self.approval)


if __name__=="__main__":
    unittest.main()
