"""Leakage, mask exact reference, equal-budget TPE and graph/aggregation tests."""
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
from src.classical_baselines import Partition
from src.phase5_diagnostics import group_folds
from src.phase5d_optimization import (MODELS,MASKS,SEEDS,DEFAULT,EXPECTED,ALL,
    validate_config,screen_masks,regimes,impute,feature_pair,sliced,graph_config,
    tune_trials,winner,variants,rank_key,check_feature_meta)
from scripts.run_phase5d import check_mask_report,check_trials
from scripts.summarize_phase5d import aggregate,comparison_specs,METRICS,POLICIES

ROOT=Path(__file__).resolve().parents[1]
HAS_OPTUNA=importlib.util.find_spec("optuna") is not None
HAS_PL=importlib.util.find_spec("pennylane") is not None
HAS_GRAPH=all(importlib.util.find_spec(p) is not None for p in ("torch","torch_geometric"))


def fixture(seed=11,n=32):
    rng=np.random.default_rng(seed);x=rng.uniform(-2.7,2.7,size=(n,4,4,4)).astype(np.float32)
    y=(x[:,:,-1,0]+.5*x[:,:,-1,1]>0).astype(np.uint8)
    return Partition(x,x.copy(),y,np.array([f"storm{i//2}" for i in range(n)]),np.array([f"s{i}" for i in range(n)]))


class Phase5D(unittest.TestCase):
    def test_frozen_protocol(self):
        self.assertEqual(validate_config(json.loads((ROOT/"configs/phase5d.optimization.json").read_text())),EXPECTED)
        self.assertEqual(len(MASKS),11)
        self.assertEqual(regimes(ALL),{"all":[1,1,1,1]})
        self.assertEqual(len(regimes((1,1,0,0))),2)
        with self.assertRaises(ValueError):validate_config({**EXPECTED,"trials":20})

    def test_exact_and_cgwo_audit(self):
        tr=fixture();folds=group_folds(tr,EXPECTED);report=screen_masks(tr,folds,1)
        check_mask_report(report,tr,folds)
        self.assertEqual(len(report["exact"]),11)
        self.assertEqual(report["selected_mask"],min(report["exact"],key=rank_key)["mask"])
        for r in report["cgwo"]:
            self.assertEqual(len(r["trace"]),250)
            self.assertGreaterEqual(r["AP_gap_to_exact"],-1e-12)
            self.assertLessEqual(r["unique_mask_evaluations"],11)
        report["selected_mask"]=[0,0,0,0]
        with self.assertRaises(ValueError):check_mask_report(report,tr,folds)

    def test_preprocessing_training_only_and_features(self):
        p=fixture();a,b=group_folds(p,EXPECTED)[0];tr,va=sliced(p,a),sliced(p,b)
        mask=(1,0,1,0);t,v,mean=impute(tr,va,mask)
        changed=Partition(va.X_raw,va.X_angle*.1,va.y,va.storm_id,va.snapshot_id)
        tt,vv,mm=impute(tr,changed,mask)
        np.testing.assert_array_equal(t,tt);np.testing.assert_array_equal(mean,mm)
        np.testing.assert_allclose(t[...,1],mean[1],atol=1e-7);np.testing.assert_allclose(v[...,3],mean[3],atol=1e-7)
        for m,w in zip(MODELS,(8,8,4,32)):
            x,z,meta=feature_pair(m,tr,va,mask,42,1)
            xx,zz,meta2=feature_pair(m,tr,changed,mask,42,1)
            np.testing.assert_array_equal(x,xx)
            self.assertEqual(x.shape[-1],w);self.assertEqual(z.shape[-1],w)
            check_feature_meta(meta,m,tr,va,mask,42,require_parity=False)
            bad={**meta,"fit_mean":[100.]*4}
            with self.assertRaises(ValueError):check_feature_meta(bad,m,tr,va,mask,42,require_parity=False)
            if m=="stgnn_rbf32":
                self.assertEqual(meta["landmark_fit_row_indices"],meta2["landmark_fit_row_indices"])
                self.assertEqual(meta["rbf_mean"],meta2["rbf_mean"])
                self.assertEqual(len(meta["landmark_fit_row_indices"]),32)
            elif m=="qstgnn_angle_a":
                np.testing.assert_array_equal(x[...,:4],t)
        with self.assertRaises(ValueError):feature_pair(MODELS[0],tr,tr,mask,42,1)

    @unittest.skipUnless(HAS_PL,"PennyLane not installed")
    def test_masked_a_parity(self):
        p=fixture();a,b=group_folds(p,EXPECTED)[0]
        _,_,meta=feature_pair(MODELS[0],sliced(p,a),sliced(p,b),(1,0,1,0),42,1,True)
        self.assertTrue(meta["parity"]["passed"])

    def test_trial_ledger_rejects_tampering(self):
        ledger=[{"trial":i,"params":dict(DEFAULT),"status":"ok","error":None,
                 "folds":[{"fold":j,"AP":.5+i*.01} for j in range(4)],"mean_AP":.5+i*.01}
                for i in range(12)]
        self.assertEqual(check_trials(ledger)["trial"],11)
        ledger[-1]["mean_AP"]=.99
        with self.assertRaises(ValueError):check_trials(ledger)

    @unittest.skipUnless(HAS_OPTUNA,"Optuna not installed")
    def test_tpe_equal_budget_and_failure_ledger(self):
        def eval(p):
            score=.6+.1*(p["conv_out"]==16)-.03*p["dropout"]
            return [{"fold":i,"AP":score-.01*i} for i in range(4)]
        a=tune_trials(eval);b=tune_trials(eval)
        self.assertEqual(len(a),12);self.assertEqual(a[0]["params"],DEFAULT)
        self.assertEqual([r["params"] for r in a],[r["params"] for r in b])
        self.assertEqual(check_trials(a),winner(a))
        c=tune_trials(lambda p:[{"fold":i,"AP":None if i==2 else .5} for i in range(4)],2)
        self.assertTrue(all(r["status"]=="failed" and len(r["folds"])==4 for r in c))
        with self.assertRaises(ValueError):check_trials(c)

    @unittest.skipUnless(HAS_GRAPH,"PyTorch/PyG not installed")
    def test_actual_four_graph_representations(self):
        from src.phase3_graph import fit_graph_representation
        p=fixture();a,b=group_folds(p,EXPECTED)[0];tr,va=sliced(p,a),sliced(p,b)
        base=json.loads((ROOT/"configs/phase3.baselines.json").read_text());cfg=graph_config(base,DEFAULT)
        cfg["stgnn"].update(epochs=1,patience=1,batch_size=8,conv_out=4,gat_heads=1,lstm_hidden=4)
        edges=np.array([[0,1,1,2,2,3],[1,0,2,1,3,2]],dtype=np.int64)
        counts=[]
        for m in MODELS:
            x,z,_=feature_pair(m,tr,va,(1,0,1,0),42,1)
            fit=fit_graph_representation(m,tr,va,x,z,edges,cfg,42,1,"cpu")
            self.assertEqual(fit["scores"].shape,va.y.shape)
            self.assertTrue(np.isfinite(fit["scores"]).all());counts.append(fit["graph_runtime"]["parameter_count"])
        self.assertEqual(counts[0],counts[1])

    def test_aggregation_and_distinct_regimes(self):
        for mask in (ALL,(1,1,0,0)):
            r=regimes(mask);choice={"regimes":r,"winners":{m:{k:{"params":DEFAULT} for k in r} for m in MODELS}}
            cases=variants(choice)
            self.assertEqual(len(cases),8*len(r))
            rows=[]
            for name,c in cases.items():
                for seed in SEEDS:
                    for policy in POLICIES:
                        rows.append({"model":name,"seed":seed,"policy":policy,"architecture":c["model"],
                            "regime":c["regime"],"kind":c["kind"],"input_channels":8,
                            **{k:1000 if k=="parameter_count" else .5 for k in METRICS},"feature_seconds":.05})
            df,s,p,ps=aggregate(rows,choice)
            self.assertEqual(len(df),len(cases)*6);self.assertEqual(len(s),len(cases)*2)
            self.assertEqual(len(ps),len(comparison_specs(choice))*2)
            self.assertTrue(all(x["delta_AveragePrecision_mean"]==0 for x in ps))

if __name__=="__main__":unittest.main()
