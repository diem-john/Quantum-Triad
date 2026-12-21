"""Matched-feature, parity, prediction and tiny graph regressions for Gate 5C."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.classical_baselines import Partition,score_outputs
from src.phase5c_features import (A,B,ZERO,MODELS,SEEDS,PAIRS,WIDTHS,
    build_arrays,cache_contract,landmark_bank,model_input,parity_checks,
    validate_config,verify_shortlist,width)
from scripts.run_phase5c_graph import verify_parity
from scripts.summarize_phase5c import checked_predictions,summarize
from scripts.prepare_phase2 import write_json
from scripts.run_phase4_quantum import inventory
from src.phase2_data import sha256_file
from src.phase5b_screen import b_state,product_kernel
from src.phase4_features import fidelity_features,rows_of

ROOT=Path(__file__).resolve().parents[1]
HAS_PL=importlib.util.find_spec("pennylane") is not None
HAS_GRAPH=all(importlib.util.find_spec(p) is not None for p in ("torch","torch_geometric"))


def part(seed,n,name):
    rng=np.random.default_rng(seed)
    x=rng.uniform(-2.8,2.8,size=(n,4,4,4)).astype(np.float32)
    y=(x[:,:,-1,0]>0).astype(np.uint8)
    return Partition(x,x.copy(),y,np.array([name+str(i//2) for i in range(n)]),
        np.array([name+":"+str(i) for i in range(n)]))


def fixture():
    return {"train":part(7,8,"train"),"validation":part(8,4,"val")}


def config():
    return validate_config(json.loads((ROOT/"configs/phase5c.graph.json").read_text()))


class Phase5C(unittest.TestCase):
    def test_fixed_protocol_and_selection(self):
        cfg=config();self.assertEqual(len(MODELS)*len(SEEDS),39)
        self.assertEqual(width("qstgnn_angle_ab32"),40)
        self.assertEqual(width("qstgnn_angle_ab32"),width("stgnn_angle_sine_rbf32"))
        wrong={**cfg,"risk_threshold":.40}
        with self.assertRaises(ValueError):validate_config(wrong)
        shortlist={"a_quantum_interaction":A,"a_control":cfg["candidates"]["sine"],
            "b_quantum":B,"b_quantum_interaction":B,"b_control":cfg["candidates"]["rbf16"]}
        verify_shortlist(shortlist)
        with self.assertRaises(ValueError):verify_shortlist({**shortlist,"b_quantum":ZERO})

    def test_train_only_bank_shared_and_feature_order(self):
        parts=fixture();a,_=build_arrays(parts,1)
        changed={**parts,"validation":part(33,4,"val")}
        b,_=build_arrays(changed,1)
        np.testing.assert_array_equal(a["landmark_indices"],b["landmark_indices"])
        np.testing.assert_array_equal(a["landmarks"],rows_of(parts["train"].X_angle)[a["landmark_indices"]])
        self.assertEqual(len(set(a["landmark_indices"])),32)
        np.testing.assert_array_equal(a["rbf_mean"],b["rbf_mean"])
        for k in a:
            if k.startswith("train_"):np.testing.assert_array_equal(a[k],b[k])
        self.assertTrue(np.any(a["train_a_42"] != a["train_a_43"]))
        for name,p in parts.items():
            for seed in SEEDS:
                for model in MODELS:
                    x=model_input(model,p,a,name,seed)
                    self.assertEqual(x.shape,(*p.X_angle.shape[:-1],width(model)))
                    if MODELS[model][0]=="angle":np.testing.assert_array_equal(x[...,:4],p.X_angle)
            np.testing.assert_array_equal(model_input("stgnn_rbf16",p,a,name,42),a[name+"_rbf32"][...,:16])
            np.testing.assert_array_equal(model_input("qstgnn_angle_ab32",p,a,name,42)[...,8:],a[name+"_b32"])
        rows=rows_of(parts["validation"].X_angle)
        np.testing.assert_allclose(fidelity_features(b_state(rows,ZERO),b_state(a["landmarks"],ZERO)),
            product_kernel(rows,a["landmarks"],ZERO["span"]),atol=1e-12)
        with self.assertRaises(ValueError):build_arrays({**parts,"test":parts["validation"]},1)

    def test_cache_reconstruction_and_tamper(self):
        p=fixture();a,_=build_arrays(p,1)
        self.assertLessEqual(max(cache_contract(a,p,1).values()),1e-6)
        bad={**a,"train_b32":a["train_b32"].copy()};bad["train_b32"][0,0,0,0]+=.01
        with self.assertRaisesRegex(ValueError,"numeric mismatch"):cache_contract(bad,p,1)
        bad={**a,"landmark_indices":a["landmark_indices"][::-1]}
        with self.assertRaisesRegex(ValueError,"order/weights"):cache_contract(bad,p,1)
        bad={**a,"validation_snapshot_id":a["validation_snapshot_id"][::-1]}
        with self.assertRaisesRegex(ValueError,"order/weights"):cache_contract(bad,p,1)

    @unittest.skipUnless(HAS_PL,"PennyLane not installed")
    def test_final_bank_independent_pennylane_parity(self):
        p=fixture();a,_=build_arrays(p,1)
        reports=parity_checks(p["train"],a,"pennylane",None)
        verify_parity(reports,"pennylane",None,p["train"],a)
        self.assertEqual(len(reports),5)
        with self.assertRaises(ValueError):verify_parity(reports[:-1],"pennylane",None,p["train"],a)
        reports[0]["backend_vs_analytic_max_abs_error"]=.1
        with self.assertRaises(ValueError):verify_parity(reports,"pennylane",None,p["train"],a)

    def test_prediction_alignment_and_metrics(self):
        v=fixture()["validation"];bus=np.arange(1,5)
        fitted={"scores":np.random.default_rng(3).uniform(size=v.y.shape),"default_threshold":.5,
                "score_kind":"probability","fit_seconds":1.0,"validation_inference_seconds":.01,"balance_policy":"fixture"}
        r,pred,storm=score_outputs("stgnn_angle",fitted,v,bus)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);pred.to_csv(path/"validation_predictions.csv",index=False)
            self.assertEqual(checked_predictions(path,r,v,bus),storm)
            pred.iloc[::-1].to_csv(path/"validation_predictions.csv",index=False)
            with self.assertRaises(AssertionError):checked_predictions(path,r,v,bus)

    def test_full_summary_and_missing_seed(self):
        parts=fixture();v=parts["validation"];bus=np.arange(1,5);cfg=config()
        base=json.loads((ROOT/"configs/phase3.baselines.json").read_text())
        identity={"dataset_id":"fixture"};git={"commit":"fixture","tracked_worktree_dirty":False}
        cache={"git":git,"file_sha256":{"features.npz":"fixture"},"parity_backend":"pennylane","parity_target":None,
               "feature_engine":"independent_exact_numpy","feature_seconds":1.0,"feature_timing":{},"parity_seconds":.1}
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);cache_dir=tmp/"cache";cache_dir.mkdir()
            write_json(cache_dir/"cache_manifest.json",cache);digest=sha256_file(cache_dir/"cache_manifest.json")
            runs=tmp/"runs"
            for seed in SEEDS:
                folder=runs/f"s{seed}";folder.mkdir(parents=True)
                write_json(folder/"cache_manifest.json",cache);write_json(folder/"phase5c_config.json",cfg)
                write_json(folder/"baseline_config.json",base);results=[]
                for j,model in enumerate(MODELS):
                    f=folder/"models"/model;f.mkdir(parents=True)
                    fit={"scores":np.random.default_rng(seed+j).uniform(size=v.y.shape),"default_threshold":.5,
                         "score_kind":"probability","fit_seconds":1.,"validation_inference_seconds":.1,"balance_policy":"fixture"}
                    r,pred,_=score_outputs(model,fit,v,bus)
                    r.update(seed=seed,dataset_id="fixture",partition="validation",input_channels=width(model),
                        components=list(MODELS[model]),graph_runtime={"device":"cpu","torch_version":"fixture",
                        "torch_cuda_build":None,"gpu_name":None,"parameter_count":1000+width(model)})
                    write_json(f/"validation_metrics.json",r);pred.to_csv(f/"validation_predictions.csv",index=False)
                    (f/"model.pt").write_bytes(b"fixture-not-a-real-checkpoint")
                    results.append(r)
                write_json(folder/"run_manifest.json",{"phase":"5C","status":"validation_only_not_final_evaluation",
                    "identity":identity,"git":git,"models":list(MODELS),"seed":seed,"cache_manifest_sha256":digest,
                    "cache_features_sha256":"fixture","model_fit_partitions":["train"],"model_selection_partitions":["validation"],
                    "model_prediction_partitions":["validation"],"heldout_model_predictions_generated":False,"noise":"none","shots":None,
                    "requested_device":"cpu","cuda_visible_devices":"","results":results,"failures":[],"complete":True,
                    "elapsed_seconds":13.,"file_sha256":inventory(folder,"run_manifest.json")})
            with patch("scripts.summarize_phase5c.context",return_value=(cfg,base,parts,None,bus,identity)), \
                 patch("scripts.summarize_phase5c.read_cache",return_value=(cache,{},{})):
                s=summarize(None,cache_dir,runs,tmp/"summary",True)
                self.assertEqual(s["observed_model_seed_runs"],39)
                self.assertEqual(len(s["paired_deltas"]),2*len(PAIRS))
                self.assertTrue(s["all_expected_model_seeds_complete"])
                (runs/"s44").rename(tmp/"removed")
                with self.assertRaisesRegex(ValueError,"Missing model/seed"):summarize(None,cache_dir,runs,tmp/"incomplete",True)

    @unittest.skipUnless(HAS_GRAPH,"PyTorch/PyG not installed")
    def test_all_real_graph_widths_training_and_reload(self):
        import torch
        from src.phase3_graph import fit_graph_representation
        from src.stgnn import SpatiotemporalGNN
        p=fixture();a,_=build_arrays(p,1)
        cfg=json.loads((ROOT/"configs/phase3.baselines.json").read_text())
        cfg["stgnn"].update(epochs=1,patience=1,batch_size=4,conv_out=4,gat_heads=1,lstm_hidden=4,dropout=0.)
        edges=np.array([[0,1,1,2,2,3],[1,0,2,1,3,2]],dtype=np.int64)
        counts={}
        for model in MODELS:
            tr=model_input(model,p["train"],a,"train",42)
            va=model_input(model,p["validation"],a,"validation",42)
            fit=fit_graph_representation(model,p["train"],p["validation"],tr,va,edges,cfg,42,1,"cpu")
            artifact=fit["artifact"];net=SpatiotemporalGNN(**artifact["architecture"])
            net.load_state_dict(artifact["state_dict"]);net.eval()
            inp=(va-artifact["scaler_mean"].numpy())/artifact["scaler_scale"].numpy()
            with torch.no_grad():
                scores=net(torch.tensor(inp.transpose(0,1,3,2).copy(),dtype=torch.float32),torch.tensor(edges))
            np.testing.assert_allclose(scores.numpy(),fit["scores"],atol=1e-6)
            count=fit["graph_runtime"]["parameter_count"]
            self.assertEqual(count,counts.setdefault(width(model),count))


if __name__=="__main__":unittest.main()
