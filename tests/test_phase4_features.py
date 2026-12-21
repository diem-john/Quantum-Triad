"""Phase 4 data contracts, exact ideal kernel features and control parity."""
import json
from pathlib import Path
import numpy as np
import unittest
from src.phase4_features import (MODELS, fidelity_features, select_landmarks, train_rbf_scaler,
                                 rbf_features, model_input, extract_partition, validate_config)
ROOT=Path(__file__).resolve().parents[1]
CFG=validate_config(json.loads((ROOT/"configs/phase4.quantum.json").read_text()))


class Phase4FeatureTests(unittest.TestCase):
    def test_training_only_landmarks_and_rbf_scaler(self):
        rng=np.random.default_rng(1); tr=rng.normal(size=(3,4,4,4)); va=rng.normal(size=(2,4,4,4))+100
        i,l=select_landmarks(tr,42); np.testing.assert_array_equal(l,tr.reshape(-1,4)[i]);assert len(np.unique(l,axis=0))==8
        a,b=select_landmarks(tr,42);np.testing.assert_array_equal(a,i);np.testing.assert_array_equal(b,l)
        scaler=train_rbf_scaler(tr); np.testing.assert_allclose(scaler.mean_,tr.reshape(-1,4).mean(0));assert not np.allclose(scaler.mean_,va.reshape(-1,4).mean(0))
        k=rbf_features(l,l,scaler.mean_,scaler.scale_);np.testing.assert_allclose(np.diag(k),1);np.testing.assert_allclose(k,k.T)
        with self.assertRaises(ValueError): select_landmarks(tr[...,:3],42)


    def test_fidelity_overlap_phase_psd_and_invalid_state(self):
        rng=np.random.default_rng(2);s=rng.normal(size=(8,16))+1j*rng.normal(size=(8,16));s/=np.linalg.norm(s,axis=1,keepdims=True)
        k=fidelity_features(s,s);np.testing.assert_allclose(k,k.T);np.testing.assert_allclose(np.diag(k),1);assert np.linalg.eigvalsh(k).min()>-1e-10
        np.testing.assert_allclose(k,fidelity_features(s*np.exp(1j),s));
        with self.assertRaises(ValueError): fidelity_features(s*2,s)


    def test_unique_exact_rows_and_same_fusion_capacity(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(2,4,4,4));x[1]=x[0];_,l=select_landmarks(x,42)
        class FakeMaps:
            def __init__(self): self.calls=0
            def expectation(self,row): self.calls+=1;return np.tanh(row)
            def state(self,row):
                s=np.exp(1j*np.arange(16)*row[0]);return s/4
        maps=FakeMaps();state=np.stack([maps.state(r) for r in l]);f,t=extract_partition(x,maps,l,state,train_rbf_scaler(x))
        assert maps.calls==t["unique_rows"]==16 and t["rows"]==32
        for k,a in f.items(): np.testing.assert_array_equal(a[0],a[1]);assert a.dtype==np.float32
        for name in MODELS: assert model_input(name,x,f,CFG)[0].shape[:3]==x.shape[:3]
        assert model_input("qstgnn_ab",x,f,CFG)[1]==model_input("stgnn_angle_rbf",x,f,CFG)[1]


    def test_pennylane_full_four_feature_circuit_and_exact_overlap(self):
        try:
            import pennylane, torch_geometric
        except ImportError as exc:
            self.skipTest(str(exc))
        from src.phase4_features import IdealMaps,check_parity
        x=np.random.default_rng(5).uniform(-np.pi,np.pi,size=(2,4,4,4));_,l=select_landmarks(x,42)
        maps=IdealMaps(CFG,42,"pennylane")
        report=check_parity(maps,x,l,CFG,42);assert report["passed"]
        f,t=extract_partition(x,maps,l,np.stack([maps.state(r) for r in l]),train_rbf_scaler(x))
        np.testing.assert_allclose(f["a"][0,0,0],maps.expectation(x[0,0,0]),atol=1e-6)
        np.testing.assert_allclose(f["b"][0,0,0],[maps.b.evaluate(x[0,0,0],r) for r in l],atol=1e-6)

    def test_cache_hash_and_snapshot_alignment(self):
        from tempfile import TemporaryDirectory
        from src.classical_baselines import Partition
        from scripts.run_phase4_quantum import read_cache,inventory
        from scripts.prepare_phase2 import write_json
        rng=np.random.default_rng(71);parts={}
        for name,n in (("train",3),("validation",2)):
            x=rng.normal(size=(n,4,4,4));parts[name]=Partition(x,x,(x[:,:,-1,0]>0).astype(int),np.array([name]*n),np.array([f"{name}:{i}" for i in range(n)]))
        seed=42;tr=parts["train"].X_angle;ids,l=select_landmarks(tr,seed);sc=train_rbf_scaler(tr)
        a={"landmark_indices":ids,"landmarks":l,"weights":np.random.RandomState(seed).standard_normal((2,4,3)),"rbf_mean":sc.mean_,"rbf_scale":sc.scale_}
        for name,part in parts.items():
            a[name+"_snapshot_id"]=part.snapshot_id
            for k,w in (("a",4),("b",8),("rbf",8)):a[f"{name}_{k}"]=np.zeros((*part.X_angle.shape[:-1],w),dtype=np.float32)
        identity={"dataset_id":"fixture"}
        with TemporaryDirectory() as tmp:
            p=Path(tmp);np.savez_compressed(p/"features.npz",**a)
            m={"phase":4,"stage":"ideal_feature_cache","identity":identity,"seed":seed,"noise":"none","shots":None,"feature_partitions":["train","validation"],"landmarks_train_only":True,"parity":{"passed":True},"backend":"pennylane","landmark_indices":ids.tolist(),"file_sha256":inventory(p,"cache_manifest.json")}
            write_json(p/"cache_manifest.json",m);read_cache(p,identity,parts,CFG,seed)
            a["validation_snapshot_id"]=a["validation_snapshot_id"][::-1];np.savez_compressed(p/"features.npz",**a)
            with self.assertRaisesRegex(ValueError,"checksum"): read_cache(p,identity,parts,CFG,seed)
            m["file_sha256"]=inventory(p,"cache_manifest.json");write_json(p/"cache_manifest.json",m)
            with self.assertRaisesRegex(ValueError,"snapshot order"):read_cache(p,identity,parts,CFG,seed)
