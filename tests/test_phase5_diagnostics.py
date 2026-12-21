"""Phase 5A regression tests: independently simulated circuits and no inner-fold leakage."""
import json
from pathlib import Path
import unittest

import numpy as np
from src.classical_baselines import Partition
from src.phase4_features import fidelity_features,rows_of,select_landmarks
from src.phase5_diagnostics import (PROBES, expectation_exact, fidelity_state_exact, exact_features,
    verify_cache, group_folds, fold_features, run_probes, geometry_diagnostics, angle_audit,
    sensitivity_diagnostics, validate_config)

ROOT=Path(__file__).resolve().parents[1]
CFG=validate_config(json.loads((ROOT/"configs/phase5a.diagnostics.json").read_text()))
WEIGHTS=np.random.RandomState(42).standard_normal((2,4,3))


def fixture():
    rng=np.random.default_rng(55)
    x=rng.uniform(-np.pi,np.pi,size=(16,4,4,4)).astype(np.float32)
    y=(x[:,:,0,0]>0).astype(np.uint8)
    # Both classes per storm; repeat data shape and order.
    y[:,0]=0;y[:,1]=1
    return Partition(x.copy(),x,y,np.repeat([f"storm-{i}" for i in range(8)],2),
                     np.array([f"snap-{i}" for i in range(16)]))


class Phase5DiagnosticsTests(unittest.TestCase):
    def test_expectation_independent_tensor_reference(self):
        # Explicit Kronecker matrices and CNOT permutation distinguish wire
        # order and rotation order; no PennyLane or CUDA-Q dependency.
        rng=np.random.default_rng(6);x=rng.uniform(-np.pi,np.pi,size=(8,4))
        def kron(items):
            out=np.array([[1]],dtype=complex)
            for item in items:out=np.kron(out,item)
            return out
        def rz(t):return np.diag([np.exp(-1j*t/2),np.exp(1j*t/2)])
        def ry(t):return np.array([[np.cos(t/2),-np.sin(t/2)],[np.sin(t/2),np.cos(t/2)]])
        def cnot(i,j):
            m=np.zeros((16,16))
            for k in range(16):
                n=k^(1<<(3-j)) if k&(1<<(3-i)) else k
                m[n,k]=1
            return m
        expected=[]
        for row in x:
            psi=kron([np.array([[np.cos(t/2)],[-1j*np.sin(t/2)]]) for t in row]).ravel()
            for layer in range(2):
                psi=kron([rz(c)@ry(b)@rz(a) for a,b,c in WEIGHTS[layer]])@psi
                for i in range(4):psi=cnot(i,(i+layer+1)%4)@psi
            expected.append([np.vdot(psi,kron([np.diag([1,-1]) if j==i else np.eye(2) for j in range(4)])@psi).real for i in range(4)])
        np.testing.assert_allclose(expectation_exact(x,WEIGHTS),expected,atol=1e-12)

    def test_fidelity_and_endpoint_alias(self):
        x=np.random.default_rng(17).uniform(-np.pi,np.pi,size=(12,4))
        s=fidelity_state_exact(x);k=fidelity_features(s,s)
        np.testing.assert_allclose(np.diag(k),1,atol=1e-12);np.testing.assert_allclose(k,k.T)
        self.assertGreater(np.linalg.eigvalsh(k).min(),-1e-10)
        for i in range(4):
            lo=x.copy();hi=x.copy();lo[:,i]=-np.pi;hi[:,i]=np.pi
            np.testing.assert_allclose(expectation_exact(lo,WEIGHTS),expectation_exact(hi,WEIGHTS),atol=1e-12)
        # B's nonlinear pair phase does not have to share the A endpoint alias.
        self.assertGreater(np.max(np.abs(fidelity_features(fidelity_state_exact(lo),s)-fidelity_features(fidelity_state_exact(hi),s))),.01)

    def test_cache_full_parity_and_corruption(self):
        train=fixture();rows=rows_of(train.X_angle);_,l=select_landmarks(train.X_angle,42)
        f=exact_features(rows,WEIGHTS,l,rows.mean(0),rows.std(0))
        f={k:v.reshape(*train.X_angle.shape[:-1],v.shape[1]).astype(np.float32) for k,v in f.items()}
        report=verify_cache(train,f,42,1e-5);self.assertTrue(report["passed"])
        f["a"][0,0,0,0]+=.02
        with self.assertRaisesRegex(RuntimeError,"cache verification failed"):verify_cache(train,f,42,1e-5)

    def test_group_folds_and_fold_local_landmarks(self):
        train=fixture();folds=group_folds(train,CFG)
        self.assertEqual(len(folds),4)
        for a,b in folds:
            self.assertFalse(set(train.storm_id[a])&set(train.storm_id[b]))
            x,v,l=fold_features(train,a,b,WEIGHTS,42)
            self.assertEqual(set(x),set(PROBES))
            self.assertEqual(x["angle_a_b"].shape[-1],v["angle_cos_rbf"].shape[-1])
            pool=set(map(tuple,rows_of(train.X_angle[a])))
            self.assertTrue(all(tuple(row) in pool for row in l))
            self.assertFalse(any(tuple(row) in set(map(tuple,rows_of(train.X_angle[b]))) for row in l))
        m,r,e=run_probes(train,folds,WEIGHTS,CFG,42,threads=1)
        self.assertEqual(len(m),len(PROBES)*4);self.assertEqual(len(r),4*3*4)
        self.assertTrue(all(0<=x["AP"]<=1 for x in m))
        self.assertEqual(len(e),4)

    def test_geometry_and_sensitivity(self):
        train=fixture();x=rows_of(train.X_angle)[:64];_,l=select_landmarks(train.X_angle,42)
        mean,scale=x.mean(0),x.std(0)
        f=exact_features(x,WEIGHTS,l,mean,scale)
        g=geometry_diagnostics(x,f,CFG,42)
        ref=next(a for a in g if a["representation"]=="angle")
        self.assertAlmostEqual(ref["distance_spearman"],1);self.assertAlmostEqual(ref["knn_overlap_fraction"],1)
        sen,alias,rank=sensitivity_diagnostics(x,WEIGHTS,l,mean,scale,CFG)
        self.assertEqual(len(sen),12);self.assertEqual(len(rank),3)
        self.assertTrue(all(a["endpoint_rms_difference_max"]<1e-12 for a in alias if a["representation"]=="a"))
        audit=angle_audit(train,[[-np.pi,np.pi]]*4,["a","b","c","d"])
        self.assertEqual(len(audit),4)

    def test_pennylane_reference_parity(self):
        try:
            import pennylane
            import torch
        except ImportError as exc:self.skipTest(str(exc))
        from src.phase4_features import IdealMaps
        qcfg=json.loads((ROOT/"configs/phase4.quantum.json").read_text())
        q=IdealMaps(qcfg,42,"pennylane")
        x=np.random.default_rng(82).uniform(-np.pi,np.pi,size=(12,4))
        a=np.stack([q.expectation(row) for row in x])
        b=np.stack([q.state(row) for row in x])
        np.testing.assert_allclose(expectation_exact(x,WEIGHTS),a,atol=1e-10)
        np.testing.assert_allclose(fidelity_features(fidelity_state_exact(x),fidelity_state_exact(x)),fidelity_features(b,b),atol=1e-10)

    def test_production_diagnostic_output_integration(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts import run_phase5a_diagnostics as runner
        from scripts.prepare_phase2 import write_json
        from src.phase2_data import sha256_file
        train=fixture();parts={"train":train};rows=rows_of(train.X_angle)
        with TemporaryDirectory() as tmp:
            p=Path(tmp);data=p/"data";data.mkdir();write_json(data/"config.json",{"feature_bounds":[[-np.pi,np.pi]]*4})
            cache=p/"cache";cache.mkdir();manifests={};sources={}
            for seed in CFG["seeds"]:
                rp=p/f"manifest-{seed}.json";write_json(rp,{"seed":seed});manifests[seed]=(rp,{"seed":seed})
                cp=cache/f"s{seed}";cp.mkdir()
                _,l=select_landmarks(train.X_angle,seed);w=np.random.RandomState(seed).standard_normal((2,4,3))
                f=exact_features(rows,w,l,rows.mean(0),rows.std(0))
                f={k:v.reshape(*train.X_angle.shape[:-1],v.shape[1]).astype(np.float32) for k,v in f.items()}
                np.savez_compressed(cp/"features.npz",**f);write_json(cp/"cache_manifest.json",{"seed":seed})
                sources[seed]=({"backend":"fixture","target":"cpu"},f,{"seed":seed,
                    "run_manifest_sha256":sha256_file(rp),"cache_manifest_sha256":sha256_file(cp/"cache_manifest.json"),
                    "features_sha256":sha256_file(cp/"features.npz")})
            args=SimpleNamespace(dataset=data,phase3_runs=p/"p3",phase4_runs=p/"p4",cache_root=cache,output_dir=p/"out",threads=1)
            with patch.object(runner,"clean_commit",return_value={"commit":"fixture","tracked_worktree_dirty":False}), \
                patch.object(runner,"context",return_value=({},None,parts,None,None,{"dataset_id":"fixture"})), \
                patch.object(runner,"verify_gate",return_value=(CFG,{"gate":"fixture"})), \
                patch.object(runner,"phase4_verified",return_value=({"paired_AP_deltas":[]},manifests)), \
                patch.object(runner,"paired_cache",side_effect=lambda *a: sources[a[-1]]):
                result=runner.run(args)
                self.assertEqual(len(result["cache_parity"]),3)
                self.assertFalse(result["new_outer_validation_predictions"])
                self.assertTrue((args.output_dir/"run_manifest.json").exists())
                self.assertEqual(len(result["grouped_probe_summary"]),len(PROBES))
                manifest=runner.read_json(args.output_dir/"run_manifest.json")
                self.assertEqual(manifest["file_sha256"],runner.inventory(args.output_dir,"run_manifest.json"))
                with self.assertRaisesRegex(FileExistsError,"Refusing to overwrite"):runner.run(args)
