"""Fixed budgets, exact circuit references, fold-only landmarks and screen integration."""
import json
from pathlib import Path
import unittest
import numpy as np

from src.classical_baselines import Partition
from src.phase4_features import fidelity_features,rows_of
from src.phase5_diagnostics import group_folds,expectation_exact
from src.phase5b_screen import (validate_config,initial_grid,ranked,refinements,shortlist,normalized_angles,
    a_exact,b_state,product_kernel,classical_a,select_banks,run_screen)
ROOT=Path(__file__).resolve().parents[1]
CFG=validate_config(json.loads((ROOT/"configs/phase5b.screen.json").read_text()))
DIAG=json.loads((ROOT/"configs/phase5a.diagnostics.json").read_text())
GRID=initial_grid(CFG)


def fixture():
    rng=np.random.default_rng(91);x=rng.uniform(-np.pi,np.pi,size=(16,4,4,4)).astype(np.float32)
    y=(x[:,:,0,0]>0).astype(np.uint8);y[:,0]=0;y[:,1]=1
    return Partition(x.copy(),x,y,np.repeat([f"storm-{i}" for i in range(8)],2),np.array([f"snap-{i}" for i in range(16)]))


class Phase5BTests(unittest.TestCase):
    def test_fixed_grid_and_matched_refinement(self):
        from collections import Counter
        self.assertEqual(len(GRID),62)
        self.assertEqual(Counter(c["family"] for c in GRID),{"baseline":2,"a_quantum":14,"a_control":14,"b_quantum":16,"b_control":16})
        rows=[{"candidate_id":c["id"],"seed":s,"fold":f,"AP":.5,"AUROC":.6,"status":"ok"} for c in GRID for s in CFG["seeds"] for f in range(4)]
        ranking=ranked(GRID,rows,CFG)
        extra=refinements(ranking,CFG)
        self.assertEqual(Counter(c["family"] for c in extra),{"b_quantum":4,"b_control":4})
        self.assertEqual(len({c["id"] for c in GRID+extra}),70)
        with self.assertRaisesRegex(RuntimeError,"Incomplete"):ranked(GRID,rows[:-1],CFG)
        rows[0]["status"]="failed";rows[0]["AP"]=None
        self.assertFalse(next(r for r in ranked(GRID,rows,CFG) if r["id"]==rows[0]["candidate_id"])["eligible"])

    def test_angle_and_exact_circuit_controls(self):
        x=np.random.default_rng(1).uniform(-np.pi,np.pi,size=(12,4))
        for span in CFG["spans"]:
            t,_=normalized_angles(np.array([[-np.pi]*4,[np.pi]*4]),span)
            np.testing.assert_allclose(t[0],0);np.testing.assert_allclose(t[1],np.pi if span=="full" else np.pi/2)
            c=next(c for c in GRID if c["family"]=="a_quantum" and c["span"]==span and c["depth"]==0)
            cl=next(c for c in GRID if c["family"]=="a_control" and c["span"]==span and c["kind"]=="cos")
            np.testing.assert_allclose(a_exact(x,c,42),classical_a(x,cl,42))
            z=next(c for c in GRID if c["family"]=="b_quantum" and c["span"]==span and c["coupling"]==0)
            psi=b_state(x,z)
            np.testing.assert_allclose(fidelity_features(psi,psi),product_kernel(x,x,span),atol=1e-12)
        c=next(c for c in GRID if c["id"]=="aq_full_rx_d2")
        np.testing.assert_allclose(a_exact(x,c,42),expectation_exact(normalized_angles(x,"full")[0],
                    np.random.RandomState(42).standard_normal((2,4,3))),atol=1e-12)
        for c in GRID:
            if c["family"]=="a_quantum":
                a=a_exact(x,c,43);self.assertEqual(a.shape,(12,4));self.assertTrue(np.all(np.abs(a)<=1))
            if c["family"]=="b_quantum":
                s=b_state(x,c);np.testing.assert_allclose(np.linalg.norm(s,axis=1),1,atol=1e-12)

    def test_fold_banks_are_nested_actual_training_rows(self):
        t=fixture();r=rows_of(t.X_angle);idx=np.arange(len(r)).reshape(t.X_angle.shape[:-1])
        for a,b in group_folds(t,DIAG):
            tr,te=idx[a].ravel(),idx[b].ravel()
            bank,scaler=select_banks(r,tr,42,32)
            for k,v in bank.items():
                self.assertEqual(len(set(v)),32);self.assertTrue(set(v)<=set(tr));self.assertFalse(set(v)&set(te))
            np.testing.assert_allclose(scaler.mean_,r[tr].mean(0));v,_=select_banks(r,tr,42,32)
            for k in bank:np.testing.assert_array_equal(v[k],bank[k])

    def test_screen_full_fixture(self):
        t=fixture();folds=group_folds(t,DIAG)
        # 840 real logistic fits on small synthetic data; no fixture
        # result is reported as BarbeQ performance.
        s=run_screen(t,folds,CFG,DIAG,1)
        self.assertEqual(len(s["candidates"]),70);self.assertEqual(len(s["rows"]),840)
        self.assertTrue(all(x["status"]=="ok" for x in s["rows"]))
        self.assertEqual(len(s["shortlist"]),6);self.assertFalse(s["screen_errors"])
        self.assertEqual(len(s["fold_evidence"]),12)
        self.assertTrue(all(not e["overlap"] for e in s["fold_evidence"]))

    def test_pennylane_all_distinct_circuits(self):
        try:import pennylane
        except ImportError as exc:self.skipTest(str(exc))
        from src.phase5b_parity import parity_candidate
        x=np.random.default_rng(12).uniform(-np.pi,np.pi,size=(6,4))
        unique=set()
        for c in GRID:
            if c["family"] not in ("a_quantum","b_quantum"):continue
            key=(c["family"],c.get("span"),c.get("axis"),c.get("depth"),c.get("reupload"),c.get("coupling"))
            if key in unique:continue
            unique.add(key)
            r=parity_candidate(c,x,42,1e-9);self.assertTrue(r["passed"],r)
        self.assertEqual(len(unique),22)
