from types import SimpleNamespace
import numpy as np
import pytest
from src.grid_geometry import fixed_edge_index,BUS_IDS
from src.phase11_kernel import canonical_edges
from src import phase14_kernel as k
from src import phase14_analysis as a

def fixture():
    rng=np.random.default_rng(140)
    x=rng.uniform(-np.pi,np.pi,(12,33,4,4))
    x[:,:,:,3]=x[:,:,0:1,3]
    y=(rng.uniform(size=(12,33))>.65).astype(int)
    return SimpleNamespace(X_angle=x,X_raw=x,y=y,storm_id=np.array([f"s{i}" for i in range(12)]),
        snapshot_id=np.array([f"r{i}" for i in range(12)]))

def test_descriptor_radial_and_no_cross_snapshot():
    p=fixture();x=p.X_angle
    e=canonical_edges(fixed_edge_index(),33);k.validate_graph(e,np.asarray(BUS_IDS))
    with pytest.raises(ValueError):k.validate_graph(e[:,:-1],np.asarray(BUS_IDS))
    up,down,anc,ch,count=k.weights()
    for m in (up,down,anc,ch):np.testing.assert_allclose(m.sum(1),1)
    assert count[0]==32 and count[17]==0 and up[1,0]==1 and down[17,17]==1
    z=k.descriptor(x);assert z.shape==x.shape and abs(z).max()<=np.pi
    assert not np.allclose(z,k.descriptor(x,True))
    np.testing.assert_allclose(z[:1],k.descriptor(x[:1]))
    np.testing.assert_allclose(z[:,1,:,0],x[:,0,:,0])
    np.testing.assert_allclose(z[:,17,:,1],x[:,17,:,0])
    np.testing.assert_allclose(z[:,0,:,3],np.pi)
    np.testing.assert_allclose(z[:,17,:,3],-np.pi)
    const=np.ones_like(x)*.5;np.testing.assert_allclose(k.descriptor(const)[...,:2],.5)
    np.testing.assert_allclose(k.descriptor(const)[...,2],0,atol=1e-12)

def test_circuit_fidelity_psd_separable_and_noise():
    x=k.descriptor(fixture().X_angle).reshape(-1,4,4)[:8]
    for ent in (False,True):
        v=k.state(x,k.BASE,ent);np.testing.assert_allclose((abs(v)**2).sum(1),1)
        gram=k.fidelity(x,x,k.BASE,ent)
        np.testing.assert_allclose(np.diag(gram),1);assert np.linalg.eigvalsh(gram).min()>-1e-9
    assert not np.allclose(k.fidelity(x,x,k.BASE),k.fidelity(x,x,k.BASE,False))
    assert k.parity(x[:4],x[4:],k.BASE)["passed"]
    assert len(k.ops(x,k.BASE))==42

def test_matched_fit_only_banks_and_roster():
    p=fixture();tr=np.arange(8);va=np.arange(8,11)
    am,bm,b=k.prepare(p,tr,va,42)
    assert set(b["sources"])==set(k.SOURCES)
    for source,record in b["sources"].items():
        assert set(np.array(record["landmark_indices"])[:,0])<=set(tr)
        assert set(np.array(record["alignment_indices"])[:,0])<=set(tr)
        for meta in record["models"].values():assert len(meta["trace"])==k.TRIALS
    for v in (*am.values(),*bm.values()):
        assert v.shape==(12,33,16) and np.isfinite(v[:11]).all() and np.isnan(v[11]).all()
    q=fixture();q.X_angle[va]=0;q.y[va]=1-q.y[va]
    _,_,b2=k.prepare(q,tr,va,42)
    from scripts.run_phase14 import compare_meta
    compare_meta(b,b2)
    assert a.FITS_PER_FOLD==228 and a.EPOCHS_PER_FOLD==6840
    assert [len(a.roster(f)) for f in a.FRACTIONS]==[21,21,21,111]
    assert all(v[0] in am and v[1] in bm for v in a.MODELS.values())
