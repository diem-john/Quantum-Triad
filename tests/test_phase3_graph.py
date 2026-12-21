"""Pure classical GNN backbone and training regressions (CPU fixtures)."""
import json
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from torch.nn import functional as F
from src.stgnn import SpatiotemporalGNN, batched_edge_index
from src.classical_baselines import Partition
from src.phase3_graph import normalize_train_validation, fit_graph

EDGES=torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]],dtype=torch.long)
ROOT=Path(__file__).resolve().parents[1]


def test_batched_gat_matches_legacy_independent_graph_loop_in_eval_mode():
    torch.manual_seed(12)
    net=SpatiotemporalGNN(in_channels=4,seq_len=4,conv_out=5,gat_heads=2,lstm_hidden=4,dropout=0)
    net.eval()
    inp=torch.randn(3,4,4,4)
    with torch.no_grad():
        actual=net(inp,EDGES)
        b,n,c,t=inp.shape
        convolved=F.relu(net.bn(net.conv1(inp.reshape(b*n,c,t)))).permute(0,2,1).reshape(b,n,t,-1)
        features=torch.stack([torch.stack([F.elu(net.gat(convolved[i,:,j,:],EDGES))
                                          for j in range(t)],dim=1) for i in range(b)])
        out,_=net.lstm(features.reshape(b*n,t,-1))
        ctx,_=net.attention(out)
        expected=net.fc(ctx).reshape(b,n)
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
    # Graphs from other snapshots cannot affect this one in eval mode.
    changed=inp.clone();changed[1:]+=50
    with torch.no_grad():
        torch.testing.assert_close(net(changed,EDGES)[0],actual[0],rtol=1e-5,atol=1e-6)
    expanded=batched_edge_index(EDGES,12,4)
    assert torch.all(expanded[0]//4==expanded[1]//4)


def _partition(rng,n,name):
    x=rng.normal(size=(n,4,4,4)).astype(np.float32)
    a=np.clip(x,-np.pi,np.pi).astype(np.float32)
    y=(x[:,:,-1,0]>0).astype(np.uint8)
    return Partition(x,a,y,np.array([name]*n),np.array([f"{name}:{i}" for i in range(n)]))


def test_graph_scaler_is_train_only_and_transposes_channels():
    rng=np.random.default_rng(11)
    a=_partition(rng,8,"train")
    b=_partition(rng,3,"val")
    tr,va,sc=normalize_train_validation(a.X_raw,b.X_raw+500)
    assert tr.shape==(8,4,4,4) and va.shape==(3,4,4,4)
    np.testing.assert_allclose(sc.mean_,a.X_raw.reshape(-1,4).mean(axis=0,dtype=np.float64))
    np.testing.assert_allclose(tr[:,:,2,:],(a.X_raw[:,:,:,2]-sc.mean_[2])/sc.scale_[2],atol=1e-6)


@pytest.mark.parametrize("representation",["stgnn_raw","stgnn_angle"])
def test_real_classical_backbone_training_and_reload(representation):
    rng=np.random.default_rng(13)
    a,b=_partition(rng,8,"train"),_partition(rng,4,"val")
    cfg=json.loads((ROOT/"configs/phase3.baselines.json").read_text())
    cfg["stgnn"].update({"epochs":2,"patience":1,"batch_size":2,"conv_out":4,"gat_heads":1,"lstm_hidden":4,"dropout":0.0})
    fit=fit_graph(representation,a,b,EDGES.numpy(),cfg,42,1,"cpu")
    assert fit["scores"].shape == b.y.shape
    assert np.isfinite(fit["scores"]).all() and np.all((fit["scores"]>=0)&(fit["scores"]<=1))
    assert 1<=fit["artifact"]["best_epoch"]<=2
    artifact=fit["artifact"]
    model=SpatiotemporalGNN(**artifact["architecture"])
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    raw=b.X_angle if representation.endswith("_angle") else b.X_raw
    x=(raw-artifact["scaler_mean"].numpy())/artifact["scaler_scale"].numpy()
    x=torch.tensor(x.transpose(0,1,3,2).copy(),dtype=torch.float32)
    with torch.no_grad():
        np.testing.assert_allclose(model(x,EDGES).numpy(),fit["scores"],atol=1e-6,rtol=1e-5)


def test_phase4_hybrid_shared_backbone_and_checkpoint():
    from src.phase3_graph import fit_graph_representation
    from src.phase4_features import model_input
    rng=np.random.default_rng(17);a,b=_partition(rng,6,"train"),_partition(rng,3,"val")
    cfg=json.loads((ROOT/"configs/phase3.baselines.json").read_text());cfg["stgnn"].update({"epochs":2,"patience":1,"batch_size":2,"conv_out":4,"gat_heads":1,"lstm_hidden":4,"dropout":0.0})
    q=json.loads((ROOT/"configs/phase4.quantum.json").read_text())
    def f(p): return {"a":np.cos(p.X_angle),"b":rng.uniform(size=(*p.X_angle.shape[:-1],8)),"rbf":rng.uniform(size=(*p.X_angle.shape[:-1],8))}
    for model in ("qstgnn_ab","stgnn_angle_rbf"):
        tr,arch=model_input(model,a.X_angle,f(a),q);va,_=model_input(model,b.X_angle,f(b),q)
        fit=fit_graph_representation(model,a,b,tr,va,EDGES.numpy(),cfg,42,1,"cpu",fusion=arch)
        art=fit["artifact"];net=SpatiotemporalGNN(**art["architecture"]);net.load_state_dict(art["state_dict"]);net.eval()
        inp=(va-art["scaler_mean"].numpy())/art["scaler_scale"].numpy();inp=torch.from_numpy(inp.transpose(0,1,3,2).copy()).float()
        with torch.no_grad(): np.testing.assert_allclose(net(inp,EDGES).numpy(),fit["scores"],atol=1e-6)
        assert net.fusion_weights()==[.5,.5]
