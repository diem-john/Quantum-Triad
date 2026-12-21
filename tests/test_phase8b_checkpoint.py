"""Synthetic frozen B and AB checkpoint replay (no approved held-out input)."""
import numpy as np
import pytest
torch=pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from src.stgnn import SpatiotemporalGNN
from src.phase3_graph import normalize_train_validation,_predict,_seed
from scripts.run_phase8b import frozen_model,predict,model_features,check_ideal
from src.classical_baselines import Partition,score_outputs
from src.phase8a_noise import expectation,probabilities,ZERO
from src.phase8b_noise import MODELS,survival
from src.phase5c_features import MODELS as ORIG,width
from src.phase4_features import rows_of

@pytest.mark.parametrize("name",MODELS)
def test_frozen_checkpoint_scaler_and_threshold(tmp_path,name):
    _seed(42,1);rng=np.random.default_rng(12)
    train=rng.uniform(-2,2,(6,4,4,4)).astype(np.float32)
    val=rng.uniform(-2,2,(3,4,4,4)).astype(np.float32)
    labels=(val[:,:,0,0]>0).astype(np.uint8)
    part=Partition(val,val,labels,np.array(["v1","v2","v3"]),np.array(["v1@1","v2@1","v3@1"]))
    bank=rows_of(train)[:32]
    def features(x):
        rows=rows_of(x)
        return model_features(name,x,expectation(probabilities(rows,42,ZERO)),survival(rows,bank,ZERO))
    tr,va=features(train),features(val)
    _,x,sc=normalize_train_validation(tr,va)
    w=width(name);assert tr.shape[-1]==w
    arch=dict(in_channels=w,seq_len=4,conv_out=4,gat_heads=1,lstm_hidden=4,dropout=.2)
    net=SpatiotemporalGNN(**arch);net.eval()
    edges=torch.tensor([[0,1,1,2,2,3],[1,0,2,1,3,2]])
    orig,_=_predict(net,torch.from_numpy(x),torch.tensor(labels,dtype=torch.float32),edges,2,torch.device("cpu"))
    fitted=dict(scores=orig,score_kind="probability",default_threshold=.5,fit_seconds=0.,
                validation_inference_seconds=0.,balance_policy="fixture")
    result,pred,_=score_outputs(name,fitted,part,np.arange(1,5))
    result.update(seed=42,components=list(ORIG[name]),input_channels=w,graph_runtime={"best_epoch":1})
    folder=tmp_path/"models"/name;folder.mkdir(parents=True)
    torch.save(dict(architecture=arch,state_dict=net.state_dict(),scaler_mean=torch.tensor(sc.mean_),
        scaler_scale=torch.tensor(sc.scale_),representation=name,best_epoch=1,seed=42),folder/"model.pt")
    pred.to_csv(folder/"validation_predictions.csv",index=False)
    restored=frozen_model(tmp_path,result,torch.device("cpu"),2)
    actual,_=predict(restored,va,labels,edges,torch.device("cpu"))
    np.testing.assert_allclose(actual,orig,atol=1e-6,rtol=0)
    assert check_ideal(tmp_path,result,actual,part,np.arange(1,5))["score_max_abs_error"]<1e-6
