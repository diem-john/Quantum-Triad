"""Matched three-slot STGNN, adaptive two-kernel mixture and deterministic noise augmentation."""
from __future__ import annotations
import hashlib
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from src.phase11b_graph import Network as AttentionNetwork
from src.phase3_graph import _seed,_sync,normalize_train_validation
from src.phase12_kernel import LANDMARKS,A_WIDTH

class Network(AttentionNetwork):
    def __init__(self,e,n,cfg):
        super().__init__(e,n,{**cfg,"spatial_strength":0,"temporal_strength":0})
        self.residual_a=nn.Linear(A_WIDTH,2*cfg["hidden"],bias=False)
        self.residual_b1=nn.Linear(LANDMARKS,2*cfg["hidden"],bias=False)
        self.residual_b2=nn.Linear(LANDMARKS,2*cfg["hidden"],bias=False)
        self.mixture=nn.Linear(2*cfg["hidden"],1)
        self.gate=nn.Linear(2*cfg["hidden"],2)
        self.mixture_policy=cfg["mixture_policy"]

    def forward(self,x,k,return_gate=False):
        b,n,c,t=x.shape
        if (c,t)!=(4,4) or n!=self.nodes or k.shape!=(b,n,A_WIDTH+2*LANDMARKS):
            raise ValueError("Unexpected trajectory network shape")
        z=F.relu(self.bn(self.conv(x.reshape(b*n,c,t))))
        z=z.reshape(b,n,-1,t).permute(0,3,1,2)
        sp=x.new_ones((b,t,len(self.gat.src)))
        z=F.elu(self.gat(z,sp,0)).permute(0,2,1,3).contiguous()
        z,_=self.lstm(z.reshape(b*n,t,-1))
        alpha=torch.softmax(self.attention.attention(z).squeeze(-1),dim=1)
        h=torch.sum(alpha.unsqueeze(-1)*z,dim=1)
        a,b1,b2=k.reshape(b*n,A_WIDTH+2*LANDMARKS).split([A_WIDTH,LANDMARKS,LANDMARKS],dim=-1)
        g=torch.sigmoid(self.gate(h))
        weight=torch.sigmoid(self.mixture(h)) if self.mixture_policy=="adaptive" else h.new_full((b*n,1),.5)
        mixed=weight*self.residual_b1(b1)+(1-weight)*self.residual_b2(b2)
        h=h+g[:,0:1]*self.residual_a(a)+g[:,1:2]*mixed
        pred=self.fc(h).reshape(b,n)
        return (pred,weight.reshape(b,n),g[:,1].reshape(b,n)) if return_gate else pred

def fit(x,y,tr,va,e,features,cfg,seed,threads,device_name,epochs=30,scenarios=None,save=False,epoch_callback=None,train_noise=None):
    if set(tr)&set(va):raise ValueError("Fit/assessment overlap")
    if device_name=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    device=torch.device("cuda:0" if device_name=="cuda" else "cpu");_seed(seed,threads)
    tx,vx,scaler=normalize_train_validation(x[tr],x[va]);xt,xv=torch.from_numpy(tx),torch.from_numpy(vx)
    yt=torch.tensor(y[tr],dtype=torch.float32);npos=float(yt.sum());nneg=yt.numel()-npos
    if not npos or not nneg:raise ValueError("Fit fold lacks class")
    weight=(nneg/npos)**cfg["weight_power"]
    def tensor(k,n):
        if k.shape!=(n,x.shape[1],A_WIDTH+2*LANDMARKS) or not np.isfinite(k).all():raise ValueError("Invalid trajectory features")
        return torch.from_numpy(np.ascontiguousarray(k,dtype=np.float32))
    if bool(cfg["noise_augmentation"])!=(train_noise is not None):raise ValueError("Noise training policy mismatch")
    k=tensor(features[tr],len(tr));kn=tensor(train_noise,len(tr)) if train_noise is not None else k
    net=Network(e,x.shape[1],cfg).to(device)
    h=hashlib.sha256()
    for name,v in net.state_dict().items():
        h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    initial=h.hexdigest()
    opt=torch.optim.Adam(net.parameters(),lr=cfg["lr"],weight_decay=.0001)
    loader=DataLoader(TensorDataset(xt,k,kn,yt),batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0)
    _sync(device);start=perf_counter();history=[]
    for ep in range(epochs):
        net.train();total=0.;count=0
        for a,z,zn,b in loader:
            a,z,b=[u.to(device) for u in (a,zn if train_noise is not None and ep%2 else z,b)];opt.zero_grad(set_to_none=True)
            p=net(a,z);loss=F.binary_cross_entropy(p,b,weight=torch.where(b==1,weight,1.))
            if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
            loss.backward();opt.step();total+=float(loss.detach())*b.numel();count+=b.numel()
        history.append(total/count)
        if epoch_callback:epoch_callback(ep+1)
    _sync(device);elapsed=perf_counter()-start;net.eval();pred={};inference={};gate={};strength={}
    for name,k in {"ideal":features[va],**(scenarios or {})}.items():
        k=tensor(k,len(va));_sync(device);start=perf_counter()
        with torch.no_grad():
            parts=[net(xv[i:i+32].to(device),k[i:i+32].to(device),return_gate=True) for i in range(0,len(va),32)]
            p,w,g=[torch.cat([v[j].cpu() for v in parts]).numpy() for j in range(3)]
            gate[name]=w;strength[name]=g
        _sync(device);inference[name]=perf_counter()-start
        if p.shape!=y[va].shape or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError("Invalid predictions")
        pred[name]=p
    info=dict(fit_seconds=elapsed,parameter_count=sum(v.numel() for v in net.parameters()),
              initial_state_sha256=initial,inference_seconds=inference,history=history,
              gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
              gate=gate,branch_strength=strength,noise_epochs=epochs//2 if train_noise is not None else 0)
    state=None
    if save:
        state=dict(state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                   mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),config=cfg,nodes=x.shape[1],
                   edges=torch.tensor(e),weight=weight,seed=seed,epochs=epochs)
    return pred,info,state
