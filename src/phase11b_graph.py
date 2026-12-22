"""Matched configurable spatial and terminal-query temporal kernel attention."""
from __future__ import annotations
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from src.phase11_graph import KernelSpatialAttention
from src.stgnn import TemporalAttention
from src.phase3_graph import _seed,_sync,normalize_train_validation
from src.phase11_kernel import FLOOR

class Spatial(KernelSpatialAttention):
    def forward(self,x,kernel,strength,return_attention=False):
        b,t,n,c=x.shape
        if n!=self.nodes or c!=self.channels or kernel.shape!=(b,t,len(self.src)):raise ValueError("Spatial shape")
        h=self.projection(x).reshape(b,t,n,self.heads,c).permute(0,1,3,2,4)
        a=(h*self.att_src[None,None,:,None,:]).sum(-1)
        d=(h*self.att_dst[None,None,:,None,:]).sum(-1)
        logits=F.leaky_relu(d[..., :,None]+a[...,None,:],negative_slope=.2)
        prior=kernel.new_zeros((b,t,n,n))
        prior[:,:,self.dst,self.src]=strength*torch.log(FLOOR+(1.-FLOOR)*kernel)
        logits=(logits+prior.unsqueeze(2)).masked_fill(~self.mask[None,None,None],float("-inf"))
        alpha=torch.softmax(logits,dim=-1)
        out=torch.matmul(F.dropout(alpha,p=self.dropout,training=self.training),h)
        out=out.permute(0,1,3,2,4).reshape(b,t,n,self.heads*c)+self.bias
        return (out,alpha) if return_attention else out

class Network(nn.Module):
    def __init__(self,e,n,cfg):
        super().__init__()
        self.nodes=n;hidden=cfg["hidden"];drop=cfg["dropout"]
        self.conv=nn.Conv1d(4,16,kernel_size=3,padding=1)
        self.bn=nn.BatchNorm1d(16)
        self.gat=Spatial(16,2,n,e,drop)
        self.lstm=nn.LSTM(32,hidden,batch_first=True,bidirectional=True)
        self.attention=TemporalAttention(hidden*2)
        self.fc=nn.Sequential(nn.Dropout(drop),nn.Linear(hidden*2,hidden),nn.ReLU(),
                              nn.Dropout(drop),nn.Linear(hidden,1),nn.Sigmoid())
        self.spatial_strength=cfg["spatial_strength"];self.temporal_strength=cfg["temporal_strength"]
    def forward(self,x,sp,tm):
        b,n,c,t=x.shape
        if tm.shape!=(b,n,t) or n!=self.nodes or c!=4:raise ValueError("Temporal shape")
        z=F.relu(self.bn(self.conv(x.reshape(b*n,c,t))))
        z=z.reshape(b,n,-1,t).permute(0,3,1,2)
        z=F.elu(self.gat(z,sp,self.spatial_strength)).permute(0,2,1,3).contiguous()
        z,_=self.lstm(z.reshape(b*n,t,-1))
        logits=self.attention.attention(z).squeeze(-1)
        logits=logits+self.temporal_strength*torch.log(FLOOR+(1-FLOOR)*tm.reshape(b*n,t))
        alpha=torch.softmax(logits,dim=1)
        return self.fc(torch.sum(alpha.unsqueeze(-1)*z,dim=1)).reshape(b,n)

def fit(x,y,tr,va,e,maps,cfg,seed,threads,device_name,epochs=30,scenarios=None,save=False,epoch_callback=None,record_initial=False):
    """Only fit labels determine trainable weights, scaling and class weighting."""
    if set(tr)&set(va):raise ValueError("Fit/assessment overlap")
    if device_name=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    device=torch.device("cuda:0" if device_name=="cuda" else "cpu");_seed(seed,threads)
    tx,vx,scaler=normalize_train_validation(x[tr],x[va]);xt,xv=torch.from_numpy(tx),torch.from_numpy(vx)
    yt=torch.tensor(y[tr],dtype=torch.float32)
    npos=float(yt.sum());nneg=yt.numel()-npos
    if not npos or not nneg:raise ValueError("Fit fold lacks class")
    weight=(nneg/npos)**cfg["weight_power"]
    def check(m,n):
        for p,shape in zip(m,[(n,x.shape[2],e.shape[1]),(n,x.shape[1],x.shape[2])]):
            if p.shape!=shape or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError("Bad kernel")
    check(maps,len(x))
    k=[torch.from_numpy(np.ascontiguousarray(p[tr],dtype=np.float32)) for p in maps]
    net=Network(e,x.shape[1],cfg).to(device)
    initial_sha=None
    if record_initial:
        import hashlib
        h=hashlib.sha256()
        for name,v in net.state_dict().items():
            h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        initial_sha=h.hexdigest()
    opt=torch.optim.Adam(net.parameters(),lr=cfg["lr"],weight_decay=.0001)
    loader=DataLoader(TensorDataset(xt,*k,yt),batch_size=32,shuffle=True,
                     generator=torch.Generator().manual_seed(seed),num_workers=0)
    _sync(device);start=perf_counter();history=[]
    for epoch in range(epochs):
        net.train();total=0.;count=0
        for a,s,t,b in loader:
            a,s,t,b=[u.to(device) for u in (a,s,t,b)]
            opt.zero_grad(set_to_none=True);p=net(a,s,t)
            loss=F.binary_cross_entropy(p,b,weight=torch.where(b==1,weight,1.))
            if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
            loss.backward();opt.step();total+=float(loss.detach())*b.numel();count+=b.numel()
        history.append(total/count)
        if epoch_callback is not None:epoch_callback(epoch+1)
    _sync(device);elapsed=perf_counter()-start;net.eval();pred={};inference={}
    for name,m in {"ideal":tuple(p[va] for p in maps),**(scenarios or {})}.items():
        check(m,len(va));_sync(device);start=perf_counter()
        s,t=[torch.from_numpy(np.ascontiguousarray(p,dtype=np.float32)) for p in m]
        with torch.no_grad():
            q=torch.cat([net(xv[i:i+32].to(device),s[i:i+32].to(device),t[i:i+32].to(device)).cpu() for i in range(0,len(va),32)]).numpy()
        _sync(device);inference[name]=perf_counter()-start
        if q.shape!=y[va].shape or not np.isfinite(q).all() or (q<0).any() or (q>1).any():raise ValueError("Invalid predictions")
        pred[name]=q
    item={"fit_seconds":elapsed,"parameter_count":sum(p.numel() for p in net.parameters()),"inference_seconds":inference,
          "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,"history":history}
    if record_initial:item["initial_state_sha256"]=initial_sha
    state=None
    if save:state={"state_dict":{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                   "mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),"config":cfg,
                   "nodes":x.shape[1],"edges":torch.tensor(e),"weight":weight,"seed":seed,"epochs":epochs}
    return pred,item,state
