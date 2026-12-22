"""Matched graph attention with a fixed fidelity prior inside attention logits."""
from __future__ import annotations
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,TensorDataset
from src.phase3_graph import _seed,_sync,normalize_train_validation
from src.stgnn import TemporalAttention
from src.phase11_kernel import FLOOR,STRENGTH


class KernelSpatialAttention(nn.Module):
    """Ordinary additive GAT plus log kernel similarity on existing edges.

    Dense masked aggregation is intentional for 33 nodes; no cross-time or
    cross-snapshot edges. No trainable quantum-specific parameter.
    """
    def __init__(self,in_channels,heads,nodes,edges,dropout):
        super().__init__()
        self.channels=in_channels;self.heads=heads;self.nodes=nodes;self.dropout=dropout
        self.projection=nn.Linear(in_channels,heads*in_channels,bias=False)
        self.att_src=nn.Parameter(torch.empty(heads,in_channels))
        self.att_dst=nn.Parameter(torch.empty(heads,in_channels))
        self.bias=nn.Parameter(torch.zeros(heads*in_channels))
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.att_src);nn.init.xavier_uniform_(self.att_dst)
        e=torch.as_tensor(edges,dtype=torch.long)
        if e.ndim!=2 or e.shape[0]!=2 or (e<0).any() or (e>=nodes).any():
            raise ValueError("Invalid graph edge index")
        mask=torch.zeros(nodes,nodes,dtype=torch.bool)
        mask[e[1],e[0]]=True
        if not mask.diagonal().all() or int(mask.sum())!=e.shape[1]:raise ValueError("Missing self loop or duplicate edge")
        self.register_buffer("src",e[0],persistent=False)
        self.register_buffer("dst",e[1],persistent=False)
        self.register_buffer("mask",mask,persistent=False)

    def forward(self,x,kernel,return_attention=False):
        # x: batch,time,node,channel, kernel: batch,time,edge (source->destination)
        b,t,n,c=x.shape
        if n!=self.nodes or c!=self.channels or kernel.shape!=(b,t,len(self.src)):
            raise ValueError("Kernel and graph input shape mismatch")
        h=self.projection(x).reshape(b,t,n,self.heads,c).permute(0,1,3,2,4)
        a=(h*self.att_src[None,None,:,None,:]).sum(-1)
        d=(h*self.att_dst[None,None,:,None,:]).sum(-1)
        logits=F.leaky_relu(d[..., :,None]+a[...,None,:],negative_slope=.2)
        prior=kernel.new_zeros((b,t,n,n))
        prior[:,:,self.dst,self.src]=STRENGTH*torch.log(FLOOR+(1.-FLOOR)*kernel)
        logits=(logits+prior.unsqueeze(2)).masked_fill(~self.mask[None,None,None],float("-inf"))
        alpha=torch.softmax(logits,dim=-1)
        dropped=F.dropout(alpha,p=self.dropout,training=self.training)
        out=torch.matmul(dropped,h).permute(0,1,3,2,4).reshape(b,t,n,self.heads*c)+self.bias
        return (out,alpha) if return_attention else out


class KernelSTGNN(nn.Module):
    def __init__(self,edges,nodes,conv_out=16,gat_heads=2,lstm_hidden=32,dropout=.2):
        super().__init__()
        self.nodes=nodes
        self.conv=nn.Conv1d(4,conv_out,kernel_size=3,padding=1)
        self.bn=nn.BatchNorm1d(conv_out)
        self.gat=KernelSpatialAttention(conv_out,gat_heads,nodes,edges,dropout)
        self.lstm=nn.LSTM(conv_out*gat_heads,lstm_hidden,batch_first=True,bidirectional=True)
        self.attention=TemporalAttention(lstm_hidden*2)
        self.fc=nn.Sequential(nn.Dropout(dropout),nn.Linear(lstm_hidden*2,lstm_hidden),nn.ReLU(),
                              nn.Dropout(dropout),nn.Linear(lstm_hidden,1),nn.Sigmoid())
    def forward(self,x,kernel):
        b,n,c,t=x.shape
        if n!=self.nodes or c!=4:raise ValueError("Expected four original angle channels")
        z=F.relu(self.bn(self.conv(x.reshape(b*n,c,t))))
        z=z.reshape(b,n,-1,t).permute(0,3,1,2)
        z=F.elu(self.gat(z,kernel)).permute(0,2,1,3).contiguous()
        z,_=self.lstm(z.reshape(b*n,t,-1))
        z,_=self.attention(z)
        return self.fc(z).reshape(b,n)


def _predict(net,x,k,device,batch):
    net.eval()
    with torch.no_grad():
        p=torch.cat([net(x[i:i+batch].to(device),k[i:i+batch].to(device)).cpu()
                     for i in range(0,len(x),batch)]).numpy()
    if p.shape!=x.shape[:2] or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError("Invalid graph scores")
    return p


def fit_fold(x,y,train_idx,assessment_idx,edges,ideal,scenarios,cfg,seed,threads,device_name):
    """Fixed epoch training; assessment labels never used for training/stopping."""
    if set(train_idx)&set(assessment_idx):raise ValueError("Fit/assessment overlap")
    if device_name=="cuda" and not torch.cuda.is_available():raise RuntimeError("Requested CUDA unavailable")
    device=torch.device("cuda:0" if device_name=="cuda" else "cpu")
    _seed(seed,threads)
    tr,va,scaler=normalize_train_validation(x[train_idx],x[assessment_idx])
    xt,xv=torch.from_numpy(tr),torch.from_numpy(va)
    yt=torch.tensor(y[train_idx],dtype=torch.float32)
    npos=float(yt.sum());nneg=yt.numel()-npos
    if not npos or not nneg:raise ValueError("Both fit classes required")
    kt=torch.from_numpy(np.ascontiguousarray(ideal[train_idx],dtype=np.float32))
    def check(k):
        if k.shape!=(len(x),x.shape[2],edges.shape[1]) or not np.isfinite(k).all() or (k<0).any() or (k>1).any():
            raise ValueError("Invalid kernel feature array")
    check(ideal)
    for arr in scenarios.values():check(arr)
    net=KernelSTGNN(edges,x.shape[1],**{k:cfg[k] for k in ("conv_out","gat_heads","lstm_hidden","dropout")}).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=cfg["learning_rate"],weight_decay=cfg["weight_decay"])
    batch=cfg["batch_size"];loader=DataLoader(TensorDataset(xt,kt,yt),batch_size=batch,shuffle=True,
                generator=torch.Generator().manual_seed(seed),num_workers=0)
    history=[];_sync(device);start=perf_counter()
    for epoch in range(1,cfg["epochs"]+1):
        net.train();total=0.;count=0
        for a,k,b in loader:
            a,k,b=a.to(device),k.to(device),b.to(device)
            opt.zero_grad(set_to_none=True);score=net(a,k)
            loss=F.binary_cross_entropy(score,b,weight=torch.where(b==1,nneg/npos,1.))
            if not torch.isfinite(loss):raise ValueError("Nonfinite training loss")
            loss.backward();opt.step()
            total+=float(loss.detach())*b.numel();count+=b.numel()
        history.append(dict(epoch=epoch,fit_weighted_bce=total/count))
    _sync(device);elapsed=perf_counter()-start
    predictions={};times={}
    for name,k in {"ideal":ideal,**scenarios}.items():
        _sync(device);start=perf_counter()
        kv=torch.from_numpy(np.ascontiguousarray(k[assessment_idx],dtype=np.float32))
        predictions[name]=_predict(net,xv,kv,device,batch)
        _sync(device);times[name]=perf_counter()-start
    artifact={"state_dict":{k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
              "scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
              "graph_config":cfg,"nodes":int(x.shape[1]),"edges":torch.tensor(edges),"seed":seed,
              "pos_weight":nneg/npos,"epochs":cfg["epochs"]}
    info={"fit_seconds":elapsed,"parameter_count":sum(p.numel() for p in net.parameters()),
          "gpu_name":torch.cuda.get_device_name(0) if device.type=="cuda" else None,"device":str(device)}
    return predictions,times,history,artifact,info
