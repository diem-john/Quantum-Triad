"""Literature-inspired bus classifiers for the frozen RESQ forecasting task.

These are independent adaptations, not the original authors' implementations.
All classifiers accept only standardized observed windows (B,N,T,F), a fixed
electrical graph and, for STGeoNet, the geographic neighbor relation.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODEL_IDS = ("zhang_gcn_cgan_gat", "hu_ep_chebnet_adapted", "xu_r2g_stgeonet_adapted")
DOIS = dict(zip(MODEL_IDS, ("10.1109/TSG.2026.3705483",
                           "10.1109/TSG.2025.3585277",
                           "10.3390/ijgi15110501")))


def make_relations(edge_index, coordinates, k=3):
    """Symmetric electrical and geographic kNN matrices; separate relations."""
    coords = np.asarray(coordinates, dtype=float)
    edges = np.asarray(edge_index)
    n = len(coords)
    if coords.shape != (n, 2) or not np.isfinite(coords).all() or not 0 < k < n:
        raise ValueError("Expected finite (lon,lat) coordinates and 0 < k < N.")
    if edges.ndim != 2 or edges.shape[0] != 2 or not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("Invalid edge_index.")
    if edges.size == 0 or edges.min() < 0 or edges.max() >= n:
        raise ValueError("Empty or out-of-range electrical edges.")
    electrical = np.zeros((n, n), dtype=bool)
    electrical[edges[0], edges[1]] = True
    electrical |= electrical.T.copy()
    np.fill_diagonal(electrical, False)
    # Great-circle distance; stable index tie break.
    lon, lat = np.radians(coords).T
    a = np.sin((lat[:, None]-lat[None, :])/2)**2
    a += np.cos(lat[:, None])*np.cos(lat[None, :])*np.sin((lon[:, None]-lon[None, :])/2)**2
    np.fill_diagonal(a, np.inf)
    nearest = np.argsort(a, axis=1, kind="stable")[:, :k]
    geographic = np.zeros_like(electrical)
    geographic[np.arange(n)[:, None], nearest] = True
    geographic |= geographic.T.copy()
    return torch.from_numpy(electrical), torch.from_numpy(geographic)


def normalized_adjacency(a, self_loops=True):
    a = a.float()
    if self_loops:
        a = a + torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    d = a.sum(dim=-1).clamp_min(1e-8).rsqrt()
    return d.unsqueeze(-1)*a*d.unsqueeze(-2)


class DenseGCN(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        return self.proj(normalized_adjacency(adj) @ x)


class GraphAttention(nn.Module):
    def __init__(self, width, heads=2):
        super().__init__()
        if width % heads:
            raise ValueError("Hidden width must be divisible by heads.")
        self.heads, self.d = heads, width//heads
        self.q, self.k, self.v, self.out = (nn.Linear(width, width) for _ in range(4))

    def forward(self, h, mask, bias=None):
        # h (...,N,H), mask (...,N,N), bias (...,N,N).
        def split(x):
            return x.unflatten(-1, (self.heads, self.d)).transpose(-3, -2)
        q, k, v = split(self.q(h)), split(self.k(h)), split(self.v(h))
        score = (q @ k.transpose(-1, -2)) / self.d**0.5
        if bias is not None:
            score = score + bias.unsqueeze(-3)
        score = score.masked_fill(~mask.unsqueeze(-3), -torch.inf)
        mixed = (score.softmax(-1) @ v).transpose(-3, -2).flatten(-2)
        return self.out(mixed)


def with_self(a):
    return a | torch.eye(a.size(-1), device=a.device, dtype=torch.bool)


class ZhangGAT(nn.Module):
    """Graph-attention prediction on flattened historical weather windows."""
    def __init__(self, features, steps, hidden, heads, dropout, **_):
        super().__init__()
        self.input = nn.Linear(features*steps, hidden)
        self.layers = nn.ModuleList(GraphAttention(hidden, heads) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(2))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, electrical, geographic):
        h = F.gelu(self.input(x.flatten(-2)))
        for attn, norm in zip(self.layers, self.norms):
            h = norm(h + self.dropout(F.gelu(attn(h, with_self(electrical)))))
        return self.head(h).squeeze(-1)


class ConditionalGenerator(nn.Module):
    """Graph-conditioned weather-window generation given a training label map."""
    def __init__(self, features, steps, hidden, latent):
        super().__init__()
        self.features, self.steps, self.latent = features, steps, latent
        self.g1 = DenseGCN(latent+1, hidden)
        self.g2 = DenseGCN(hidden, hidden)
        self.out = nn.Linear(hidden, steps*features)

    def forward(self, noise, labels, adj):
        h = F.leaky_relu(self.g1(torch.cat((noise, labels.unsqueeze(-1)), -1), adj), .2)
        h = F.leaky_relu(self.g2(h, adj), .2)
        return self.out(h).unflatten(-1, (self.steps, self.features))


class ConditionalDiscriminator(nn.Module):
    def __init__(self, features, steps, hidden):
        super().__init__()
        self.g1 = DenseGCN(features*steps+1, hidden)
        self.g2 = DenseGCN(hidden, hidden)
        self.out = nn.Linear(hidden*2, 1)

    def forward(self, x, labels, adj):
        h = F.leaky_relu(self.g1(torch.cat((x.flatten(-2), labels.unsqueeze(-1)), -1), adj), .2)
        h = F.leaky_relu(self.g2(h, adj), .2)
        return self.out(torch.cat((h.mean(-2), h.amax(-2)), -1)).squeeze(-1)


class ChebyshevConv(nn.Module):
    """T_k(L_tilde) recursion, using lambda_max=2 for normalized Laplacian."""
    def __init__(self, in_dim, out_dim, order):
        super().__init__()
        if order < 1:
            raise ValueError("Chebyshev order must be >= 1.")
        self.terms = nn.ModuleList(nn.Linear(in_dim, out_dim, bias=False) for _ in range(order+1))
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, adjacency):
        lap = -normalized_adjacency(adjacency, self_loops=False)
        t0, t1 = x, lap @ x
        result = self.terms[0](t0) + self.terms[1](t1)
        for layer in self.terms[2:]:
            t0, t1 = t1, 2*(lap @ t1)-t0
            result = result + layer(t1)
        return result + self.bias


class HuChebNet(nn.Module):
    """EP-ChebNet-inspired classifier; no AC power-flow surrogate or targets."""
    def __init__(self, features, steps, hidden, dropout, cheb_order, **_):
        super().__init__()
        self.gate = nn.Linear(2, 1)
        self.c1 = ChebyshevConv(features*steps, hidden, cheb_order)
        self.c2 = ChebyshevConv(hidden, hidden, cheb_order)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, electrical, geographic):
        # Symmetric, observed-weather-conditioned edge weights. This is a
        # dataset-specific substitute for changing topology in Hu et al.
        wind = x[..., -1, 0]
        diff = (wind.unsqueeze(-1)-wind.unsqueeze(-2)).abs()
        mean = .5*(wind.unsqueeze(-1)+wind.unsqueeze(-2))
        adjacency = electrical.float()*(.05+.95*torch.sigmoid(self.gate(torch.stack((mean, diff), -1)).squeeze(-1)))
        h = self.drop(F.gelu(self.c1(x.flatten(-2), adjacency)))
        h = self.drop(F.gelu(self.c2(h, adjacency)) + h)
        return self.head(h).squeeze(-1)


class XuSTGeoNet(nn.Module):
    """Dual-relation hazard-biased spatial attention and temporal aggregation."""
    def __init__(self, features, steps, hidden, heads, dropout, **_):
        super().__init__()
        self.input = nn.Linear(features, hidden)
        self.relation = nn.Parameter(torch.zeros(2))
        self.bias_net = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.spatial = nn.ModuleList(GraphAttention(hidden, heads) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(2))
        self.position = nn.Parameter(torch.zeros(steps, hidden))
        self.time_score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, electrical, geographic):
        # Bus-level substitute for raster-to-grid projection: endpoint wind
        # proxy only for electrical edges, local exposure difference for all.
        x = x.transpose(1, 2)  # (B,T,N,F)
        wind = x[..., 0]
        diff = (wind.unsqueeze(-1)-wind.unsqueeze(-2)).abs()
        line = .5*(wind.unsqueeze(-1)+wind.unsqueeze(-2))*electrical
        valid_line = electrical.float().expand_as(diff)
        bias = self.bias_net(torch.stack((line, diff, valid_line), -1)).squeeze(-1)
        bias = bias + self.relation[0]*geographic + self.relation[1]*electrical
        mask = with_self(electrical | geographic)
        h = F.gelu(self.input(x))
        for layer, norm in zip(self.spatial, self.norms):
            h = norm(h + self.drop(F.gelu(layer(h, mask, bias))))
        h = h.transpose(1, 2) + self.position
        weights = self.time_score(h).softmax(dim=-2)
        return self.head(self.drop((weights*h).sum(-2))).squeeze(-1)


def build_model(model_id, **kwargs):
    classes = dict(zip(MODEL_IDS, (ZhangGAT, HuChebNet, XuSTGeoNet)))
    if model_id not in classes:
        raise ValueError(f"Unknown SOTA model: {model_id}")
    return classes[model_id](**kwargs)
