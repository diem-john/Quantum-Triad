"""Classical STGNN training, using the shared backbone without quantum execution."""
from __future__ import annotations

import copy
import random
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.stgnn import SpatiotemporalGNN


def normalize_train_validation(train, val):
    """One scaler per physical/angle channel, fit on training observations only."""
    n_features = train.shape[-1]
    scaler = StandardScaler().fit(train.reshape(-1, n_features))
    def transform(array):
        standardized = scaler.transform(array.reshape(-1, n_features)).reshape(array.shape)
        return np.ascontiguousarray(standardized.transpose(0, 1, 3, 2), dtype=np.float32)
    return transform(train), transform(val), scaler


def _seed(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # PyG aggregation may require nondeterministic CUDA operations; warn rather
    # than disguise this as exact repeatability. CPU equivalence is tested.
    torch.use_deterministic_algorithms(True, warn_only=True)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _predict(model, x, y, edges, batch_size, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            a = x[i:i+batch_size].to(device)
            scores.append(model(a, edges).detach().cpu())
    output = torch.cat(scores)
    if output.shape != y.shape or not torch.isfinite(output).all():
        raise RuntimeError("Invalid neural validation probabilities.")
    return output.numpy(), float(F.binary_cross_entropy(output, y).item())


def fit_graph(model_name, train, val, edge_index, cfg, seed, threads, device_name, progress=None):
    """Fit the same architecture for raw and angle inputs on frozen train/val."""
    if model_name not in ("stgnn_raw", "stgnn_angle"):
        raise ValueError("Unknown STGNN representation.")
    tr = train.X_angle if model_name.endswith("_angle") else train.X_raw
    va = val.X_angle if model_name.endswith("_angle") else val.X_raw
    return fit_graph_representation(model_name, train, val, tr, va, edge_index, cfg, seed, threads, device_name, progress)


def fit_graph_representation(model_name, train, val, tr, va, edge_index, cfg, seed, threads, device_name, progress=None, fusion=None):
    """Train the exact shared backbone on a supplied aligned representation."""
    if (tr.ndim != 4 or va.ndim != 4 or tr.shape[:2] != train.y.shape or
        va.shape[:2] != val.y.shape or tr.shape[2:] != va.shape[2:] or
        not min(tr.shape) or not min(va.shape) or not np.isfinite(tr).all() or not np.isfinite(va).all()):
        raise ValueError("Invalid aligned graph representation.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no visible GPU is available. Do not silently fall back.")
    device = torch.device("cuda:0" if device_name == "cuda" else "cpu")
    _seed(seed, threads)
    g = cfg["stgnn"]
    train_x, val_x, scaler = normalize_train_validation(tr, va)
    xtr, xva = torch.from_numpy(train_x), torch.from_numpy(val_x)
    ytr = torch.tensor(train.y, dtype=torch.float32)
    yva = torch.tensor(val.y, dtype=torch.float32)
    positive = float(ytr.sum())
    negative = ytr.numel()-positive
    if not positive or not negative:
        raise ValueError("Training class weighting requires both classes.")
    pos_weight = negative/positive
    edges = torch.tensor(edge_index, dtype=torch.long, device=device)
    architecture = {"in_channels": tr.shape[-1], "seq_len": tr.shape[-2],
                    "conv_out": g["conv_out"], "gat_heads": g["gat_heads"],
                    "lstm_hidden": g["lstm_hidden"], "dropout": g["dropout"]}
    if fusion is not None:
        architecture.update(fusion)
    net = SpatiotemporalGNN(**architecture).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=g["learning_rate"], weight_decay=g["weight_decay"])
    batch_size = g["batch_size"]
    train_batches = DataLoader(TensorDataset(xtr, ytr), batch_size=batch_size, shuffle=True,
                               generator=torch.Generator().manual_seed(seed), num_workers=0,
                               pin_memory=(device.type=="cuda"))
    best_ap, best_state, best_epoch = -float("inf"), None, 0
    wait, history = 0, []
    _sync(device)
    start = perf_counter()
    for epoch in range(1, g["epochs"]+1):
        net.train()
        loss_total, count = 0.0, 0
        for x, y in train_batches:
            x, y = x.to(device, non_blocking=(device.type=="cuda")), y.to(device, non_blocking=(device.type=="cuda"))
            optimizer.zero_grad(set_to_none=True)
            score = net(x, edges)
            weights = torch.where(y == 1, pos_weight, 1.0)
            loss = F.binary_cross_entropy(score, y, weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite neural loss in epoch {epoch}.")
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach().item()) * y.numel()
            count += y.numel()
        vs, vl = _predict(net, xva, yva, edges, batch_size, device)
        vap = float(average_precision_score(val.y.ravel(), vs.ravel()))
        row = {"epoch": epoch, "train_weighted_bce": loss_total/count,
               "validation_unweighted_bce": vl, "validation_average_precision": vap}
        history.append(row)
        if progress:
            progress(row)
        if vap > best_ap + 1e-12:
            best_ap, best_epoch = vap, epoch
            best_state = {k: v.detach().cpu().clone() for k,v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= g["patience"]:
                break
    _sync(device)
    fit_seconds = perf_counter()-start
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint.")
    net.load_state_dict(best_state)
    _sync(device)
    start = perf_counter()
    scores, _ = _predict(net, xva, yva, edges, batch_size, device)
    _sync(device)
    inference = perf_counter()-start
    artifact = {"state_dict": best_state,
                "architecture": architecture,
                "scaler_mean": torch.tensor(scaler.mean_),
                "scaler_scale": torch.tensor(scaler.scale_),
                "representation": {"stgnn_angle":"angle", "stgnn_raw":"raw"}.get(model_name, model_name),
                "seed": seed, "best_epoch": best_epoch, "pos_weight": pos_weight}
    runtime = {"device": str(device), "torch_version": torch.__version__,
               "torch_cuda_build": torch.version.cuda,
               "gpu_name": torch.cuda.get_device_name(0) if device.type=="cuda" else None,
               "parameter_count": sum(p.numel() for p in net.parameters()),
               "best_epoch": best_epoch, "epochs_run": len(history),
               "training_positive_weight": pos_weight,
               "deterministic_algorithms_warn_only": True,
               "timing_note": "fit_seconds includes validation AP checks and early stopping"}
    return {"scores": scores, "score_kind": "probability", "default_threshold": .5,
            "fit_seconds": fit_seconds, "validation_inference_seconds": inference,
            "artifact": artifact, "artifact_type": "torch_state_dict",
            "history": history, "balance_policy": "train-only weighted BCE; pos_weight=neg/pos; train-only channel scaler",
            "graph_runtime": runtime}
