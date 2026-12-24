"""Train-only preprocessing and model fitting; validation selects checkpoints."""
from __future__ import annotations

import random
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.sota_models import (MODEL_IDS, DOIS, build_model, make_relations,
                             ConditionalGenerator, ConditionalDiscriminator)


def validate_config(cfg):
    if (cfg.get("schema_version") != 1 or tuple(cfg.get("models", [])) != MODEL_IDS or
        cfg.get("protocol") != "validation_only_fixed_common_raw_windows" or
        cfg.get("primary_validation_metric") != "average_precision" or
        cfg.get("threshold_selection") != "validation_max_f2_precision_then_higher_threshold_tie_break"):
        raise ValueError("Unsupported SOTA protocol.")
    s = cfg["seeds"]
    if not s or len(set(s)) != len(s) or any(type(x) is not int or not 0 <= x < 2**32 for x in s):
        raise ValueError("Invalid seeds.")
    n, t, g = cfg["network"], cfg["training"], cfg["cgan"]
    for obj, keys in ((n, ("hidden", "heads", "cheb_order", "geo_k")),
                      (t, ("epochs", "patience", "batch_size")), (g, ("epochs", "latent", "hidden"))):
        if any(type(obj[k]) is not int or obj[k] < 1 for k in keys):
            raise ValueError("Invalid integer hyperparameters.")
    if n["hidden"] % n["heads"] or not 0 <= n["dropout"] < 1:
        raise ValueError("Invalid network dimensions/dropout.")
    for val in (t["learning_rate"], g["learning_rate"], g["augmentation_ratio"]):
        if not np.isfinite(val) or val <= 0:
            raise ValueError("Invalid positive training setting.")
    if not np.isfinite(t["weight_decay"]) or t["weight_decay"] < 0:
        raise ValueError("Invalid weight decay.")
    return cfg


def standardize(train, val):
    """StandardScaler instances never see validation observations."""
    train, val = np.asarray(train), np.asarray(val)
    if (train.ndim != 4 or val.ndim != 4 or train.shape[1:] != val.shape[1:] or
        not min(train.shape) or not min(val.shape) or not np.isfinite(train).all() or not np.isfinite(val).all()):
        raise ValueError("Invalid aligned raw temporal inputs.")
    scaler = StandardScaler().fit(train.reshape(-1, train.shape[-1]))
    def apply(x):
        return torch.from_numpy(scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape).astype(np.float32))
    return apply(train), apply(val), scaler


def set_seed(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def snapshot_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def augment_rare_windows(xtr, ytr, adj, cfg, seed, device):
    """Conditional GAN trained only on real train windows, never on held-out data.

    Sample label maps with at least one positive bus from training. Preserve
    the static coastal channel and clamp dynamic generated values to their
    observed training ranges. This is statistical augmentation, not a
    guaranteed meteorologically/physically consistent simulated typhoon.
    """
    g, t = cfg["cgan"], cfg["training"]
    features, steps = xtr.shape[-1], xtr.shape[-2]
    if features != 4:
        raise ValueError("Expected the fixed four-channel RESQ feature order.")
    if not torch.allclose(xtr[..., 3], xtr[0:1, :, 0:1, 3].expand_as(xtr[..., 3]), atol=1e-5, rtol=0):
        raise ValueError("Coastal exposure must be static for each bus.")
    static = xtr[0:1, :, :, 3:4].to(device)
    lo, hi = xtr[..., :3].amin(dim=(0, 1, 2)).to(device), xtr[..., :3].amax(dim=(0, 1, 2)).to(device)
    generator = ConditionalGenerator(features, steps, g["hidden"], g["latent"]).to(device)
    discriminator = ConditionalDiscriminator(features, steps, g["hidden"]).to(device)
    og = torch.optim.Adam(generator.parameters(), lr=g["learning_rate"], betas=(.5, .999))
    od = torch.optim.Adam(discriminator.parameters(), lr=g["learning_rate"], betas=(.5, .999))
    batches = DataLoader(TensorDataset(xtr, ytr), batch_size=t["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(seed+1), num_workers=0)
    def generate(labels):
        noise = torch.randn((*labels.shape, g["latent"]), device=device)
        raw = generator(noise, labels, adj)
        clipped = torch.maximum(torch.minimum(raw[..., :3], hi), lo)
        return torch.cat((clipped, static.expand(labels.shape[0], -1, -1, -1)), -1)
    history = []
    for epoch in range(1, g["epochs"]+1):
        dl, gl, count = 0., 0., 0
        for x, labels in batches:
            x, labels = x.to(device), labels.to(device)
            od.zero_grad(set_to_none=True)
            real = discriminator(x, labels, adj)
            fake = discriminator(generate(labels).detach(), labels, adj)
            dloss = .5*(F.binary_cross_entropy_with_logits(real, torch.ones_like(real)) +
                        F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake)))
            if not torch.isfinite(dloss):
                raise RuntimeError("Non-finite GAN discriminator loss.")
            dloss.backward()
            od.step()
            og.zero_grad(set_to_none=True)
            for p in discriminator.parameters():
                p.requires_grad_(False)
            fake = discriminator(generate(labels), labels, adj)
            gloss = F.binary_cross_entropy_with_logits(fake, torch.ones_like(fake))
            if not torch.isfinite(gloss):
                raise RuntimeError("Non-finite GAN generator loss.")
            gloss.backward()
            og.step()
            for p in discriminator.parameters():
                p.requires_grad_(True)
            count += len(x)
            dl += float(dloss.item())*len(x)
            gl += float(gloss.item())*len(x)
        history.append({"epoch": epoch, "discriminator_loss": dl/count, "generator_loss": gl/count})
    count = max(1, round(len(xtr)*g["augmentation_ratio"]))
    positive = torch.nonzero(ytr.sum(-1)>0).flatten()
    if len(positive) == 0:
        raise ValueError("GAN requires training windows containing positive labels.")
    rng = torch.Generator().manual_seed(seed+2)
    ids = positive[torch.randint(len(positive), (count,), generator=rng)]
    synth_y = ytr[ids].clone()
    generator.eval()
    with torch.no_grad():
        synth_x = torch.cat([generate(synth_y[i:i+t["batch_size"]].to(device)).cpu()
                             for i in range(0, count, t["batch_size"])])
    if not torch.isfinite(synth_x).all():
        raise RuntimeError("Non-finite generated windows.")
    info = {
        "synthetic_snapshots": count, "synthetic_positive_labels": int(synth_y.sum()),
        "synthetic_positive_fraction": float(synth_y.mean()),
        "real_positive_fraction": float(ytr.mean()),
        "dynamic_feature_mean": synth_x[..., :3].mean(dim=(0, 1, 2)).tolist(),
        "dynamic_feature_std": synth_x[..., :3].std(dim=(0, 1, 2), unbiased=False).tolist(),
        "real_dynamic_feature_mean": xtr[..., :3].mean(dim=(0, 1, 2)).tolist(),
        "real_dynamic_feature_std": xtr[..., :3].std(dim=(0, 1, 2), unbiased=False).tolist(),
        "condition_source": "train_only_positive_containing_maps",
        "generator_state": snapshot_state(generator),
        "discriminator_state": snapshot_state(discriminator),
        "history": history,
    }
    return synth_x, synth_y, ids, info


@torch.no_grad()
def predict(model, x, relations, batch_size, device):
    model.eval()
    z = torch.cat([torch.sigmoid(model(x[i:i+batch_size].to(device), *relations)).cpu()
                   for i in range(0, len(x), batch_size)])
    if z.shape != x.shape[:2] or not torch.isfinite(z).all():
        raise RuntimeError("Invalid probability tensor.")
    return z


def fit_sota(model_id, train, val, edges, coordinates, cfg, seed, threads, device_name, progress=None):
    cfg = validate_config(cfg)
    if model_id not in MODEL_IDS or seed not in cfg["seeds"] or threads < 1 or device_name not in ("cpu", "cuda"):
        raise ValueError("Unsupported model, seed, thread count, or device.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no silent CPU fallback.")
    if set(train.storm_id) & set(val.storm_id):
        raise ValueError("Storm leakage between train and validation.")
    device = torch.device("cuda:0" if device_name == "cuda" else "cpu")
    set_seed(seed, threads)
    xtr, xva, scaler = standardize(train.X_raw, val.X_raw)
    ytr, yva = (torch.as_tensor(part.y, dtype=torch.float32) for part in (train, val))
    for x, y in ((xtr, ytr), (xva, yva)):
        if x.shape[:2] != y.shape or not torch.all((y == 0) | (y == 1)) or len(y.unique()) != 2:
            raise ValueError("Expected aligned binary labels with both classes.")
    n, t = cfg["network"], cfg["training"]
    rel = tuple(a.to(device) for a in make_relations(edges, coordinates, n["geo_k"]))
    # Same real-training-label positive-class weight as the Phase 3 STGNN.
    pos_weight = (ytr.numel()-float(ytr.sum()))/float(ytr.sum())
    model_kwargs = {k: v for k, v in n.items() if k != "geo_k"}
    model_kwargs.update(features=xtr.shape[-1], steps=xtr.shape[-2])
    model = build_model(model_id, **model_kwargs).to(device)
    sync(device)
    start = perf_counter()
    aug = None
    if model_id == MODEL_IDS[0]:
        xs, ys, ids, aug = augment_rare_windows(xtr, ytr, rel[0], cfg, seed, device)
        # Retain source training snapshot IDs for augmentation audit, not inputs.
        aug["condition_snapshot_ids"] = [str(train.snapshot_id[i]) for i in ids.tolist()]
        xtr, ytr = torch.cat((xtr, xs)), torch.cat((ytr, ys))
    optimizer = torch.optim.Adam(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    batches = DataLoader(TensorDataset(xtr, ytr), batch_size=t["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(seed), num_workers=0)
    best_ap, best_state, best_epoch, wait = -float("inf"), None, 0, 0
    history = []
    for epoch in range(1, t["epochs"]+1):
        model.train()
        total, count = 0., 0
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            score = model(x, *rel)
            loss = F.binary_cross_entropy_with_logits(score, y, weight=torch.where(y == 1, pos_weight, 1.))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite model loss.")
            loss.backward()
            optimizer.step()
            count += y.numel()
            total += float(loss.item())*y.numel()
        vs = predict(model, xva, rel, t["batch_size"], device)
        vap = float(average_precision_score(yva.numpy().ravel(), vs.numpy().ravel()))
        row = {"epoch": epoch, "train_weighted_bce": total/count,
               "validation_unweighted_bce": float(F.binary_cross_entropy(vs, yva)),
               "validation_average_precision": vap}
        history.append(row)
        if progress:
            progress(row)
        if vap > best_ap+1e-12:
            best_ap, best_state, best_epoch, wait = vap, snapshot_state(model), epoch, 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break
    sync(device)
    fit_seconds = perf_counter()-start
    if best_state is None:
        raise RuntimeError("No validation-selected checkpoint.")
    model.load_state_dict(best_state)
    sync(device)
    start = perf_counter()
    scores = predict(model, xva, rel, t["batch_size"], device).numpy()
    sync(device)
    inference = perf_counter()-start
    artifact = {"model_id": model_id, "doi": DOIS[model_id],
                "state_dict": best_state, "architecture": model_kwargs,
                "scaler_mean": torch.tensor(scaler.mean_), "scaler_scale": torch.tensor(scaler.scale_),
                "electrical": rel[0].cpu(), "geographic": rel[1].cpu(),
                "seed": seed, "best_epoch": best_epoch, "pos_weight": pos_weight}
    augmentation_metadata = None
    if aug is not None:
        artifact["cgan"] = aug
        augmentation_metadata = {k: v for k, v in aug.items()
                                 if k not in ("generator_state", "discriminator_state", "history", "condition_snapshot_ids")}
    return {"scores": scores, "default_threshold": .5, "score_kind": "probability",
            "artifact_type": "torch_state_dict", "artifact": artifact, "history": history,
            "balance_policy": "real-train class weights + train-only conditional GAN" if aug else "real-train class weights only",
            "fit_seconds": fit_seconds, "validation_inference_seconds": inference,
            "graph_runtime": {"device": str(device), "torch_version": str(torch.__version__),
                              "torch_cuda_build": torch.version.cuda,
                              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                              "parameter_count": sum(p.numel() for p in model.parameters()),
                              "best_epoch": best_epoch, "epochs_run": len(history),
                              "training_positive_weight": pos_weight,
                              "augmentation": augmentation_metadata,
                              "deterministic_algorithms_warn_only": True}}
