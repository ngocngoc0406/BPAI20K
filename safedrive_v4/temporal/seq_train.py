"""Per-fold training of the causal sequence models and OOF stream generation (GPU, mixed precision)."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from safedrive_v4.temporal.features import step_channels
from safedrive_v4.temporal.labels import HORIZONS, step_targets
from safedrive_v4.temporal.models import SeqModel, set_seed

DEFAULT = dict(kind="gru", hid=64, crop=100, burn_in=20, epochs=15, batch=64, lr=2e-3, wd=1e-4, loss="bce", ohem=False,
               use_gaps=True, use_comp=True, crops_per_video=2, pos_crops=3, seed=0, stride=2)


def _prep(ids, feats, recs, cfg):
    out = {}
    for v in ids:
        f = feats[v]
        X = step_channels(f, cfg["use_gaps"], cfg["use_comp"])
        y, m = step_targets(f.times, recs[v].label, recs[v].time_of_event)
        lead = (recs[v].time_of_event - f.times) if recs[v].label == 1 and recs[v].time_of_event is not None else np.full(len(f.times), np.inf)
        out[v] = (X, y, m, lead.astype(np.float32))
    return out


def _crops(data, recs, cfg, rng):
    L = cfg["crop"]
    items = []
    for v, (X, y, m, lead) in data.items():
        T = len(X)
        ends = list(rng.integers(min(L, T) - 1, T, cfg["crops_per_video"]))
        if recs[v].label == 1 and np.isfinite(lead).any():
            ok = np.where((lead > 0) & (lead <= 6.0))[0]
            if len(ok):
                ends += list(rng.choice(ok, cfg["pos_crops"]))
        for e in ends:
            items.append((v, int(e)))
    rng.shuffle(items)
    return items


def _batch(items, data, mu, sd, cfg, dev):
    L = cfg["crop"]
    C = next(iter(data.values()))[0].shape[1]
    H = len(HORIZONS)
    xb = np.zeros((len(items), L, C), np.float32)
    yb = np.zeros((len(items), L, H), np.float32)
    mb = np.zeros((len(items), L), np.float32)
    lb = np.full((len(items), L), np.inf, np.float32)
    for i, (v, e) in enumerate(items):
        X, y, m, lead = data[v]
        s = max(0, e - L + 1)
        n = e - s + 1
        xb[i, L - n:] = np.clip((X[s:e + 1] - mu) / sd, -6, 6)
        yb[i, L - n:], mb[i, L - n:], lb[i, L - n:] = y[s:e + 1], m[s:e + 1], lead[s:e + 1]
    mb[:, :cfg["burn_in"]] = 0
    t = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
    return t(xb), t(yb), t(mb), t(lb)


def fit_predict(train_ids, test_ids, feats, recs, cfg: dict, dev="cuda"):
    cfg = {**DEFAULT, **cfg}
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    tr = _prep(train_ids, feats, recs, cfg)
    allX = np.concatenate([X[m] for X, _, m, _ in tr.values()])
    mu, sd = allX.mean(0), allX.std(0) + 1e-3
    Ytr = np.concatenate([y[m] for _, y, m, _ in tr.values()])
    pos_w = torch.tensor(np.clip((1 - Ytr.mean(0)) / np.maximum(Ytr.mean(0), 1e-4), 1, 20), device=dev)
    C = allX.shape[1]
    model = SeqModel(C, len(HORIZONS), cfg["kind"], cfg["hid"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_w)
    hz = torch.tensor(HORIZONS, device=dev)
    for ep in range(cfg["epochs"]):
        model.train()
        items = _crops(tr, recs, cfg, rng)
        for b in range(0, len(items), cfg["batch"]):
            xb, yb, mb, lb = _batch(items[b:b + cfg["batch"]], tr, mu, sd, cfg, dev)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                logit = model(xb)
            loss = bce(logit.float(), yb)                                    # (B, L, H)
            w = mb[..., None].expand_as(loss).clone()
            if cfg["loss"] == "early_anticipation":                           # reward earliness: positive weight 1 + lead / h (1..2)
                lead = lb[..., None].expand_as(loss)                          # (an exp(-max(0, lead - h)) weight is always 1 here,
                w = torch.where(yb > 0, w * (1 + torch.clamp(lead / hz, 0, 1)), w)   # because y_h = 1 implies lead <= h)
            if cfg["ohem"] and ep >= 3:                                       # hard negative mining: up-weight top-10 % negative losses
                negl = torch.where((yb == 0) & (w > 0), loss.detach(), torch.zeros_like(loss))
                thr = torch.quantile(negl[negl > 0].float(), 0.9) if (negl > 0).any() else torch.tensor(1e9, device=dev)
                w = torch.where((yb == 0) & (negl >= thr), w * 3, w)
            loss = (loss * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
    model.eval()
    streams = {h: {} for h in HORIZONS}
    t0, n_steps = time.perf_counter(), 0
    with torch.no_grad():
        for v in test_ids:
            f = feats[v]
            X = np.clip((step_channels(f, cfg["use_gaps"], cfg["use_comp"]) - mu) / sd, -6, 6)
            p = torch.sigmoid(model(torch.from_numpy(X[None]).to(dev)).float())[0].cpu().numpy()
            n_steps += len(X)
            idx = np.arange(0, len(f.times), cfg["stride"])
            for j, h in enumerate(HORIZONS):
                streams[h][v] = {"times": f.times[idx], "score": p[idx, j]}
    ms_per_step = (time.perf_counter() - t0) * 1000 / max(n_steps, 1)
    return streams, dict(n_params=sum(q.numel() for q in model.parameters()), ms_per_step_batch_video=ms_per_step, channels=C)
