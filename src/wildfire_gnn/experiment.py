"""Multi-seed experiment runner: every model, same split, mean +- std, test touched once.

Protocol
--------
* The data split is fixed per run (``split_seed``); only model initialisation varies per seed.
* The best epoch (early stopping) is picked on **validation PR-AUC / AUC**, never on test.
* The F1 threshold is picked on validation and applied unchanged to test.
* No seed search: all seeds are reported.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import baselines, metrics
from .models import build_model
from .splits import make_split

GNN_NAMES = ("mlp", "gcn", "sage", "gat_noedge", "gat", "gatv2")


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_gnn(name, data, masks, seed, epochs=600, patience=40, lr=5e-3, weight_decay=1e-4,
              eval_every=5, model_kw=None, device=None):
    device = device or _device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    x = torch.tensor(np.nan_to_num(data["x"]), dtype=torch.float, device=device)
    ei = torch.tensor(data["edge_index"], dtype=torch.long, device=device)
    ea = torch.tensor(data["edge_attr"], dtype=torch.float, device=device)
    if ea.ndim == 1:
        ea = ea[:, None]
    y = torch.tensor(data["y"], dtype=torch.long, device=device)
    m = {k: torch.tensor(v, device=device) for k, v in masks.items()}

    kw = dict(model_kw or {})
    if name in ("gat", "gatv2"):
        kw.setdefault("edge_dim", ea.shape[1])
    model = build_model(name, in_dim=x.shape[1], **kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    n_pos = int(y[m["train"]].sum())
    w = torch.tensor([1.0, (m["train"].sum().item() - n_pos) / max(n_pos, 1)], device=device)
    y_np = data["y"]

    best, best_state, bad = -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, ei, ea)[m["train"]], y[m["train"]], weight=w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if epoch % eval_every == 0:
            model.eval()
            with torch.no_grad():
                p = torch.softmax(model(x, ei, ea), 1)[:, 1].cpu().numpy()
            score = metrics.evaluate(y_np[masks["val"]], p[masks["val"]], 0.5)["pr_auc"]
            if score > best:
                best, bad = score, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.softmax(model(x, ei, ea), 1)[:, 1].cpu().numpy()
    return {k: p[masks[k]] for k in ("val", "test")}, model.n_params(), epoch + 1


def _summarise(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))} for k in keys}


def run_experiment(data: dict, split_mode="spatial", models=("logreg", "gbm", "gbm_lag", "mlp", "gcn", "sage",
                   "gat_noedge", "gat"), seeds=(0, 1, 2, 3, 4), split_seed=42, split_kw=None, train_kw=None,
                   out_path: str | Path | None = None) -> dict:
    y = data["y"]
    masks = make_split(split_mode, data["hex_ids"], y, data["edge_index"], seed=split_seed, **(split_kw or {}))
    result = {
        "split": split_mode,
        "n_nodes": int(len(y)), "n_edges": int(data["edge_index"].shape[1]),
        "n_features": int(data["x"].shape[1]), "base_rate": float(y.mean()),
        "n_train": int(masks["train"].sum()), "n_val": int(masks["val"].sum()), "n_test": int(masks["test"].sum()),
        "seeds": list(seeds), "models": {},
    }
    X = np.nan_to_num(data["x"])
    for name in models:
        rows, params, t0 = [], None, time.time()
        for s in seeds:
            if name in baselines.TABULAR:
                probs = baselines.TABULAR[name](X, y, masks, seed=s, edge_index=data["edge_index"])
            else:
                probs, params, _ = train_gnn(name, data, masks, s, **(train_kw or {}))
            thr = metrics.best_f1_threshold(y[masks["val"]], probs["val"])      # threshold from VAL
            rows.append(metrics.evaluate(y[masks["test"]], probs["test"], thr))  # TEST evaluated once
        result["models"][name] = {"test": _summarise(rows), "n_params": params, "seconds": round(time.time() - t0, 1)}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2))
    return result
