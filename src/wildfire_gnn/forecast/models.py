"""Scorers: each maps a day index t -> risk score per cell. Trained only on the training days."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

from ..models import build_model
from .evaluate import evaluate_scorer
from .fires import window_sum


# ---- baselines that need no weather -----------------------------------------------------------
def climatology_scorer(fd, train_days):
    """Seasonal climatology: cell fire frequency in training years (smoothed over neighbours) x month factor."""
    hits = np.zeros(fd.n)
    month_hits = np.zeros(13)
    for t in train_days:
        y = fd.y(t)
        hits += y
        month_hits[fd.cal[t].month] += y.sum()
    rate = hits / max(len(train_days), 1)
    rate = 0.5 * rate + 0.5 * (fd.A @ rate) / fd.deg
    month_mult = (month_hits + 1.0) / (month_hits[list(fd.months)].mean() + 1.0)
    return lambda t: rate * month_mult[fd.cal[t].month]


def persistence_scorer(fd):
    """Recent-fire heuristic: fires in the cell over 30 days plus fires next door over 7 days."""
    return lambda t: fd.history(t)[:, 0] + 0.5 * fd.history(t)[:, 2]


# ---- gradient boosting --------------------------------------------------------------------------
def gbm_scorer(fd, train_days, feature_set="full", seed=0, neg_rate=0.01, max_iter=300):
    """Trained on every positive cell-day plus a random ``neg_rate`` of negatives. Subsampling negatives
    shifts the probabilities by a constant odds factor, which does not change the ranking."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for t in train_days:
        y = fd.y(t)
        keep = y | (rng.random(fd.n) < neg_rate)
        Xs.append(fd.x_day(t, feature_set)[keep]); ys.append(y[keep])
    X, y = np.concatenate(Xs), np.concatenate(ys)
    m = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                                       l2_regularization=1.0, early_stopping=False, random_state=seed)
    m.fit(X, y)
    return lambda t: m.predict_proba(fd.x_day(t, feature_set))[:, 1]


# ---- snapshot GNN ------------------------------------------------------------------------------
def _device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def gnn_scorer(fd, splits, name="sage", feature_set="full", seed=0, epochs=12, lr=3e-3, pos_weight=30.0,
               patience=3, dynamic_edges=True, model_kw=None, val_every_stride=2, verbose=True):
    """One full-graph forward pass per day. Early stopping on validation PR-AUC; returns the best-epoch scorer."""
    dev = _device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ei = torch.tensor(fd.ei, dtype=torch.long, device=dev)
    uses_edges = name in ("gat", "gatv2")
    kw = dict(model_kw or {})
    if uses_edges:
        kw.setdefault("edge_dim", 3)
    in_dim = len(fd.feature_index(feature_set))
    model = build_model(name, in_dim=in_dim, **kw).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    w = torch.tensor([1.0, pos_weight], device=dev)

    def tensors(t, with_y=False):
        x = torch.tensor(fd.x_day(t, feature_set), device=dev)
        ea = None
        if uses_edges:
            u, v = fd.wind(t) if dynamic_edges else (np.zeros(fd.n), np.zeros(fd.n))
            ea = torch.tensor(fd.edges.attr(u, v), device=dev)
        return x, ea

    def scorer_from(model_):
        def f(t):
            model_.eval()
            with torch.no_grad():
                x, ea = tensors(t)
                return torch.softmax(model_(x, ei, ea), 1)[:, 1].cpu().numpy()
        return f

    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(splits["train"])
        tot = 0.0
        for t in order:
            x, ea = tensors(t)
            y = torch.tensor(fd.y(t).astype(np.int64), device=dev)
            opt.zero_grad()
            loss = F.cross_entropy(model(x, ei, ea), y, weight=w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
        score = evaluate_scorer(fd, splits["val"][::val_every_stride], scorer_from(model), neg_keep=0.05)["pr_auc"]
        if verbose:
            print(f"    [{name}/{feature_set}] epoch {ep + 1}: loss {tot / len(order):.4f}  val PR-AUC {score:.4f}", flush=True)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return scorer_from(model), int(sum(p.numel() for p in model.parameters()))
