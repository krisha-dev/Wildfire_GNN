"""Rare-event evaluation on (cell, day) pairs.

* Pooled AUC-ROC / PR-AUC over all cell-days. Negatives are subsampled (``neg_keep``) and re-weighted by
  1/neg_keep, which keeps the metrics unbiased while using little memory.
* recall@top-k%: on each day that has at least one fire, the share of fire cells that sit in that day's
  top k% of cells by predicted risk, averaged over those days. This is the operational question:
  "if we watch the riskiest k% of the map today, how many of the cells that ignite do we cover?"
  Ties are broken at random.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_scorer(fd, days, score_fn, neg_keep=0.02, seed=0, ks=(0.01, 0.05)) -> dict:
    rng = np.random.default_rng(seed)
    ys, ps, ws = [], [], []
    rec = {k: [] for k in ks}
    n_pos_cells = 0
    for t in days:
        y, p = fd.y(t), np.asarray(score_fn(t), dtype=np.float64)
        pos = np.flatnonzero(y)
        if len(pos):
            order = np.lexsort((rng.random(len(p)), -p))
            rank = np.empty(len(p), dtype=np.int64)
            rank[order] = np.arange(len(p))
            for k in ks:
                rec[k].append(float((rank[pos] < max(1, int(round(k * len(p))))).mean()))
            n_pos_cells += len(pos)
        keep = y | (rng.random(len(y)) < neg_keep)
        ys.append(y[keep]); ps.append(p[keep]); ws.append(np.where(y[keep], 1.0, 1.0 / neg_keep))
    y, p, w = np.concatenate(ys), np.concatenate(ps), np.concatenate(ws)
    ok = y.any() and (~y).any()
    base = float((w * y).sum() / w.sum())
    out = {"auc_roc": float(roc_auc_score(y, p, sample_weight=w)) if ok else float("nan"),
           "pr_auc": float(average_precision_score(y, p, sample_weight=w)) if ok else float("nan"),
           "base_rate": base, "n_days": len(days), "n_days_with_fire": len(rec[ks[0]]), "n_fire_cells": n_pos_cells}
    for k in ks:
        out[f"recall_top{int(k * 100)}pct"] = float(np.mean(rec[k])) if rec[k] else float("nan")
    out["pr_lift"] = out["pr_auc"] / base if base > 0 else float("nan")
    return out
