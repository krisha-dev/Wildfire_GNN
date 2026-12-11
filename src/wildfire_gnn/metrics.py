"""Evaluation metrics for a rare-event, probabilistic risk model.

AUC-ROC alone flatters rare-event models, so PR-AUC, recall in the top-k% highest-risk cells,
Brier score and calibration error are reported too. The decision threshold must be chosen on
validation data only and then applied unchanged to test.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1))]) if len(thr) else 0.5


def recall_at_top_k(y: np.ndarray, p: np.ndarray, frac: float) -> float:
    """Share of all positives captured by flagging the top ``frac`` of cells by predicted risk."""
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / max(y.sum(), 1))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = ids == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    yhat = (p >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    return {
        "auc_roc": float(roc_auc_score(y, p)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "base_rate": float(y.mean()),
        "recall_top5": recall_at_top_k(y, p, 0.05),
        "recall_top10": recall_at_top_k(y, p, 0.10),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "threshold": float(threshold),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
    }
