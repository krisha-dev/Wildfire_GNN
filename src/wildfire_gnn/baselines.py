"""Non-neural / non-graph baselines. Each returns (val_prob, test_prob)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


def neighbour_mean(x: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    """Mean of neighbour features (a 'spatial lag'). Lets a tabular model see local context."""
    n = x.shape[0]
    A = coo_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    return (A @ x) / np.maximum(deg, 1)[:, None]


def _fit_predict(model, X, y, masks):
    model.fit(X[masks["train"]], y[masks["train"]])
    return {k: model.predict_proba(X[masks[k]])[:, 1] for k in ("val", "test")}


def logistic_regression(X, y, masks, seed=0, **_):
    m = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    return _fit_predict(m, X, y, masks)


def gbm(X, y, masks, seed=0, **_):
    """Gradient-boosted trees (scikit-learn HistGradientBoosting; same family as LightGBM/XGBoost,
    no extra native dependency)."""
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                       min_samples_leaf=20, l2_regularization=1.0,
                                       class_weight="balanced", early_stopping=False, random_state=seed)
    return _fit_predict(m, X, y, masks)


def gbm_spatial_lag(X, y, masks, edge_index=None, seed=0, **_):
    """Strongest non-GNN comparison: GBM on [own features | mean of neighbour features]."""
    Xl = np.hstack([X, neighbour_mean(X, edge_index)])
    return gbm(Xl, y, masks, seed=seed)


TABULAR = {"logreg": logistic_regression, "gbm": gbm, "gbm_lag": gbm_spatial_lag}
