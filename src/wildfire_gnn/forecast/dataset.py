"""ForecastData: everything needed to build (features at day t, label for days t+1..t+H) for every cell.

Causality rules (tested in tests/test_forecast.py):
  * features at day t use weather and fire detections up to and including day t;
  * the label is "any detection in the cell on days t+1 .. t+H";
  * train/val/test are chronological by year, and any day whose label window reaches into the next
    partition is dropped (``gap``), so no label window straddles a split boundary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from ..graph import edge_geometry
from .fires import window_sum
from .weather import FEATURES as WX

HIST = ["fire30", "fire365", "nbr7"]
GROUPS = {"static": ("static",), "static+history": ("static", "history"),
          "static+weather": ("static", "weather"), "full": ("static", "weather", "history")}


class DynamicEdges:
    """Per-day edge attributes from that day's wind: [conductance, speed-weighted wind alignment, slope]."""

    def __init__(self, lat, lon, elevation_m, edge_index):
        dx, dy, dist = edge_geometry(lat, lon, edge_index)
        self.s = edge_index[0]
        self.ex, self.ey = dx / dist, dy / dist
        self.slope = np.zeros(len(self.s)) if elevation_m is None else \
            (elevation_m[edge_index[1]] - elevation_m[edge_index[0]]) / (dist * 1000.0)

    def attr(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        us, vs = u[self.s], v[self.s]
        sp = np.hypot(us, vs)
        align = (self.ex * us + self.ey * vs) / (sp + 1e-6)
        cond = (align + 1) / 2 * (1 + 0.3 * np.tanh(self.slope / 0.1)) * (1 + 0.2 * np.minimum(sp / 10, 1))
        return np.stack([cond, align * np.minimum(sp / 5, 1), self.slope * 5], 1).astype(np.float32)


class ForecastData:
    def __init__(self, static_x, edge_index, lat, lon, S, weather, start, horizon=7,
                 months=(6, 7, 8, 9), elevation_m=None, min_day=365):
        self.static = np.asarray(static_x, dtype=np.float32)
        self.ei, self.lat, self.lon = edge_index, lat, lon
        self.n = len(self.static)
        self.S, self.W, self.H = S, weather, int(horizon)
        self.cal = pd.date_range(start, periods=S.shape[1])
        self.months = tuple(months)
        self.min_day = min_day
        A = coo_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])), shape=(self.n, self.n)).tocsr()
        self.A, self.deg = A, np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        self.edges = DynamicEdges(lat, lon, elevation_m, edge_index)
        self.mean = self.std = None
        self.col = self._columns()

    # ---- feature layout -------------------------------------------------
    def _columns(self):
        k, w, h = self.static.shape[1], len(WX), len(HIST)
        i = {"static": np.arange(k)}
        i["weather"] = np.arange(k, k + w)
        i["history"] = np.arange(k + w, k + w + h)
        i["season"] = np.arange(k + w + h, k + w + h + 2)
        return i

    def feature_index(self, feature_set="full"):
        parts = [self.col[g] for g in GROUPS[feature_set]]
        if "weather" in GROUPS[feature_set] or "history" in GROUPS[feature_set]:
            parts.append(self.col["season"])
        return np.concatenate(parts)

    def history(self, t):
        f30, f365, f7 = window_sum(self.S, t - 29, t), window_sum(self.S, t - 364, t), window_sum(self.S, t - 6, t)
        return np.stack([np.log1p(f30), np.log1p(f365), (self.A @ (f7 > 0).astype(float)) / self.deg], 1)

    def raw_day(self, t):
        doy = self.cal[t].day_of_year / 365.25 * 2 * np.pi
        season = np.tile([np.sin(doy), np.cos(doy)], (self.n, 1))
        return np.hstack([self.static, self.W.at(t), self.history(t), season]).astype(np.float32)

    def fit_scaler(self, days, n=40, seed=0):
        pick = np.random.default_rng(seed).choice(days, size=min(n, len(days)), replace=False)
        X = np.concatenate([self.raw_day(t) for t in pick])
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        k = self.static.shape[1]
        self.mean[:k], self.std[:k] = 0.0, 1.0  # static columns are already in [0, 1]

    def x_day(self, t, feature_set="full"):
        X = self.raw_day(t)
        if self.mean is not None:
            X = (X - self.mean) / self.std
        return X[:, self.feature_index(feature_set)]

    def wind(self, t):
        w = self.W.at(t)
        from .weather import WIND_U, WIND_V
        return w[:, WIND_U], w[:, WIND_V]

    def y(self, t):
        return window_sum(self.S, t + 1, t + self.H) > 0

    # ---- splits ---------------------------------------------------------
    def days(self, years, stride=1):
        lo, hi = years
        ok = [t for t, d in enumerate(self.cal)
              if lo <= d.year <= hi and d.month in self.months and t >= self.min_day and t + self.H < len(self.cal)]
        return ok[::stride]

    def make_splits(self, train=(2002, 2016), val=(2017, 2019), test=(2020, 2025), stride_train=2, stride_eval=1):
        s = {"train": self.days(train, stride_train), "val": self.days(val, stride_eval), "test": self.days(test, stride_eval)}
        first = {k: self.days(v, 1)[0] for k, v in (("val", val), ("test", test)) if self.days(v, 1)}
        if "val" in first:
            s["train"] = [t for t in s["train"] if t + self.H < first["val"]]
        if "test" in first:
            s["val"] = [t for t in s["val"] if t + self.H < first["test"]]
            s["train"] = [t for t in s["train"] if t + self.H < first["test"]]
        if s["train"] and s["val"] and s["test"]:
            assert max(s["train"]) < min(s["val"]) and max(s["val"]) < min(s["test"]), "splits are not chronological"
        return s
