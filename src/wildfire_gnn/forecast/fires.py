"""Fire detections as a sparse (cell x day) matrix, and causal window sums over it."""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix


def n_days_between(start, end) -> int:
    return (pd.Timestamp(end) - pd.Timestamp(start)).days + 1


def build_fire_matrix(firms: pd.DataFrame, hex_ids: list[str], res: int, start, end,
                      min_confidence: int = 30, require_type: int | None = 0):
    """CSC matrix S[cell, day] = 1 if a (filtered) detection fell in the cell on that day.

    Day 0 is ``start``. Detections outside the grid or the date range are ignored.
    """
    df = firms
    if "confidence" in df:
        df = df[df["confidence"] >= min_confidence]
    if require_type is not None and "type" in df:
        df = df[df["type"] == require_type]
    day = (pd.to_datetime(df["acq_date"]).dt.normalize() - pd.Timestamp(start)).dt.days.to_numpy()
    n_days = n_days_between(start, end)
    index = {h: i for i, h in enumerate(hex_ids)}
    cell = np.array([index.get(h3.latlng_to_cell(la, lo, res), -1)
                     for la, lo in zip(df["latitude"].to_numpy(), df["longitude"].to_numpy())], dtype=np.int64)
    ok = (cell >= 0) & (day >= 0) & (day < n_days)
    S = coo_matrix((np.ones(int(ok.sum()), dtype=np.int32), (cell[ok], day[ok])), shape=(len(hex_ids), n_days)).tocsc()
    S.data[:] = 1  # duplicates were summed; binarise
    return S


def window_sum(S, lo: int, hi: int) -> np.ndarray:
    """Number of fire-days per cell over days lo..hi inclusive (clipped to the matrix)."""
    lo, hi = max(lo, 0), min(hi, S.shape[1] - 1)
    if hi < lo:
        return np.zeros(S.shape[0])
    return np.asarray(S[:, lo:hi + 1].sum(axis=1)).ravel().astype(np.float64)
