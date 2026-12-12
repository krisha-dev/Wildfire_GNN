"""Daily weather -> per-day fire-weather features, computed from past data only.

Expected NetCDF variables (one value per day and grid point; see scripts/cds_download_daily.py):
    tmax  daily maximum 2 m temperature   (K or degC)
    d2m   daily mean 2 m dewpoint         (K or degC)
    u10, v10  daily mean 10 m wind        (m/s, east / north)
    tp    daily total precipitation       (m or mm)
Every derived feature at day t uses days <= t only (rolling sums look backwards).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["tmax", "vpd", "rh", "wind", "u", "v", "precip", "precip3", "precip7", "precip30",
            "dry_days", "tmax7", "vpd7"]
WIND_U, WIND_V = FEATURES.index("u"), FEATURES.index("v")


def sat_vapour_pressure_kpa(t_c):
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def _rolling_sum(a: np.ndarray, w: int) -> np.ndarray:
    cs = np.cumsum(a, axis=0, dtype=np.float64)
    out = cs.copy()
    out[w:] = cs[w:] - cs[:-w]
    return out.astype(np.float32)


def derive_features(tmax, d2m, u, v, tp) -> np.ndarray:
    """(T, Y, X) raw fields -> (T, Y, X, F) features. Causal in time."""
    if np.nanmean(tmax) > 200:  # Kelvin
        tmax, d2m = tmax - 273.15, d2m - 273.15
    if np.nanmax(tp) < 1.5:     # metres -> mm
        tp = tp * 1000.0
    tmax, d2m, u, v, tp = (np.nan_to_num(a, nan=float(np.nanmean(a))) for a in (tmax, d2m, u, v, tp))
    tp = np.maximum(tp, 0.0)
    es, ea = sat_vapour_pressure_kpa(tmax), sat_vapour_pressure_kpa(np.minimum(d2m, tmax))
    vpd = np.maximum(es - ea, 0.0)
    rh = 100.0 * ea / es
    dry = np.zeros_like(tp)
    cur = np.full(tp.shape[1:], 30.0, dtype=np.float32)
    for i in range(tp.shape[0]):
        cur = np.where(tp[i] >= 1.0, 0.0, np.minimum(cur + 1.0, 60.0)).astype(np.float32)
        dry[i] = cur
    feats = [tmax, vpd, rh, np.hypot(u, v), u, v, tp, _rolling_sum(tp, 3), _rolling_sum(tp, 7),
             _rolling_sum(tp, 30), dry, _rolling_sum(tmax, 7) / 7.0, _rolling_sum(vpd, 7) / 7.0]
    return np.stack(feats, axis=-1).astype(np.float32)


class DailyWeather:
    """Per-day features at every cell (nearest weather grid point)."""

    def __init__(self, ds, cell_lat: np.ndarray, cell_lon: np.ndarray, start, end):
        time = "time" if "time" in ds.dims else "valid_time"
        lat_n = "latitude" if "latitude" in ds.dims else "lat"
        lon_n = "longitude" if "longitude" in ds.dims else "lon"
        ds = ds.sel({time: slice(str(start), str(end))})
        got = pd.to_datetime(ds[time].values).normalize()
        want = pd.date_range(start, end, freq="D")
        if not got.isin(want).all() or got.duplicated().any():
            raise ValueError(f"weather has days outside {start}..{end} or duplicates")
        if len(got) < len(want):  # seasonal file (e.g. Apr-Sep only): missing days become NaN, then filled with the mean
            print(f"weather covers {len(got)} of {len(want)} days; the rest are filled (use months that sit inside covered seasons)")
            ds = ds.assign_coords({time: got}).reindex({time: want})
        grid = lambda n: ds[n].transpose(time, lat_n, lon_n).values.astype(np.float32)
        stack = derive_features(grid("tmax"), grid("d2m"), grid("u10"), grid("v10"), grid("tp"))
        T, Y, X, F = stack.shape
        self.stack = stack.reshape(T, Y * X, F)
        glat, glon = ds[lat_n].values, ds[lon_n].values
        iy = np.abs(glat[None, :] - cell_lat[:, None]).argmin(1)
        ix = np.abs(glon[None, :] - cell_lon[:, None]).argmin(1)
        self.flat = (iy * X + ix).astype(np.int64)
        self.n_days = T

    def at(self, t: int) -> np.ndarray:
        """(n_cells, F) features for day index t."""
        return self.stack[t][self.flat]
