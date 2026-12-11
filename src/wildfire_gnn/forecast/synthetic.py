"""Synthetic world for tests: real H3 cells, daily weather in ERA5 units, fires planted to depend on weather."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from scipy.sparse import coo_matrix

from ..synthetic import make_synthetic
from .dataset import ForecastData
from .weather import DailyWeather, derive_features, FEATURES


def make_world(seed=0, start="2001-01-01", end="2012-12-31", horizon=7, base=-7.2, signal=True):
    rng = np.random.default_rng(seed)
    g = make_synthetic(seed=seed, res=6, bbox=(43.0, 44.0, 3.0, 5.0))
    lat, lon, n = g["lat"], g["lon"], len(g["y"])
    cal = pd.date_range(start, end, freq="D")
    T = len(cal)
    glat, glon = np.arange(42.75, 44.3, 0.25), np.arange(2.75, 5.3, 0.25)
    Y, X = len(glat), len(glon)
    doy = cal.day_of_year.values / 365.25 * 2 * np.pi
    anom = np.zeros(T); 
    for i in range(1, T):
        anom[i] = 0.8 * anom[i - 1] + rng.normal(0, 2.0)          # persistent heat anomalies
    tmax_c = 18 - 9 * np.cos(doy) + anom                           # peaks in summer
    grid_off = rng.normal(0, 0.7, (Y, X))
    tmax = tmax_c[:, None, None] + grid_off[None]
    d2m = tmax - 12 + rng.normal(0, 3, (T, Y, X)) - 4 * np.sin(doy)[:, None, None] * 0
    wet = rng.random((T, 1, 1)) < 0.25
    tp = np.where(wet, rng.exponential(5.0, (T, 1, 1)), 0.0) * np.ones((T, Y, X)) / 1000.0   # metres
    u = rng.normal(2, 3, (T, 1, 1)) + np.zeros((T, Y, X)); v = rng.normal(0, 3, (T, 1, 1)) + np.zeros((T, Y, X))
    ds = xr.Dataset({k: (("time", "latitude", "longitude"), a.astype(np.float32)) for k, a in
                     dict(tmax=tmax + 273.15, d2m=d2m + 273.15, u10=u, v10=v, tp=tp).items()},
                    coords={"time": cal, "latitude": glat, "longitude": glon})
    W = DailyWeather(ds, lat, lon, start, end)

    # planted fire process: depends on susceptibility, vapour-pressure deficit and days since rain
    vpd = W.stack[:, :, FEATURES.index("vpd")][:, W.flat]
    dry = W.stack[:, :, FEATURES.index("dry_days")][:, W.flat]
    z = lambda a: (a - a.mean()) / a.std()
    susc = g["x"][:, 0]
    logit = base + 1.3 * susc[None] + (1.0 * z(vpd) + 0.6 * z(dry) if signal else 0)
    summer = np.isin(cal.month, (6, 7, 8, 9))[:, None]
    p = np.where(summer, 1 / (1 + np.exp(-logit)), 1e-6)
    fire = rng.random((T, n)) < p                                   # fire occurs on day t in cell
    ti, ci = np.nonzero(fire)
    S = coo_matrix((np.ones(len(ti), dtype=np.int32), (ci, ti)), shape=(n, T)).tocsc()
    fd = ForecastData(g["x"], g["edge_index"], lat, lon, S, W, start, horizon=horizon, elevation_m=g["x"][:, 2] * 500)
    return fd, ds
