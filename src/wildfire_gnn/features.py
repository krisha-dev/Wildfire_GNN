"""Feature extraction helpers: raster sampling, ERA5 wind, FIRMS labels, QA checks."""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd


def sample_raster_bands(tif_path: str, lats: np.ndarray, lons: np.ndarray, nodata_range=(-1.0, 1.0)) -> np.ndarray:
    """Sample **every band** of a GeoTIFF at the given points. Returns (n_points, n_bands).

    Bug fixed vs the original notebook: it looped ``for band_idx in range(1, n_bands + 1)`` but
    called ``src.sample(coords)`` without ``indexes=band_idx``, so each iteration returned band 1.
    All six "NDVI timesteps" were therefore identical, regardless of how the GEE export was sorted.
    """
    import rasterio

    coords = list(zip(lons, lats))
    with rasterio.open(tif_path) as src:
        arr = np.array(list(src.sample(coords, indexes=list(range(1, src.count + 1)))), dtype=np.float32)
        nodata = src.nodata
    if nodata is not None:
        arr = np.where(arr == nodata, np.nan, arr)
    lo, hi = nodata_range
    arr = np.where((arr < lo) | (arr > hi), np.nan, arr)
    return arr


def check_bands_distinct(ts: np.ndarray, min_std: float = 1e-4) -> None:
    """Raise if a (nodes x timesteps) array has (near) identical columns - the NDVI bug signature."""
    if ts.shape[1] < 2:
        return
    cols = np.nan_to_num(ts)
    per_node_std = cols.std(axis=1)
    if float(per_node_std.mean()) < min_std:
        raise ValueError("All time steps are (nearly) identical; the temporal features carry no signal. "
                         "Check band indexing and the export's time sorting.")
    for i in range(ts.shape[1] - 1):
        if np.allclose(cols[:, i], cols[:, i + 1], equal_nan=True):
            raise ValueError(f"time steps {i} and {i + 1} are identical")


def ndvi_temporal_features(ts: np.ndarray) -> dict[str, np.ndarray]:
    """Summary statistics of a (nodes x T) NDVI series: mean, linear trend, acceleration, stress fraction."""
    ts = np.where(np.isnan(ts), np.nanmedian(ts, axis=0, keepdims=True), ts)
    T = ts.shape[1]
    t = np.arange(T) - (T - 1) / 2.0
    trend = (ts * t).sum(1) / (t ** 2).sum()
    accel = np.diff(ts, 2, axis=1).mean(1) if T >= 3 else np.zeros(len(ts))
    thr = np.nanpercentile(ts, 20)
    return {"ndvi_mean": ts.mean(1), "ndvi_trend": trend, "ndvi_accel": accel,
            "ndvi_stress_frac": (ts < thr).mean(1)}


def era5_at(ds, var_u: str, var_v: str, lats: np.ndarray, lons: np.ndarray, time_dim: str | None = None):
    """Vectorised nearest-grid-cell lookup of the time-mean wind (replaces a per-row Python loop)."""
    import xarray as xr

    if time_dim is None:
        time_dim = "valid_time" if "valid_time" in ds.dims else "time"
    u, v = ds[var_u], ds[var_v]
    if time_dim in u.dims:
        u, v = u.mean(time_dim), v.mean(time_dim)
    pts = dict(latitude=xr.DataArray(lats, dims="p"), longitude=xr.DataArray(lons, dims="p"))
    return u.sel(**pts, method="nearest").values, v.sel(**pts, method="nearest").values


def label_cells(firms: pd.DataFrame, hex_ids: list[str], res: int, min_confidence: int = 30,
                require_type: int | None = 0, year_range: tuple[int, int] | None = None) -> np.ndarray:
    """Binary burned label per cell from FIRMS detections.

    ``require_type=0`` keeps presumed-vegetation fires (FIRMS ``type`` column, when present);
    ``min_confidence`` filters low-confidence detections. ``year_range`` restricts labels in time,
    which is how a chronological split is built later.
    """
    df = firms
    if "confidence" in df:
        df = df[df["confidence"] >= min_confidence]
    if require_type is not None and "type" in df:
        df = df[df["type"] == require_type]
    if year_range is not None:
        yrs = pd.to_datetime(df["acq_date"]).dt.year
        df = df[(yrs >= year_range[0]) & (yrs <= year_range[1])]
    cells = {h3.latlng_to_cell(la, lo, res) for la, lo in zip(df["latitude"].values, df["longitude"].values)}
    return np.fromiter((h in cells for h in hex_ids), dtype=np.int64, count=len(hex_ids))
