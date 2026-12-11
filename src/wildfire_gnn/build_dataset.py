"""Raw rasters/CSV/NetCDF -> ``graph.npz`` on the full contiguous H3 grid.

python -m wildfire_gnn.build_dataset --firms 'data/firms/*.csv' --worldcover 'data/wc/*.tif' \
    --srtm 'data/srtm/*.tif' --era5 data/era5_wind.nc --ndvi data/ndvi_2022.tif --out data/processed/graph.npz

Inputs: SRTM tiles band 1 = elevation (m), band 2 = slope (deg); NDVI = multi-band GeoTIFF with one band
per 16-day composite in time order (see scripts/gee_ndvi_export.py); ERA5 NetCDF with u10/v10.
Layout of x (23 columns): 8 land cover | elevation, slope | wind speed, u, v | 6 NDVI + 4 NDVI summaries.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F
from .graph import build_h3_grid, cell_centres, edge_features, h3_edge_index

LC_CLASSES = [10, 20, 30, 40, 50, 60, 80, 90]


def _first_valid(tifs, lats, lons, band, bad=(0,), label=""):
    """First valid value per point across tiles. Only points inside a tile's bounds are read from it
    (reading outside points one by one was the main cost), and progress is printed."""
    import rasterio
    out = np.full(len(lats), np.nan)
    for k, tif in enumerate(tifs):
        todo = np.isnan(out)
        if not todo.any():
            break
        with rasterio.open(tif) as src:
            b = src.bounds
            inside = todo & (lons >= b.left) & (lons <= b.right) & (lats >= b.bottom) & (lats <= b.top)
            if not inside.any():
                continue
            idx = np.where(inside)[0]
            v = np.array([r[0] for r in src.sample(list(zip(lons[idx], lats[idx])), indexes=band)], dtype=float)
        ok = ~np.isin(v, bad) & ~np.isnan(v)
        out[idx[ok]] = v[ok]
        print(f"  {label} tile {k + 1}/{len(tifs)}: {int(inside.sum())} points, {int((~np.isnan(out)).sum())}/{len(out)} filled", flush=True)
    return out


def _norm(a):
    a = np.asarray(a, dtype=np.float64)
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def build(firms_glob, worldcover_glob, srtm_glob, era5_path, ndvi_path, bbox=(42.0, 46.0, -2.0, 8.0), res=7,
          min_conf=30, year_range=None, require_type=0):
    hex_ids = build_h3_grid(*bbox, res=res)
    lat, lon = cell_centres(hex_ids)
    lc = _first_valid(sorted(glob.glob(worldcover_glob)), lat, lon, 1, label="landcover")
    elev = _first_valid(sorted(glob.glob(srtm_glob)), lat, lon, 1, bad=(), label="elevation")     # sea level (0 m) is valid
    slope = _first_valid(sorted(glob.glob(srtm_glob)), lat, lon, 2, bad=(), label="slope")

    # drop cells with no land-cover value (open sea outside the tiles)
    keep = ~np.isnan(lc) & ~np.isnan(elev)
    hex_ids = [h for h, k in zip(hex_ids, keep) if k]
    lat, lon, lc, elev, slope = lat[keep], lon[keep], lc[keep], elev[keep], np.nan_to_num(slope[keep])

    import xarray as xr
    ds = xr.open_dataset(era5_path)
    names = ("u10", "v10") if "u10" in ds and "v10" in ds else tuple(list(ds.data_vars)[:2])
    u, v = F.era5_at(ds, names[0], names[1], lat, lon)
    speed = np.hypot(u, v)

    print("sampling NDVI bands...", flush=True)
    ndvi = F.sample_raster_bands(ndvi_path, lat, lon)
    F.check_bands_distinct(ndvi)               # fails loudly if the temporal bands are identical
    ndvi = np.where(np.isnan(ndvi), np.nanmedian(ndvi, axis=0, keepdims=True), ndvi)
    nf = F.ndvi_temporal_features(ndvi)

    cols = [(lc == c).astype(np.float32) for c in LC_CLASSES]
    cols += [_norm(elev), _norm(slope), _norm(speed), _norm(u), _norm(v)]
    cols += [_norm(ndvi[:, t]) for t in range(ndvi.shape[1])] + [_norm(nf[k]) for k in nf]
    x = np.column_stack(cols).astype(np.float32)

    firms = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(firms_glob)) if "readme" not in f.lower()])
    firms = firms[(firms.latitude.between(bbox[0], bbox[1])) & (firms.longitude.between(bbox[2], bbox[3]))]
    y = F.label_cells(firms, hex_ids, res, min_confidence=min_conf, year_range=year_range, require_type=require_type)

    ei = h3_edge_index(hex_ids)
    ef = edge_features(lat, lon, elev, u, v, ei)
    ea = np.column_stack([ef["conductance"], ef["wind_align"], ef["slope_grad"], ef["dist_km"]])
    return dict(x=x, y=y, edge_index=ei, edge_attr=ef["conductance"][:, None], edge_attr_full=ea,
                hex_ids=np.array(hex_ids), lat=lat, lon=lon, elevation_m=elev.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--firms", required=True); ap.add_argument("--worldcover", required=True)
    ap.add_argument("--srtm", required=True); ap.add_argument("--era5", required=True)
    ap.add_argument("--ndvi", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=7); ap.add_argument("--min-conf", type=int, default=30)
    a = ap.parse_args()
    d = build(a.firms, a.worldcover, a.srtm, a.era5, a.ndvi, res=a.res, min_conf=a.min_conf)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **d)
    print(f"{len(d['y'])} nodes, {d['edge_index'].shape[1]} edges, {d['x'].shape[1]} features, "
          f"burned {d['y'].mean():.1%} -> {a.out}")


if __name__ == "__main__":
    main()
