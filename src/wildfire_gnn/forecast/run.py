"""python -m wildfire_gnn.forecast.run --graph graph.npz --firms 'data/firms/*.csv' --weather era5_daily.nc --srtm 'data/srtm/*.tif' --out results/forecast.json"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import ForecastData
from .evaluate import evaluate_scorer
from .fires import build_fire_matrix
from .models import climatology_scorer, gbm_scorer, gnn_scorer, persistence_scorer
from .weather import DailyWeather


def build_forecast_data(graph_npz, firms_glob, weather_nc, srtm_glob=None, start="2001-01-01", end="2025-12-31",
                        horizon=7, months=(6, 7, 8, 9), res=7, min_conf=30, static_cols=10) -> ForecastData:
    import xarray as xr
    g = np.load(graph_npz, allow_pickle=True)
    hex_ids, lat, lon = [str(h) for h in g["hex_ids"]], g["lat"], g["lon"]
    elev = g["elevation_m"] if "elevation_m" in g.files else None
    if elev is None and srtm_glob:
        from ..build_dataset import _first_valid
        elev = np.nan_to_num(_first_valid(sorted(glob.glob(srtm_glob)), lat, lon, 1, bad=(), label="elevation"))
    firms = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(firms_glob)) if "readme" not in f.lower()])
    S = build_fire_matrix(firms, hex_ids, res, start, end, min_confidence=min_conf)
    W = DailyWeather(xr.open_dataset(weather_nc), lat, lon, start, end)
    # static columns of graph.npz: 8 land cover + elevation + slope (the NDVI/wind columns are not time-varying)
    return ForecastData(g["x"][:, :static_cols], g["edge_index"], lat, lon, S, W, start, horizon, months, elev)


def _summ(rows):
    return {k: {"mean": float(np.nanmean([r[k] for r in rows])), "std": float(np.nanstd([r[k] for r in rows]))}
            for k in rows[0]}


def run_forecast(fd: ForecastData, splits=None, gbm_seeds=(0, 1, 2), gnn_seeds=(0, 1), gnn_models=("sage", "gat_noedge", "gat"),
                 epochs=8, out_path=None, split_kw=None, verbose=True) -> dict:
    splits = splits or fd.make_splits(**(split_kw or {}))
    fd.fit_scaler(splits["train"])
    test = splits["test"]
    res = {"horizon_days": fd.H, "months": list(fd.months), "n_cells": fd.n,
           "n_days": {k: len(v) for k, v in splits.items()},
           "years": {k: [fd.cal[v[0]].year, fd.cal[v[-1]].year] for k, v in splits.items() if v}, "models": {}}

    def record(name, rows, t0, params=None):
        res["models"][name] = {"test": _summ(rows), "n_params": params, "seconds": round(time.time() - t0, 1)}
        if verbose:
            r = res["models"][name]["test"]
            print(f"  {name:28s} AUC {r['auc_roc']['mean']:.3f}  PR {r['pr_auc']['mean']:.4f} (lift {r['pr_lift']['mean']:.1f}x)  "
                  f"top1% {r['recall_top1pct']['mean']:.3f}  top5% {r['recall_top5pct']['mean']:.3f}", flush=True)

    t0 = time.time()
    record("climatology (seasonal)", [evaluate_scorer(fd, test, climatology_scorer(fd, splits["train"]))], t0)
    t0 = time.time()
    record("persistence (recent fires)", [evaluate_scorer(fd, test, persistence_scorer(fd))], t0)
    for fs in ("static+history", "static+weather", "full"):
        t0 = time.time()
        record(f"gbm [{fs}]", [evaluate_scorer(fd, test, gbm_scorer(fd, splits["train"], fs, seed=s)) for s in gbm_seeds], t0)
    for name in gnn_models:
        t0, rows, params = time.time(), [], None
        for s in gnn_seeds:
            sc, params = gnn_scorer(fd, splits, name, "full", seed=s, epochs=epochs, verbose=verbose)
            rows.append(evaluate_scorer(fd, test, sc))
        record(f"gnn {name} [full]", rows, t0, params)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True); ap.add_argument("--firms", required=True)
    ap.add_argument("--weather", required=True); ap.add_argument("--srtm", default=None)
    ap.add_argument("--start", default="2001-01-01"); ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--months", type=int, nargs="*", default=[6, 7, 8, 9])
    ap.add_argument("--gbm-seeds", type=int, default=3); ap.add_argument("--gnn-seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--stride-train", type=int, default=3)
    ap.add_argument("--models", nargs="*", default=["sage", "gat_noedge", "gat"])
    ap.add_argument("--train", type=int, nargs=2, default=[2002, 2016]); ap.add_argument("--val", type=int, nargs=2, default=[2017, 2019])
    ap.add_argument("--test", type=int, nargs=2, default=[2020, 2025], help="first/last year of each split")
    ap.add_argument("--out", default="results/forecast.json")
    a = ap.parse_args()
    fd = build_forecast_data(a.graph, a.firms, a.weather, a.srtm, a.start, a.end, a.horizon, tuple(a.months))
    sp = fd.make_splits(train=tuple(a.train), val=tuple(a.val), test=tuple(a.test), stride_train=a.stride_train)
    print({k: len(v) for k, v in sp.items()}, "days;", "fire-cells/day (train):",
          round(float(np.mean([fd.y(t).sum() for t in sp["train"][::10]])), 1))
    run_forecast(fd, sp, tuple(range(a.gbm_seeds)), tuple(range(a.gnn_seeds)), tuple(a.models), a.epochs, a.out)


if __name__ == "__main__":
    main()
