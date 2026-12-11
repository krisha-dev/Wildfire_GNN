# Next-7-day fire forecast (v0.3, in progress)

## What it predicts
For every land H3 cell and every summer day *t*: **P(at least one fire detection in the cell on days t+1 ... t+7)**,
given weather and fire history known by the end of day *t*. This replaces the original "has this cell ever burned
in 25 years" label, which was not tied to any date.

## Inputs
| Group | Features | Source |
|---|---|---|
| Static (10) | 8 land-cover indicators, elevation, slope | existing `graph.npz` (WorldCover, SRTM) |
| Weather (13), per day | max temp, vapour-pressure deficit, relative humidity, wind speed/u/v, rain today, rain over 3/7/30 days, days since >=1 mm rain, 7-day mean max temp and VPD | daily ERA5 via `scripts/cds_download_daily.py` |
| Fire history (3) | detections in the cell in the last 30 / 365 days (log), share of neighbours with a detection in the last 7 days | FIRMS |
| Season (2) | sin/cos of day of year | calendar |

The 2022 NDVI columns and the long-term-mean wind columns of `graph.npz` are **not** used: they are not dated to the
forecast day. Dynamic NDVI and an official Fire Weather Index are the next data upgrades.

## Evaluation rules (all enforced by tests in `tests/test_forecast.py`)
* Features at day *t* use only days <= *t*; the label uses only days > *t*.
* Chronological split by year (default train 2002-2016, val 2017-2019, test 2020-2025). Any day whose 7-day label
  window reaches into the next partition is dropped.
* Metrics on (cell, day) pairs: pooled AUC-ROC and PR-AUC (negatives subsampled and re-weighted), PR lift over the base
  rate, and **recall in the top 1% / 5% of cells per day** (what share of the cells that ignite sit in the riskiest
  k% of the map that day). Ties are broken at random.

## Models compared
`climatology (seasonal)` (cell frequency in training years x month factor) and `persistence` (recent fires) as baselines;
gradient boosting with feature sets `static+history` (no weather), `static+weather`, `full`; snapshot GNNs
(one full-graph pass per day) GraphSAGE, GAT without edge features, and GAT with **daily wind/slope edge attributes**
(so the physics edges now change every day, which they could not before).
The key questions: does weather beat climatology, and does the graph beat gradient boosting?

## Known limits
* FIRMS detections include non-wildfire heat sources (agricultural and prescribed burns, industry); `type == 0` and
  confidence >= 30 reduce but do not remove this.
* MODIS ~1 km pixels vs ~5 km2 cells; one overpass window per day.
* Fires are rare (a small fraction of a percent of cell-days), so absolute precision stays low; read lift and top-k recall.
* The weather is reanalysis (observed), not a forecast. A real forecaster would use forecast weather for days t+1..t+7.
* Synthetic tests prove the pipeline is leak-free and can learn a planted signal; they say nothing about real skill.

## Run
```bash
# weather: two hourly ERA5 requests per year (the daily-statistics dataset only allows one queued request at a time)
bash scripts/run_parallel_download.sh        # needs a CDS account/key; takes hours; writes era5_daily.nc
python -m wildfire_gnn.forecast.run --graph graph.npz --firms 'data/firms/*.csv' --weather era5_daily.nc \
    --srtm 'data/srtm/*.tif' --out results/forecast.json
```
`scripts/cds_download_daily.py` is the slower daily-statistics alternative (one request at a time, ~12 minutes each).
Kaggle: `notebooks/kaggle_forecast_runner.ipynb`.
