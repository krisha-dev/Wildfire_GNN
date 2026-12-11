# Phase 1: correctness fixes

Everything below is covered by `tests/test_phase1.py` (`pytest -q`, runs on synthetic data in seconds).

## Problems found in the original pipeline and what replaced them

| # | Problem (original notebook) | Fix (module) |
|---|---|---|
| 1 | **Sparse, non-contiguous graph.** Nodes were created by sampling the bbox every 0.1 deg (41 x 101 = ~4,040 points, ~8-11 km apart) and keeping the unique res-7 H3 cells hit. The full res-7 grid over the study area has **71,268 cells**, so the graph kept ~5.7 % of them. Fires in the other ~94 % of cells were never labelled. | `graph.build_h3_grid` fills the bbox with `polygon_to_cells`. |
| 2 | **Edges were not H3 neighbours.** k=7 nearest neighbours on raw lat/lon *degrees* (anisotropic: 1 deg lon ~ 78 km vs 1 deg lat ~ 111 km at 45N), so edges connected cells ~8-11 km apart and were skewed. | `graph.h3_edge_index` uses real `grid_ring(cell, 1)`; test asserts every edge has `grid_distance == 1` and uniform edge length. |
| 3 | **Edge physics used lat/lon degrees** for direction and a *slope-magnitude difference* as "upslope". | `graph.edge_features`: cos(lat)-corrected km geometry, wind alignment as cosine, true elevation rise/run. Also returns the components (`wind_align`, `slope_grad`, `dist_km`) as an optional multi-dim edge attribute. |
| 4 | **NDVI "six timesteps" were identical.** The README blames unsorted GEE export, but the extraction loop in the notebook called `src.sample(coords)` once per band *without `indexes=band_idx`*, so every iteration returned band 1. Even a perfectly sorted export would produce six identical columns. | `features.sample_raster_bands` samples all bands; `features.check_bands_distinct` raises on the bug's signature; `scripts/gee_ndvi_export.py` also sorts and names bands and saves their dates. |
| 5 | **Optimistic random split.** A random node split leaves almost every test node with a training neighbour. | `splits.spatial_block_split`: whole H3 parent blocks per partition + optional k-hop buffer. A test shows random ~>90 % vs spatial <50 % of test nodes touching a train node. |
| 6 | **Seed search** (13 seeds, best chosen) and single-run numbers. | `experiment.run_experiment`: fixed split, all seeds reported as mean +- std; early stopping and the F1 threshold both selected on validation only; test evaluated once. |
| 7 | **Missing baselines.** GraphSAGE did not exist in either notebook; the CNN lived only in the exploratory notebook on a different setup. | `models.py` (MLP, GCN, GraphSAGE, GAT without/with edge attr, GATv2) and `baselines.py` (logistic regression, gradient boosting, gradient boosting + neighbour-mean "spatial lag"). Same split, same protocol. |
| 8 | **Metrics.** AUC/F1 only, threshold tuned alongside test. | `metrics.py`: AUC-ROC, PR-AUC, recall in top 5/10 % of cells, Brier, ECE, F1 at a validation-chosen threshold. |
| 9 | **Oversized model.** ~1.35M parameters for ~2.4k labelled nodes. | Default GAT is 3 layers x 32 x 4 heads; widths are arguments. |
| 10 | **Label filtering.** Only `confidence >= 30`. | `features.label_cells` also filters FIRMS `type` and supports a year window. |

## Still to verify / not done in Phase 1 (needs your data)

* **The published numbers (0.8142 AUC, GraphSAGE 0.7315, CNN 0.6680, LR 0.5824) are not reproduced here** because the
  raw FIRMS/WorldCover/SRTM/ERA5/NDVI files are not in the repo. The saved notebook output shows test AUC 0.7907
  (val 0.8062) and LR 0.6987. Run the pipeline below and replace the README table with `results/*.json`.
* The graph is now ~71k nodes instead of 4,040, so all numbers will change. That is expected.
* WorldCover is still sampled at the cell centre (one 10 m pixel for a 5 km2 cell). Land-cover *fractions* per cell
  (zonal statistics) are the next data-quality fix (Phase 2).

## How to run

```bash
pip install -e .[dev]
pytest -q
python -m wildfire_gnn.build_dataset --firms 'data/firms/*.csv' --worldcover 'data/worldcover/*.tif' \
    --srtm 'data/srtm/*.tif' --era5 data/era5_wind.nc --ndvi data/ndvi_2022.tif --out data/processed/graph.npz
python -m wildfire_gnn.run --data data/processed/graph.npz --split random  --out results/random_split.json
python -m wildfire_gnn.run --data data/processed/graph.npz --split spatial --out results/spatial_split.json
```
Report both splits: the gap between them measures how much of the old score was spatial leakage.
