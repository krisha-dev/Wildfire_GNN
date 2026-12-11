# WildfireGAT: Graph Neural Networks for Wildfire Risk and Spread Prediction

A research project exploring graph-based wildfire risk prediction across southern France using geospatial, satellite, terrain, and meteorological data. The landscape is represented as a network of H3 hexagonal cells, and a Graph Attention Network (GAT) uses node features and wind-/slope-informed edge weights to estimate fire risk.

The project also describes a browser-based prototype for exploring simulated fire spread from a user-selected ignition point.

> **Research prototype, not an operational fire-warning system.** Predictions and evacuation-priority categories are experimental outputs and must not be used for real-world emergency decisions. The model has important data and validation limitations, documented below.

> **v0.2: results re-generated with a corrected pipeline.** An audit of the original notebook found a graph that covered
> only ~5.7% of the H3 cells with non-adjacent "neighbour" edges, six identical NDVI "timesteps" (a band-indexing bug), and a
> leaky random split. Everything below now comes from `src/wildfire_gnn/` and `results/*.json` (see
> [docs/PHASE1_CHANGES.md](docs/PHASE1_CHANGES.md)). The earlier headline (test AUC 0.8142) and baseline table were from
> the original run, could not be reproduced, and have been replaced.

## Project at a glance

- **Study area:** Southern France (42°N–46°N, 2°W–8°E)
- **Fire observations:** 37,412 filtered NASA FIRMS MODIS C6.1 detections, 2001–May 2026
- **Spatial representation:** Uber H3, Resolution 7
- **Graph size:** 48,438 land cells (res-7 H3 grid, sea cells dropped) and 288,628 directed neighbour edges
- **Model:** Four-layer Graph Attention Network implemented with PyTorch Geometric
- **Node features:** 23 dimensions
- **Edge features:** One physics-informed wind/slope conductance value
- **Held-out test AUC-ROC (spatial split, GAT):** 0.749 ± 0.009; best model GraphSAGE / GAT without edge weights, about 0.76

## Why use a graph?

Wildfire spread is spatial and directional: neighbouring areas do not all have the same likelihood of transmitting fire. A regular image grid can make terrain connectivity and directional effects difficult to represent directly.

This project models the landscape as a graph:

- Each H3 hexagonal cell is a **node** representing a local area of terrain and vegetation.
- Edges connect each node to six nearby cells.
- Node attributes describe land cover, elevation, slope, wind, and vegetation condition.
- Edge attributes encode how wind alignment, slope direction, and wind speed affect potential spread between neighbouring cells.

The GAT learns from both the node features and the edge attributes while aggregating information from neighbouring cells.

## Data sources

The report describes five open-data inputs:

| Dataset | Source | Resolution / coverage | Use in the project |
|---|---|---|---|
| MODIS FIRMS C6.1 | NASA FIRMS | Approximately 1 km; 2001–2026 | Historical fire-detection labels |
| WorldCover 2021 | ESA | 10 m | Land-cover features |
| SRTM Digital Elevation Model | NASA / USGS | 30 m | Elevation and slope |
| MOD13Q1 NDVI | NASA MODIS, accessed through Google Earth Engine | 250 m; six 16-day composites for a 96-day 2022 fire-season window | Vegetation-condition features |
| ERA5 monthly means | ECMWF / Copernicus Climate Data Store | Approximately 0.25°; 2018–2022 fire-season wind fields | Wind features and directional edge weights |

The FIRMS data were filtered to the study-area bounding box and a minimum confidence threshold of 30%, resulting in 37,412 detections from the 145,131 raw detections described in the report.

## Graph construction and features

### Spatial graph

The study region is filled completely with Uber H3 Resolution 7 cells (about 5.16 km² each; 71,268 cells in the bounding box). Cells with no land-cover value (open sea) are dropped, leaving:

- 48,438 H3 cells (nodes)
- 288,628 directed spatial edges
- Average node degree: about 6 (lower along coasts and borders)

Edges connect true H3 ring-1 neighbours (`h3.grid_ring(cell, 1)`), so every edge joins two adjacent hexagons of equal length. (The original notebook sampled the area every 0.1°, kept only ~4,000 cells, and linked nearest neighbours on lat/lon degrees; see `docs/PHASE1_CHANGES.md`.)

### Node features

Each node has a 23-dimensional feature vector:

| Feature group | Dimensions | Examples |
|---|---:|---|
| Land cover | 8 | Tree cover, shrubland, grassland, cropland, built-up, bare/sparse, water, wetland |
| Terrain | 2 | Normalised elevation and slope |
| Wind | 3 | Wind speed, east–west (`u`) component, north–south (`v`) component |
| NDVI | 10 | Six NDVI observations plus mean, linear trend, acceleration, and stress-onset fraction |

Continuous features are min-max normalised to `[0, 1]`; land-cover indicators remain binary.

### Physics-informed edge weights

Each directed edge receives a conductance weight based on:

1. **Wind alignment:** edges aligned downwind receive higher weights than upwind edges.
2. **Slope direction:** upslope edges receive a higher multiplier than downslope edges.
3. **Wind speed:** edges originating at higher-wind nodes receive a bounded boost.

The combined edge weight is normalised to the range `[0.1, 2.0]` and supplied to the GAT layers as an edge attribute.

## Model architecture (original notebook, legacy)

The model is a four-layer Graph Attention Network built with PyTorch Geometric. Edge attributes are included in the attention computation at every layer.

| Layer | Configuration | Purpose |
|---|---|---|
| 1 | `GATConv(23 → 128, heads=8, edge_dim=1)` | Project input features and aggregate neighbourhood information |
| 2 | `GATConv(1024 → 128, heads=8, edge_dim=1)` | Deep neighbourhood aggregation |
| 3 | `GATConv(1024 → 64, heads=4, edge_dim=1)` | Reduce the learned representation |
| 4 | `GATConv(256 → 2, heads=1, concat=False, edge_dim=1)` | Classify cells as burned / unburned |

ELU activations and dropout (`0.2`) are used between the layers. The model has approximately 1.35 million trainable parameters. Four message-passing layers allow each node to aggregate information from up to four graph hops.

### Training configuration (original notebook, legacy)

| Setting | Value |
|---|---|
| Optimiser | AdamW |
| Learning rate | `5e-4` |
| Weight decay | `1e-4` |
| Learning-rate schedule | CosineAnnealingWarmRestarts (`T0=200`, `T_mult=2`, `eta_min=1e-6`) |
| Loss | Negative log-likelihood |
| Burned-class weight | `7.22×` |
| Gradient clipping | `max_norm=1.0` |
| Maximum epochs | 5,000 |
| Early-stopping patience | 80 evaluation cycles |
| Random seed | 99 |
| Split | 60% train / 20% validation / 20% test, stratified by class |

The report records 2,424 training nodes, 808 validation nodes, and 808 test nodes. The split is random and stratified; it is not a chronological train/test split.

## Results

Task: for each hexagon, predict whether any fire was detected there between 2001 and 2026 (12.4% of cells). Models see only
the 23 static features. Each model is trained with 3 random seeds on the same split; early stopping and the decision
threshold use validation data only, and test is evaluated once. ± is the spread over seeds (one fixed data split, so it does
not include split-to-split variation; gradient boosting and logistic regression are deterministic).

- **Random split** (the original protocol): random 60/20/20 split of cells. Optimistic, because a test cell's neighbours are usually in training.
- **Spatial split** (fair): whole H3 blocks (res 4) are held out, and training cells within 2 hops of held-out cells are removed.

**Spatial split** (48,438 nodes, 288,628 edges, burned share 12.4%, test = 9,674 nodes, 3 seeds)

| Model | AUC-ROC | PR-AUC | Recall in top 10% of cells | Brier |
|---|---:|---:|---:|---:|
| Logistic regression | 0.622 ± 0.000 | 0.188 | 0.200 | 0.210 |
| Gradient boosting | 0.697 ± 0.000 | 0.231 | 0.207 | 0.160 |
| Gradient boosting + neighbour mean | 0.737 ± 0.000 | 0.277 | 0.268 | 0.149 |
| MLP (no graph) | 0.635 ± 0.002 | 0.193 | 0.207 | 0.204 |
| GCN | 0.650 ± 0.080 | 0.217 | 0.205 | 0.301 |
| GraphSAGE | 0.758 ± 0.001 | 0.322 | 0.286 | 0.168 |
| GAT (no edge weights) | 0.759 ± 0.006 | 0.317 | 0.286 | 0.173 |
| GAT + wind/slope edge weights | 0.749 ± 0.009 | 0.295 | 0.260 | 0.163 |

**Random split** (48,438 nodes, 288,628 edges, burned share 12.4%, test = 9,688 nodes, 3 seeds)

| Model | AUC-ROC | PR-AUC | Recall in top 10% of cells | Brier |
|---|---:|---:|---:|---:|
| Logistic regression | 0.667 ± 0.000 | 0.241 | 0.241 | 0.230 |
| Gradient boosting | 0.802 ± 0.000 | 0.392 | 0.356 | 0.175 |
| Gradient boosting + neighbour mean | 0.805 ± 0.000 | 0.408 | 0.374 | 0.171 |
| MLP (no graph) | 0.743 ± 0.001 | 0.308 | 0.299 | 0.211 |
| GCN | 0.775 ± 0.002 | 0.339 | 0.324 | 0.203 |
| GraphSAGE | 0.788 ± 0.001 | 0.362 | 0.335 | 0.193 |
| GAT (no edge weights) | 0.790 ± 0.002 | 0.374 | 0.349 | 0.184 |
| GAT + wind/slope edge weights | 0.787 ± 0.003 | 0.374 | 0.345 | 0.187 |


### What the results say

1. **The fair test scores about 0.04–0.05 AUC lower than the random split for graph models and about 0.10 lower for gradient boosting** (0.802 → 0.697). Much of the old score was spatial leakage, and tabular models benefited from it most.
2. **Neighbour information helps on unseen regions.** On the spatial split GraphSAGE and GAT (AUC ≈ 0.75–0.76) beat gradient boosting on the cell's own features (0.697) and a plain MLP (0.635), and still edge out gradient boosting given neighbour averages (0.737).
3. **On the random split, gradient boosting with neighbour averages (0.805) is as good as or better than every GNN.** A graph model is not automatically better on this task.
4. **The wind/slope edge weighting shows no measurable benefit.** GAT with edge weights is 0.749 vs 0.759 without on the spatial split, and 0.787 vs 0.790 on the random split. Differences this small are within noise for a single split.
5. **Absolute skill is modest.** Flagging the 10% highest-risk cells catches about 29% of burned cells (about 2.9× chance); PR-AUC 0.32 against a 12.4% base rate.
6. **Probabilities are not calibrated.** Class weighting inflates scores, so the 0–1 outputs are rankings, not likelihoods (calibration error 0.2–0.3). Do not read them as percentages.
7. GCN is unstable on the spatial split (AUC 0.650 ± 0.080 over seeds).

The label is a 25-year "ever burned" flag, while the features come from 2022 (NDVI) and 2018–2022 (wind). The model therefore maps long-term fire-prone areas, not next-week risk. Next steps (temporal labels, dynamic weather, fire-weather index, chronological split) are listed below and in the project plan.

> The sections **Model architecture** and **Training configuration** below describe the original 4-layer, 1.35M-parameter model. The results above use a smaller GAT (3 layers, 32 hidden units × 4 heads, about 21k parameters, AdamW, lr 5e-3, class-weighted cross-entropy), which is what `src/wildfire_gnn/models.py` defines.

## Interactive Fire-Spread Predictor

The project includes an interactive fire-spread prediction prototype designed to demonstrate how GNN-based predictions can be used to explore possible wildfire propagation scenarios.

The planned browser-based interface allows users to select an ignition location and explore simulated fire spread using precomputed model predictions.

The prototype is intended to demonstrate:
- Selection of an ignition cell.
- Visualisation of simulated fire propagation over time.
- Inspection of the selected cell's environmental features.
- Exploration of predicted fire-front expansion.

**Demo status:** The interactive HTML prototype is not yet published in this repository. The demo will be linked here after the generated HTML file has been tested and uploaded.

> This is an experimental visualisation, not a real-time wildfire forecasting or emergency-response system.

## Repository Structure

```text
Wildfire_GNN/
├── src/wildfire_gnn/        graph, splits, metrics, models, baselines, experiment runner, dataset builder
├── tests/                   pytest suite on synthetic data (graph adjacency, leakage, NDVI bug, metrics)
├── scripts/                 gee_ndvi_export.py (sorted, named NDVI bands)
├── docs/                    project report PDF, PHASE1_CHANGES.md
├── results/                 metrics JSON written by `python -m wildfire_gnn.run`
├── wildfire-gnn-pipeline.ipynb   original pipeline (legacy; superseded by src/)
├── exploratory-prototype.ipynb   early experiments
├── pyproject.toml, requirements.txt
└── README.md
```

### Notebooks

| Notebook | Description |
|---|---|
| [Main Wildfire GNN Pipeline](wildfire-gnn-pipeline.ipynb) | End-to-end pipeline covering geospatial preprocessing, H3 graph construction, feature engineering, GAT model training, evaluation, ablation experiments, and the interactive fire-spread predictor implementation. |
| [Exploratory Prototype](exploratory-prototype.ipynb) | Earlier exploratory experiments, initial GAT implementations, and model iterations. |

The main pipeline notebook contains the comprehensive implementation. The exploratory notebook is retained separately to preserve the project's development and experimentation history.


## Running the Notebooks

The project was developed using Python 3.12, PyTorch 2.x, and PyTorch Geometric, with GPU-based experimentation on Kaggle (NVIDIA Tesla T4).

### Getting Started

1. Clone the repository:

   ```bash
   git clone https://github.com/krisha-dev/Wildfire_GNN.git
   cd Wildfire_GNN
   ```

2. Open the notebook you want to explore:

   - `wildfire-gnn-pipeline.ipynb` — Main pipeline.
   - `exploratory-prototype.ipynb` — Earlier experiments.

3. Open the notebook in Kaggle or a compatible Jupyter environment.

4. Install the required libraries and configure the dataset paths used in the notebook.

5. Obtain the required datasets and configure access to Google Earth Engine and Copernicus Climate Data Store wherever the data-acquisition steps require them.

6. Execute the notebook cells in their intended order.

### Dependencies

The project uses the following libraries and tools:

- PyTorch and PyTorch Geometric
- NumPy and Pandas
- GeoPandas and SciPy
- Rasterio and Xarray
- H3
- Scikit-learn
- Matplotlib and Folium
- Google Earth Engine Python API
- Copernicus Climate Data Store API

**Note:** A pinned `requirements.txt` and fully automated environment setup are not yet available. Installation commands and package versions should be matched to the selected Python, PyTorch, and CUDA environment.

## Limitations and next steps

The report identifies several limitations that are important when interpreting the results:

1. **Duplicated NDVI composites.** The six exported NDVI bands contain identical values. The report attributes this to the Google Earth Engine export not sorting the image collection by `system:time_start` before `.toBands()`. The notebook's extraction loop also never passed the band index to `rasterio`'s `sample`, so every "timestep" read band 1; this is fixed in `features.sample_raster_bands`, and the GEE script now sorts too. As a result, the NDVI trend and acceleration features have zero variance and the intended temporal trajectory is not properly represented.
2. **Fire-label / feature time mismatch.** Fire labels span 2001–2026, while the NDVI features describe the 2022 fire-season window. For many historical labels, those vegetation features are not contemporaneous with the fire event.
3. **Random rather than temporal split.** The 60/20/20 stratified split does not test the stricter deployment scenario of training on earlier years and evaluating on later years.
4. **Incomplete CNN baseline evaluation.** The report states that the CNN baseline was not fully trained/evaluated at the final model version.
5. **Coarse spatial resolution.** H3 Resolution 7 cells average approximately 5.16 km²; a finer Resolution 8 graph is proposed for more localised predictions.

Proposed next steps include re-exporting properly sorted NDVI composites, sampling features in the period before each individual fire event, adding ERA5 temperature and dewpoint for a Fire Weather Index, using a chronological evaluation split, quantifying prediction uncertainty, and exploring a dynamic spatiotemporal GNN.

## Reproducibility and Responsible Use

The project uses publicly available geospatial and environmental datasets, including NASA FIRMS, ESA WorldCover, SRTM, MODIS NDVI, and ERA5.

The reported experimental results are based on the preprocessing pipeline, H3 graph construction, model configuration, and train/validation/test split documented in the research report.

The reported training configuration uses random seed 99 and a stratified 60/20/20 split. Reproducing the reported metrics requires consistent data versions, preprocessing decisions, graph construction, and software environments.

### Current Research Limitations

- The exported NDVI composites contain duplicated temporal values, limiting the usefulness of the intended vegetation-trend features.
- Historical fire labels and 2022 NDVI features are not temporally aligned.
- The evaluation uses a random stratified split rather than a chronological holdout.
- The CNN baseline was not fully trained and evaluated at the final model version.
- The spatial representation uses H3 Resolution 7, which may be too coarse for highly localised fire-spread applications.

### Proposed Research Improvements

- Correct temporal sorting in the Google Earth Engine NDVI export.
- Align environmental features with individual fire-event periods.
- Introduce chronological training and evaluation.
- Complete the CNN baseline evaluation.
- Explore uncertainty estimation and dynamic spatiotemporal graph models.

These are proposed improvements and should not be interpreted as completed implementations.

> This project is an academic research prototype. Its predictions and simulated spread scenarios have not been validated for operational wildfire forecasting, evacuation planning, or emergency response.

## References and data portals

- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/)
- [ESA WorldCover](https://worldcover2021.esa.int/)
- [NASA / USGS SRTM](https://www2.jpl.nasa.gov/srtm/)
- [MODIS MOD13Q1 vegetation indices](https://lpdaac.usgs.gov/products/mod13q1v061/)
- [Copernicus Climate Data Store – ERA5](https://cds.climate.copernicus.eu/)
- [Uber H3](https://h3geo.org/)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)

---

---


## Research Report

**Graph Neural Networks for Wildfire Spread Prediction under Pre-Season Vegetation-Climate Feedback Dynamics in Southern France**

Spring Semester 2026

The complete research report covers the methodology, geospatial data pipeline, H3 graph construction, Graph Attention Network architecture, experimental results, baseline comparisons, and research limitations.

📄 **[Read the Full Research Report (PDF)](docs/Wildfire%20GNN%20-%20Project%20Report%20-%20KrishaD.docx.pdf)**

