# WildfireGAT: Graph Neural Networks for Wildfire Risk and Spread Prediction

A research project exploring graph-based wildfire risk prediction across southern France using geospatial, satellite, terrain, and meteorological data. The landscape is represented as a network of H3 hexagonal cells, and a Graph Attention Network (GAT) uses node features and wind-/slope-informed edge weights to estimate fire risk.

The project also describes a browser-based prototype for exploring simulated fire spread from a user-selected ignition point.

> **Research prototype, not an operational fire-warning system.** Predictions and evacuation-priority categories are experimental outputs and must not be used for real-world emergency decisions. The model has important data and validation limitations, documented below.

## Project at a glance

- **Study area:** Southern France (42°N–46°N, 2°W–8°E)
- **Fire observations:** 37,412 filtered NASA FIRMS MODIS C6.1 detections, 2001–May 2026
- **Spatial representation:** Uber H3, Resolution 7
- **Graph size:** 4,040 nodes and 24,240 directed edges
- **Model:** Four-layer Graph Attention Network implemented with PyTorch Geometric
- **Node features:** 23 dimensions
- **Edge features:** One physics-informed wind/slope conductance value
- **Held-out test AUC-ROC:** 0.8142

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

The study region is discretised with Uber H3 at Resolution 7. Each cell covers approximately 5.16 km² on average. The graph contains:

- 4,040 H3 cells (nodes)
- 24,240 directed spatial edges
- Average node degree: 6

A SciPy `cKDTree` is used to identify the six neighbouring cell centroids for each node after excluding the node itself.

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

## Model architecture

The model is a four-layer Graph Attention Network built with PyTorch Geometric. Edge attributes are included in the attention computation at every layer.

| Layer | Configuration | Purpose |
|---|---|---|
| 1 | `GATConv(23 → 128, heads=8, edge_dim=1)` | Project input features and aggregate neighbourhood information |
| 2 | `GATConv(1024 → 128, heads=8, edge_dim=1)` | Deep neighbourhood aggregation |
| 3 | `GATConv(1024 → 64, heads=4, edge_dim=1)` | Reduce the learned representation |
| 4 | `GATConv(256 → 2, heads=1, concat=False, edge_dim=1)` | Classify cells as burned / unburned |

ELU activations and dropout (`0.2`) are used between the layers. The model has approximately 1.35 million trainable parameters. Four message-passing layers allow each node to aggregate information from up to four graph hops.

### Training configuration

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

The full WildfireGAT model achieved the following results on the held-out test set:

| Metric | Probability threshold 0.50 | Optimised threshold 0.284 |
|---|---:|---:|
| Test AUC-ROC | **0.8142** | **0.8142** |
| Average precision (PR-AUC) | 0.3850 | 0.3850 |
| F1-score | 0.4412 | **0.5284** |
| Recall / sensitivity | 0.6515 | **0.7818** |
| False-negative rate | 0.3485 | **0.2182** |

The optimised threshold was selected to maximise F1 on the validation process described in the report. A lower threshold increases recall, which is relevant when missed burned cells are costly, but it also increases false positives.

### Baseline comparison

| Model | Spatial representation | Edge weights | Test AUC-ROC |
|---|---|---|---:|
| Logistic regression | Tabular / no spatial graph | None | 0.5824 |
| CNN | Orthogonal pixel grid | Isotropic | 0.6680 |
| GraphSAGE | Spatial graph | Uniform / unweighted | 0.7315 |
| **WildfireGAT** | **H3 hexagonal graph** | **Physics-informed** | **0.8142** |

The report notes that the CNN baseline implementation was not fully trained and evaluated at the final model version, so that comparison should be interpreted cautiously.

### Risk-score distribution

When the trained model was applied to all 4,040 graph nodes, the report recorded this distribution:

| Risk category | Score range | Nodes | Share |
|---|---:|---:|---:|
| High | `> 70%` | 372 | 9.2% |
| Medium-high | `50–70%` | 798 | 19.8% |
| Medium | `30–50%` | 1,119 | 27.7% |
| Low | `< 30%` | 1,751 | 43.3% |

These categories are model scores from this experimental dataset, not calibrated public-safety thresholds.

## Interactive fire-spread prototype

The report describes a browser-based tool named `wildfire_interactive_predictor.html`. It uses precomputed GNN-driven simulations for possible ignition nodes so a user can select an ignition cell and inspect the simulated spread without running Python inference in the browser.

The reported interface includes:

- A selected ignition cell's land-cover, slope, wind, and NDVI profile
- A step-by-step animated spread view with play, pause, reset, and speed controls
- A spread timeline showing fire-front expansion
- Evacuation-priority categories based on the simulated arrival step: Critical (within 2 steps), High (3–5), Moderate (6–10), and Low (11+)

**Repository note:** the current repository listing contains the notebooks `wildfire-gnn.ipynb` and `Test  (2).ipynb`; the HTML predictor is described in the report but is not currently present at the repository root. Add the generated HTML file (and any required supporting assets) before presenting it as a downloadable repository demo.

## Repository contents

```text
Wildfire_GNN/
├── wildfire-gnn.ipynb   # Main project notebook (review notebook cells for execution order)
├── Test  (2).ipynb      # Additional notebook currently in the repository
└── README.md
```

The repository currently does not include a pinned `requirements.txt` or a complete data-download script. The report is the source for the methodology, experiment configuration, and results summarised here.

## Running the notebooks

The project report documents an environment based on Python 3.12, PyTorch 2.x, PyTorch Geometric, and Kaggle GPU compute (NVIDIA Tesla T4).

1. Open the notebook in Kaggle or another compatible Jupyter environment.
2. Select a Python environment with compatible PyTorch and PyTorch Geometric versions. A GPU is recommended for model training; the report used a Tesla T4.
3. Install the geospatial and modelling dependencies used by the notebook. The report's stack includes:
   - PyTorch and PyTorch Geometric
   - NumPy and pandas
   - rasterio and xarray
   - H3 (Uber)
   - GeoPandas and SciPy (`cKDTree`)
   - Folium and Matplotlib
   - Google Earth Engine Python API and Copernicus Climate Data Store API for the corresponding data-acquisition steps
4. Obtain the source datasets listed above and configure the required Google Earth Engine / Copernicus credentials if rerunning their data-acquisition steps.
5. Update notebook data paths to match the location of your downloaded or mounted datasets.
6. Run the notebook cells in order to construct the graph, train/evaluate the model, and generate the relevant outputs.

Exact dependency versions and a fully automated setup script are not currently supplied in this repository. PyTorch Geometric installation depends on the chosen PyTorch and CUDA environment; use installation instructions compatible with your environment rather than assuming a universal command.

## Limitations and next steps

The report identifies several limitations that are important when interpreting the results:

1. **Duplicated NDVI composites.** The six exported NDVI bands contain identical values. The report attributes this to the Google Earth Engine export not sorting the image collection by `system:time_start` before `.toBands()`. As a result, the NDVI trend and acceleration features have zero variance and the intended temporal trajectory is not properly represented.
2. **Fire-label / feature time mismatch.** Fire labels span 2001–2026, while the NDVI features describe the 2022 fire-season window. For many historical labels, those vegetation features are not contemporaneous with the fire event.
3. **Random rather than temporal split.** The 60/20/20 stratified split does not test the stricter deployment scenario of training on earlier years and evaluating on later years.
4. **Incomplete CNN baseline evaluation.** The report states that the CNN baseline was not fully trained/evaluated at the final model version.
5. **Coarse spatial resolution.** H3 Resolution 7 cells average approximately 5.16 km²; a finer Resolution 8 graph is proposed for more localised predictions.

Proposed next steps include re-exporting properly sorted NDVI composites, sampling features in the period before each individual fire event, adding ERA5 temperature and dewpoint for a Fire Weather Index, using a chronological evaluation split, quantifying prediction uncertainty, and exploring a dynamic spatiotemporal GNN.

## Reproducibility and responsible use

The report describes an open-data pipeline using NASA FIRMS, ESA WorldCover, SRTM, MODIS, and ERA5, with model development in Python and PyTorch Geometric. Reproducing the published metrics requires the same preprocessing decisions, graph construction, split, random seed, and model configuration. Results may differ with changed data versions, sampling, software versions, or random seeds.

This repository is an academic research prototype. Its risk estimates and simulated spread are not validated for operational deployment, evacuation decisions, or emergency response. Use only as an experimental demonstration and consult qualified authorities for real-world fire information.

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

## 📄 Research Report

**Graph Neural Networks for Wildfire Spread Prediction under Pre-Season Vegetation-Climate Feedback Dynamics in Southern France**

Spring Semester 2026

The complete research report covers the methodology, geospatial data pipeline, graph construction, GAT architecture, experimental results, benchmarking, and limitations.

📥 **[View the Full Research Report (PDF)](docs/Wildfire_GNN_Project_Report.pdf)**
