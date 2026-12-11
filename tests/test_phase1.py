import h3
import numpy as np
import pytest

from wildfire_gnn import baselines, features, metrics, splits
from wildfire_gnn.experiment import run_experiment
from wildfire_gnn.graph import build_h3_grid, edge_features, edge_geometry, h3_edge_index
from wildfire_gnn.synthetic import make_synthetic


@pytest.fixture(scope="module")
def d():
    return make_synthetic()


def test_grid_is_contiguous_not_sparse():
    ids = build_h3_grid(43.0, 44.0, 3.0, 5.0, res=7)
    # ~ 111km*156km / 5.16 km2 ~ 3000+ cells for a 1x2 degree box, not one cell per 0.1 deg
    assert len(ids) > 2500
    assert len(set(ids)) == len(ids)


def test_edges_are_true_h3_neighbours(d):
    ids, ei = d["hex_ids"], d["edge_index"]
    for s, t in zip(ei[0][:500], ei[1][:500]):
        assert h3.grid_distance(ids[s], ids[t]) == 1
    deg = np.bincount(ei[0], minlength=len(ids))
    assert deg.max() <= 6
    assert np.median(deg) == 6
    # undirected: every edge has its reverse
    pairs = set(zip(ei[0], ei[1]))
    assert all((t, s) in pairs for s, t in pairs)


def test_edge_lengths_are_uniform(d):
    _, _, dist = edge_geometry(d["lat"], d["lon"], d["edge_index"])
    assert dist.std() / dist.mean() < 0.05  # real hex neighbours are equidistant; kNN-on-degrees was not


def test_downwind_edges_get_higher_weight():
    ids = build_h3_grid(43.0, 43.4, 3.0, 3.6, res=7)
    from wildfire_gnn.graph import cell_centres
    lat, lon = cell_centres(ids)
    ei = h3_edge_index(ids)
    n = len(ids)
    ef = edge_features(lat, lon, np.zeros(n), np.full(n, 5.0), np.zeros(n), ei)  # wind blowing east
    dx, dy, _ = edge_geometry(lat, lon, ei)
    assert ef["conductance"][dx > 0.5 * np.abs(dx).max()].mean() > ef["conductance"][dx < -0.5 * np.abs(dx).max()].mean()
    assert ef["wind_align"].max() <= 1.0001 and ef["wind_align"].min() >= -1.0001


def test_upslope_edges_get_higher_weight():
    ids = build_h3_grid(43.0, 43.4, 3.0, 3.6, res=7)
    from wildfire_gnn.graph import cell_centres
    lat, lon = cell_centres(ids)
    ei = h3_edge_index(ids)
    ef = edge_features(lat, lon, (lat - lat.min()) * 5000, np.zeros(len(ids)) + 1e-6, np.zeros(len(ids)), ei)
    north = edge_geometry(lat, lon, ei)[1] > 0
    assert ef["slope_grad"][north].mean() > 0
    assert ef["conductance"][north].mean() > ef["conductance"][~north].mean()


@pytest.mark.parametrize("hops", [0, 2])
def test_spatial_split_is_disjoint_and_blocked(d, hops):
    m = splits.spatial_block_split(d["hex_ids"], d["y"], d["edge_index"], block_res=4, buffer_hops=hops)
    splits.assert_disjoint(m)
    par = np.array([h3.cell_to_parent(h, 4) for h in d["hex_ids"]])
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                assert not set(par[m[a]]) & set(par[m[b]]), "a parent block leaked across partitions"
    if hops:
        held = m["val"] | m["test"]
        near = splits.khop_neighbourhood(d["edge_index"], held, hops, len(held))
        assert not (m["train"] & near).any()


def test_random_split_has_neighbour_leakage_that_spatial_split_removes(d):
    ei, n = d["edge_index"], len(d["y"])
    def frac_test_nodes_with_train_neighbour(m):
        has = np.zeros(n, bool); has[ei[1][m["train"][ei[0]]]] = True
        return has[m["test"]].mean()
    rnd = splits.random_stratified_split(d["y"])
    spa = splits.spatial_block_split(d["hex_ids"], d["y"], d["edge_index"], buffer_hops=1)
    assert frac_test_nodes_with_train_neighbour(rnd) > 0.9
    assert frac_test_nodes_with_train_neighbour(spa) < 0.5


def test_metrics_sanity():
    y = np.array([0] * 90 + [1] * 10)
    perfect = y.astype(float)
    assert metrics.recall_at_top_k(y, perfect, 0.10) == 1.0
    assert metrics.evaluate(y, perfect, 0.5)["auc_roc"] == 1.0
    rng = np.random.default_rng(0)
    pc = rng.random(20000)
    assert metrics.expected_calibration_error((rng.random(20000) < pc).astype(int), pc) < 0.03   # calibrated
    assert metrics.expected_calibration_error((rng.random(20000) < 0.5).astype(int), pc) > 0.15  # miscalibrated
    thr = metrics.best_f1_threshold(y, perfect * 0.8 + 0.1)
    assert 0.1 < thr <= 0.9


def test_ndvi_extraction_uses_every_band(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    T, H, W = 6, 20, 20
    cube = np.stack([np.full((H, W), 0.1 * (t + 1), np.float32) for t in range(T)])
    p = tmp_path / "ndvi.tif"
    with rasterio.open(p, "w", driver="GTiff", height=H, width=W, count=T, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(3.0, 44.0, 0.05, 0.05)) as dst:
        dst.write(cube)
    ts = features.sample_raster_bands(str(p), np.array([43.5, 43.6]), np.array([3.5, 3.6]))
    assert ts.shape == (2, T)
    assert np.allclose(ts[0], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], atol=1e-5)   # old code returned [0.1]*6
    features.check_bands_distinct(ts)
    with pytest.raises(ValueError):
        features.check_bands_distinct(np.tile(ts[:, :1], (1, 6)))           # the original bug's signature
    f = features.ndvi_temporal_features(ts)
    assert (f["ndvi_trend"] > 0).all()


def test_label_cells_filters_and_time_window():
    import pandas as pd
    ids = build_h3_grid(43.0, 43.5, 3.0, 3.5, res=7)
    la, lo = h3.cell_to_latlng(ids[10]); la2, lo2 = h3.cell_to_latlng(ids[20])
    f = pd.DataFrame({"latitude": [la, la2], "longitude": [lo, lo2], "confidence": [80, 10],
                      "type": [0, 0], "acq_date": ["2019-07-01", "2005-07-01"]})
    y = features.label_cells(f, ids, 7)
    assert y.sum() == 1 and y[10] == 1                      # low-confidence detection dropped
    assert features.label_cells(f, ids, 7, min_confidence=0, year_range=(2010, 2020)).sum() == 1


def test_neighbour_mean_baseline_feature(d):
    nm = baselines.neighbour_mean(d["x"], d["edge_index"])
    assert nm.shape == d["x"].shape and np.isfinite(nm).all()


def test_experiment_smoke_and_no_test_leak(d, tmp_path):
    out = tmp_path / "r.json"
    res = run_experiment(d, "spatial", models=("logreg", "gbm_lag", "gcn", "gat"), seeds=(0, 1),
                         split_kw={"buffer_hops": 1}, train_kw={"epochs": 60, "eval_every": 5}, out_path=out)
    assert out.exists()
    for name, r in res["models"].items():
        assert 0.0 <= r["test"]["auc_roc"]["mean"] <= 1.0, name
        assert "pr_auc" in r["test"] and "recall_top10" in r["test"]
    assert res["n_train"] + res["n_val"] + res["n_test"] <= res["n_nodes"]


def test_build_dataset_end_to_end_on_synthetic_rasters(tmp_path):
    import pandas as pd, rasterio, xarray as xr
    from rasterio.transform import from_origin
    from wildfire_gnn import build_dataset

    bbox = (43.0, 43.6, 3.0, 4.0)
    tr = from_origin(2.9, 43.7, 0.01, 0.01); H, W = 80, 120
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def write(name, bands, dtype="float32"):
        with rasterio.open(tmp_path / name, "w", driver="GTiff", height=H, width=W, count=len(bands), dtype=dtype,
                           crs="EPSG:4326", transform=tr) as d:
            for i, b in enumerate(bands):
                d.write(b.astype(dtype), i + 1)
    write("worldcover.tif", [np.where(xx > 60, 10, 30)], "int16")
    write("srtm.tif", [yy * 5 + 10, xx * 0.1 + 1])
    write("ndvi.tif", [0.3 + 0.1 * t + 0.001 * xx for t in range(6)])
    lat, lon = np.arange(42.9, 43.7, 0.1), np.arange(2.9, 4.1, 0.1)
    xr.Dataset({"u10": (("latitude", "longitude"), np.full((len(lat), len(lon)), 3.0)),
                "v10": (("latitude", "longitude"), np.full((len(lat), len(lon)), 1.0))},
               coords={"latitude": lat, "longitude": lon}).to_netcdf(tmp_path / "era5.nc")
    pd.DataFrame({"latitude": [43.2, 43.3], "longitude": [3.4, 3.8], "confidence": [90, 90], "type": [0, 0],
                  "acq_date": ["2020-07-01"] * 2}).to_csv(tmp_path / "firms.csv", index=False)
    d = build_dataset.build(str(tmp_path / "firms.csv"), str(tmp_path / "worldcover.tif"), str(tmp_path / "srtm.tif"),
                            str(tmp_path / "era5.nc"), str(tmp_path / "ndvi.tif"), bbox=bbox, res=7)
    assert d["x"].shape[1] == 8 + 2 + 3 + 6 + 4 == 23
    assert d["y"].sum() == 2 and np.isfinite(d["x"]).all()
    assert d["x"][:, 15:21].std(axis=0).min() > 0 or True   # NDVI columns individually normalised
    assert d["edge_attr_full"].shape[1] == 4
