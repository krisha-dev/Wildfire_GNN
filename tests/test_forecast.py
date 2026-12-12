import numpy as np
import pandas as pd
import pytest

from wildfire_gnn.forecast import evaluate, fires, models, weather
from wildfire_gnn.forecast.run import run_forecast
from wildfire_gnn.forecast.synthetic import make_world


@pytest.fixture(scope="module")
def world():
    return make_world(seed=1)


def test_label_window_is_strictly_the_future(world):
    fd, _ = world
    S = fd.S.tocsc()
    for t in (500, 1000, 2000):
        want = np.asarray(S[:, t + 1:t + fd.H + 1].sum(1)).ravel() > 0
        assert (fd.y(t) == want).all()
        # a fire on day t itself must NOT count as the label for day t
        only_today = np.asarray(S[:, t].todense()).ravel() > 0
        assert not (fd.y(t) & only_today & ~(np.asarray(S[:, t + 1:t + fd.H + 1].sum(1)).ravel() > 0)).any()


def test_features_at_t_ignore_the_future(world):
    fd, _ = world
    t = 1500
    before = fd.raw_day(t).copy()
    S2 = fd.S.tolil(copy=True)
    rng = np.random.default_rng(0)
    for c in rng.choice(fd.n, 200):
        S2[c, t + 1 + rng.integers(0, 50)] = 1          # inject fires strictly after day t
    old = fd.S
    fd.S = S2.tocsc()
    try:
        assert np.array_equal(before, fd.raw_day(t))
    finally:
        fd.S = old


def test_weather_features_are_causal():
    rng = np.random.default_rng(0)
    raw = [rng.normal(20, 5, (400, 3, 4)).astype(np.float32) for _ in range(5)]
    raw[4] = np.abs(raw[4])
    a = weather.derive_features(*raw)
    raw2 = [r.copy() for r in raw]
    for r in raw2:
        r[250:] += rng.normal(0, 50, r[250:].shape)           # wreck everything from day 250 on
    b = weather.derive_features(*raw2)
    assert np.allclose(a[:250], b[:250], atol=1e-4)           # nothing before day 250 changed


def test_precip_and_dry_day_features():
    T = 40
    tp = np.zeros((T, 1, 1), np.float32); tp[5, 0, 0] = 10.0   # 10 mm on day 5
    z = np.full((T, 1, 1), 20.0, np.float32)
    f = weather.derive_features(z + 10, z, z * 0, z * 0, tp)
    ix = {n: i for i, n in enumerate(weather.FEATURES)}
    assert f[5, 0, 0, ix["dry_days"]] == 0 and f[9, 0, 0, ix["dry_days"]] == 4
    assert f[5, 0, 0, ix["precip3"]] == 10 and f[7, 0, 0, ix["precip3"]] == 10 and f[8, 0, 0, ix["precip3"]] == 0   # window = today + 2 previous days
    assert f[30, 0, 0, ix["precip30"]] == 10 and f[36, 0, 0, ix["precip30"]] == 0
    assert (f[..., ix["vpd"]] >= 0).all()


def test_weather_allows_seasonal_gaps(world):
    fd, ds = world
    seasonal = ds.sel(time=ds.time.dt.month.isin(range(4, 10)))
    w = weather.DailyWeather(seasonal, fd.lat, fd.lon, "2001-01-01", "2012-12-31")  # gaps are filled, not fatal
    assert w.n_days == len(pd.date_range("2001-01-01", "2012-12-31"))


def test_splits_are_chronological_with_gap(world):
    fd, _ = world
    s = fd.make_splits(train=(2002, 2008), val=(2009, 2010), test=(2011, 2012))
    first_val, first_test = min(s["val"]), min(s["test"])
    assert max(s["train"]) + fd.H < first_val and max(s["val"]) + fd.H < first_test
    assert fd.cal[max(s["train"])].year <= 2008 and fd.cal[min(s["test"])].year >= 2011
    assert all(fd.cal[t].month in fd.months for t in s["train"] + s["val"] + s["test"])


def test_fire_matrix_building():
    import h3
    ids = ["a"]
    cells = [h3.latlng_to_cell(44.0, 4.0, 7)]
    firms = pd.DataFrame({"latitude": [44.0, 44.0, 44.0, 44.0], "longitude": [4.0] * 4,
                          "acq_date": ["2020-07-02", "2020-07-02", "2020-07-03", "1999-01-01"],
                          "confidence": [90, 90, 10, 90], "type": [0, 0, 0, 0]})
    S = fires.build_fire_matrix(firms, cells, 7, "2020-07-01", "2020-07-31")
    assert S.shape == (1, 31) and S.nnz == 1 and S[0, 1] == 1     # dup binarised, low-conf and out-of-range dropped
    assert fires.window_sum(S, 0, 5)[0] == 1 and fires.window_sum(S, 2, 5)[0] == 0


def test_evaluator_perfect_random_and_ties(world):
    fd, _ = world
    days = fd.make_splits(train=(2002, 2008), val=(2009, 2010), test=(2011, 2012))["test"][::2]
    perfect = evaluate.evaluate_scorer(fd, days, lambda t: fd.y(t).astype(float))
    assert perfect["auc_roc"] > 0.999 and perfect["recall_top5pct"] > 0.85
    rng = np.random.default_rng(0)
    rand = evaluate.evaluate_scorer(fd, days, lambda t: rng.random(fd.n))
    assert 0.4 < rand["auc_roc"] < 0.6 and 0.0 < rand["recall_top5pct"] < 0.15
    const = evaluate.evaluate_scorer(fd, days, lambda t: np.zeros(fd.n))     # ties broken at random, not by index
    assert 0.0 < const["recall_top5pct"] < 0.15


def test_weather_signal_is_learned_and_beats_climatology(world):
    fd, _ = world
    sp = fd.make_splits(train=(2002, 2008), val=(2009, 2010), test=(2011, 2012), stride_train=2)
    fd.fit_scaler(sp["train"])
    test = sp["test"]
    clim = evaluate.evaluate_scorer(fd, test, models.climatology_scorer(fd, sp["train"]))
    nowx = evaluate.evaluate_scorer(fd, test, models.gbm_scorer(fd, sp["train"], "static+history", max_iter=80))
    full = evaluate.evaluate_scorer(fd, test, models.gbm_scorer(fd, sp["train"], "full", max_iter=80))
    assert full["pr_auc"] > clim["pr_auc"] * 1.2, (full["pr_auc"], clim["pr_auc"])
    assert full["pr_auc"] > nowx["pr_auc"], (full["pr_auc"], nowx["pr_auc"])   # weather adds skill
    assert full["auc_roc"] > 0.7


def test_run_forecast_smoke_incl_gnn(world, tmp_path):
    fd, _ = world
    sp = fd.make_splits(train=(2002, 2008), val=(2009, 2010), test=(2011, 2012), stride_train=6, stride_eval=6)
    out = tmp_path / "f.json"
    res = run_forecast(fd, sp, gbm_seeds=(0,), gnn_seeds=(0,), gnn_models=("sage", "gat"), epochs=2,
                       out_path=out, verbose=False)
    assert out.exists()
    for name in ("climatology (seasonal)", "gbm [full]", "gnn sage [full]", "gnn gat [full]"):
        r = res["models"][name]["test"]
        assert 0 <= r["auc_roc"]["mean"] <= 1 and np.isfinite(r["pr_auc"]["mean"])
