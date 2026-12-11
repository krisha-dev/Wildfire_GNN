"""Small synthetic dataset with real H3 geometry, for tests and smoke runs (not for results)."""
from __future__ import annotations

import numpy as np

from .graph import build_h3_grid, cell_centres, edge_features, h3_edge_index


def make_synthetic(seed=0, res=6, bbox=(43.0, 44.0, 3.0, 5.0), n_feat=6):
    rng = np.random.default_rng(seed)
    hex_ids = build_h3_grid(*bbox, res=res)
    lat, lon = cell_centres(hex_ids)
    n = len(hex_ids)
    ei = h3_edge_index(hex_ids)
    # smooth spatial fields so neighbours are informative
    f1 = np.sin(lat * 7) + np.cos(lon * 5)
    f2 = np.cos(lat * 3 + lon * 4)
    elev = 300 + 200 * f1 + rng.normal(0, 10, n)
    u = 3 + 2 * f2 + rng.normal(0, .3, n)
    v = 1 + np.sin(lon * 3) + rng.normal(0, .3, n)
    x = np.column_stack([f1, f2, elev / 500, u, v] + [rng.normal(size=n) for _ in range(n_feat - 5)]).astype(np.float32)
    logit = 1.5 * f1 - 1.0 * f2 + 0.4 * (elev - elev.mean()) / elev.std() - 2.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    ef = edge_features(lat, lon, elev, u, v, ei)
    return {"x": x, "y": y, "edge_index": ei, "edge_attr": ef["conductance"][:, None], "hex_ids": hex_ids,
            "lat": lat, "lon": lon, "edge_features": ef}
