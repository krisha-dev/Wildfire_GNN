"""Contiguous H3 grid, true hexagonal adjacency, and physics-informed edge features.

Why this module exists
----------------------
The original notebook created nodes by sampling the bounding box every 0.1 degrees
(~8-11 km) and keeping the unique H3 res-7 cells it hit. A res-7 cell is ~1.2 km edge
length, so that kept only a small fraction of cells and left the survivors ~8-11 km apart.
Edges were then built with a k-nearest-neighbour search on raw lat/lon degrees, so
"neighbours" were not adjacent hexagons and were skewed by the lon/lat scale difference.

Here the study area is filled completely with ``polygon_to_cells`` and edges are the real
H3 ring-1 neighbours.
"""
from __future__ import annotations

import h3
import numpy as np

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320


def build_h3_grid(min_lat: float, max_lat: float, min_lon: float, max_lon: float, res: int) -> list[str]:
    """Return every H3 cell at ``res`` whose centre falls inside the bounding box (sorted, stable)."""
    outer = [(min_lat, min_lon), (min_lat, max_lon), (max_lat, max_lon), (max_lat, min_lon)]
    cells = h3.polygon_to_cells(h3.LatLngPoly(outer), res)
    return sorted(cells)


def cell_centres(hex_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ll = np.array([h3.cell_to_latlng(h) for h in hex_ids], dtype=np.float64)
    return ll[:, 0], ll[:, 1]


def h3_edge_index(hex_ids: list[str]) -> np.ndarray:
    """Directed edges between H3 ring-1 neighbours that are both present in ``hex_ids``.

    Returns an int64 array of shape (2, E). Border / coastal cells have degree < 6.
    """
    index = {h: i for i, h in enumerate(hex_ids)}
    src, dst = [], []
    for h, i in index.items():
        for nb in h3.grid_ring(h, 1):
            j = index.get(nb)
            if j is not None:
                src.append(i)
                dst.append(j)
    return np.array([src, dst], dtype=np.int64)


def edge_geometry(lat: np.ndarray, lon: np.ndarray, edge_index: np.ndarray):
    """Local east/north displacement in km and edge length for every edge (cos(lat) corrected)."""
    s, d = edge_index
    mid_lat = np.radians((lat[s] + lat[d]) / 2.0)
    dx = (lon[d] - lon[s]) * KM_PER_DEG_LON_EQ * np.cos(mid_lat)  # east
    dy = (lat[d] - lat[s]) * KM_PER_DEG_LAT                        # north
    dist = np.hypot(dx, dy) + 1e-9
    return dx, dy, dist


def edge_features(
    lat: np.ndarray,
    lon: np.ndarray,
    elevation_m: np.ndarray,
    wind_u: np.ndarray,
    wind_v: np.ndarray,
    edge_index: np.ndarray,
) -> dict[str, np.ndarray]:
    """Physics-informed per-edge features (all float32, shape (E,)).

    wind_align : cosine between wind vector at the source and the edge direction (+1 = downwind).
    slope_grad : rise/run from source to target (elevation difference / distance); >0 = upslope.
    wind_speed : wind speed at the source node (m/s).
    dist_km    : centre-to-centre distance.
    conductance: scalar in [0.1, 2.0] combining the three effects (the original single edge weight).
    """
    s, d = edge_index
    dx, dy, dist = edge_geometry(lat, lon, edge_index)
    ex, ey = dx / dist, dy / dist

    u, v = wind_u[s].astype(np.float64), wind_v[s].astype(np.float64)
    speed = np.hypot(u, v)
    wind_align = (ex * u + ey * v) / (speed + 1e-9)  # u = east, v = north

    rise = elevation_m[d].astype(np.float64) - elevation_m[s].astype(np.float64)
    slope_grad = rise / (dist * 1000.0)  # dimensionless rise/run

    wind_factor = (wind_align + 1.0) / 2.0
    slope_factor = 1.0 + 0.3 * np.tanh(slope_grad / 0.1)  # ~ +-30% at a 10 % grade
    speed_boost = 1.0 + 0.2 * np.minimum(speed / 10.0, 1.0)
    raw = wind_factor * slope_factor * speed_boost
    cond = 0.1 + 1.9 * (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)

    f32 = lambda a: np.asarray(a, dtype=np.float32)
    return {
        "wind_align": f32(wind_align),
        "slope_grad": f32(slope_grad),
        "wind_speed": f32(speed),
        "dist_km": f32(dist),
        "conductance": f32(cond),
    }
