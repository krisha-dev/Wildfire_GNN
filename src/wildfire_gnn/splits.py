"""Train/val/test splits, including leakage-aware spatial-block splits.

A random node split on a spatial graph is optimistic: a test node's hexagonal neighbours (which
look almost identical in terrain, land cover and weather) are usually in the training set.
``spatial_block_split`` assigns whole H3 parent cells ("blocks") to a single partition and can
drop a buffer of training nodes around held-out regions.
"""
from __future__ import annotations

import h3
import numpy as np
from scipy.sparse import coo_matrix
from sklearn.model_selection import train_test_split


def _masks(n: int, train, val, test) -> dict[str, np.ndarray]:
    out = {}
    for name, idx in (("train", train), ("val", val), ("test", test)):
        m = np.zeros(n, dtype=bool)
        m[np.asarray(idx, dtype=np.int64)] = True
        out[name] = m
    return out


def assert_disjoint(masks: dict[str, np.ndarray]) -> None:
    keys = list(masks)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            overlap = int((masks[a] & masks[b]).sum())
            if overlap:
                raise AssertionError(f"{a} and {b} masks overlap on {overlap} nodes")


def random_stratified_split(y: np.ndarray, seed: int = 42, fracs=(0.6, 0.2, 0.2)) -> dict[str, np.ndarray]:
    """The original split (kept only as an optimistic reference)."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=1 - fracs[0], random_state=seed, stratify=y)
    va, te = train_test_split(rest, test_size=fracs[2] / (fracs[1] + fracs[2]), random_state=seed, stratify=y[rest])
    return _masks(len(y), tr, va, te)


def khop_neighbourhood(edge_index: np.ndarray, seeds: np.ndarray, hops: int, n: int) -> np.ndarray:
    """Boolean mask of nodes within ``hops`` of any node in the boolean mask ``seeds``."""
    if hops <= 0:
        return seeds.copy()
    A = coo_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])), shape=(n, n)).tocsr()
    reach = seeds.astype(np.float64)
    for _ in range(hops):
        reach = np.clip(reach + A @ reach, 0, 1)
    return reach > 0


def spatial_block_split(
    hex_ids: list[str],
    y: np.ndarray,
    edge_index: np.ndarray | None = None,
    block_res: int = 4,
    fracs=(0.6, 0.2, 0.2),
    buffer_hops: int = 0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Assign whole H3 parent blocks to train/val/test (~``fracs`` of *nodes*).

    ``buffer_hops`` > 0 removes training nodes within that many graph hops of any val/test node,
    so the first ``buffer_hops`` layers of message passing cannot read training-node features
    that sit right next to a held-out cell.
    """
    n = len(hex_ids)
    parents = np.array([h3.cell_to_parent(h, block_res) for h in hex_ids])
    blocks, inv = np.unique(parents, return_inverse=True)
    sizes = np.bincount(inv)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))

    targets = np.array(fracs) * n
    filled = np.zeros(3)
    assign = np.zeros(len(blocks), dtype=int)
    # greedy: put each (shuffled) block in the partition that is furthest below its target
    for b in order:
        gap = targets - filled
        k = int(np.argmax(gap))
        assign[b] = k
        filled[k] += sizes[b]
    part = assign[inv]
    train, val, test = (np.where(part == k)[0] for k in range(3))
    masks = _masks(n, train, val, test)

    if buffer_hops > 0:
        if edge_index is None:
            raise ValueError("edge_index required when buffer_hops > 0")
        held = masks["val"] | masks["test"]
        near = khop_neighbourhood(edge_index, held, buffer_hops, n)
        masks["train"] = masks["train"] & ~near
    assert_disjoint(masks)
    return masks


def make_split(mode: str, hex_ids, y, edge_index=None, seed: int = 42, **kw) -> dict[str, np.ndarray]:
    if mode == "random":
        return random_stratified_split(y, seed=seed)
    if mode == "spatial":
        return spatial_block_split(hex_ids, y, edge_index, seed=seed, **kw)
    raise ValueError(f"unknown split mode {mode!r} (use 'random' or 'spatial')")
