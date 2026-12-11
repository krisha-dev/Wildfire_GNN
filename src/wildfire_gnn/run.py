"""CLI: python -m wildfire_gnn.run --data data/processed/graph.npz --split spatial --out results/spatial.json"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .experiment import run_experiment


def load_npz(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files} | {"hex_ids": [str(h) for h in z["hex_ids"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", choices=["random", "spatial"], default="spatial")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--buffer-hops", type=int, default=2)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    data = load_npz(a.data)
    kw = {"models": tuple(a.models)} if a.models else {}
    split_kw = {"buffer_hops": a.buffer_hops} if a.split == "spatial" else {}
    res = run_experiment(data, a.split, seeds=tuple(range(a.seeds)), split_kw=split_kw, out_path=a.out, **kw)
    print(json.dumps({k: v["test"]["auc_roc"] | {"pr": v["test"]["pr_auc"]["mean"]} for k, v in res["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
