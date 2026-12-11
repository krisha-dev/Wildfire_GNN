"""Print Markdown results tables from results/*_split.json (so README numbers are never typed by hand)."""
import json
import sys
from pathlib import Path

NAMES = {"logreg": "Logistic regression", "gbm": "Gradient boosting", "gbm_lag": "Gradient boosting + neighbour mean",
         "mlp": "MLP (no graph)", "gcn": "GCN", "sage": "GraphSAGE", "gat_noedge": "GAT (no edge weights)",
         "gat": "GAT + wind/slope edge weights"}
root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
for split in ("spatial", "random"):
    f = root / f"{split}_split.json"
    if not f.exists():
        continue
    r = json.loads(f.read_text())
    print(f"\n**{split.capitalize()} split** ({r['n_nodes']:,} nodes, {r['n_edges']:,} edges, burned share "
          f"{r['base_rate']:.1%}, test = {r['n_test']:,} nodes, {len(r['seeds'])} seeds)\n")
    print("| Model | AUC-ROC | PR-AUC | Recall in top 10% of cells | Brier |\n|---|---:|---:|---:|---:|")
    for k, v in r["models"].items():
        t = v["test"]
        print(f"| {NAMES.get(k, k)} | {t['auc_roc']['mean']:.3f} ± {t['auc_roc']['std']:.3f} | {t['pr_auc']['mean']:.3f} | "
              f"{t['recall_top10']['mean']:.3f} | {t['brier']['mean']:.3f} |")
