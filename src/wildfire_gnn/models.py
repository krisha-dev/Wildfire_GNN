"""Node-classification models behind one interface: ``model(x, edge_index, edge_attr) -> logits (N, 2)``."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GATv2Conv, GCNConv, SAGEConv


class _Base(nn.Module):
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MLP(_Base):
    """No graph: each node classified from its own features only."""

    def __init__(self, in_dim, hidden=64, dropout=0.2, **_):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ELU(), nn.Dropout(dropout), nn.Linear(hidden, 2))

    def forward(self, x, edge_index=None, edge_attr=None):
        return self.net(x)


class _Stack(_Base):
    def __init__(self, convs, dropout):
        super().__init__()
        self.convs = nn.ModuleList(convs)
        self.dropout = dropout

    def _call(self, conv, x, edge_index, edge_attr):
        return conv(x, edge_index)

    def forward(self, x, edge_index, edge_attr=None):
        for i, conv in enumerate(self.convs):
            x = self._call(conv, x, edge_index, edge_attr)
            if i < len(self.convs) - 1:
                x = F.dropout(F.elu(x), p=self.dropout, training=self.training)
        return x


class GCN(_Stack):
    def __init__(self, in_dim, hidden=64, layers=3, dropout=0.2, **_):
        dims = [in_dim] + [hidden] * (layers - 1) + [2]
        super().__init__([GCNConv(a, b) for a, b in zip(dims[:-1], dims[1:])], dropout)


class GraphSAGE(_Stack):
    """Uniform (unweighted) neighbourhood aggregation - the 'no physics edges' graph baseline."""

    def __init__(self, in_dim, hidden=64, layers=3, dropout=0.2, **_):
        dims = [in_dim] + [hidden] * (layers - 1) + [2]
        super().__init__([SAGEConv(a, b) for a, b in zip(dims[:-1], dims[1:])], dropout)


class GAT(_Stack):
    """Graph attention with the physics-informed edge attribute in the attention score.

    ``edge_dim=None`` gives plain GAT without edge features (use it to ablate the edge physics).
    The original WildfireGAT is GAT(hidden=128, heads=8, layers=4); the default here is much
    smaller because ~2.4k labelled nodes cannot support a 1.35M-parameter model.
    """

    def __init__(self, in_dim, hidden=32, heads=4, layers=3, dropout=0.2, edge_dim=1, v2=False, **_):
        Conv = GATv2Conv if v2 else GATConv
        convs, d = [], in_dim
        for i in range(layers - 1):
            convs.append(Conv(d, hidden, heads=heads, dropout=dropout, edge_dim=edge_dim))
            d = hidden * heads
        convs.append(Conv(d, 2, heads=1, concat=False, dropout=dropout, edge_dim=edge_dim))
        super().__init__(convs, dropout)
        self.edge_dim = edge_dim

    def _call(self, conv, x, edge_index, edge_attr):
        return conv(x, edge_index, edge_attr if self.edge_dim else None)


MODELS = {"mlp": MLP, "gcn": GCN, "sage": GraphSAGE, "gat": GAT,
          "gat_noedge": lambda **kw: GAT(edge_dim=None, **kw),
          "gatv2": lambda **kw: GAT(v2=True, **kw)}


def build_model(name: str, in_dim: int, **kw) -> nn.Module:
    return MODELS[name](in_dim=in_dim, **kw)
