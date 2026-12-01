"""
model.py
Node-classification models for illicit-vs-licit transaction detection.

- GCN:       spectral-style graph convolution (Kipf & Welling, 2017)
- GraphSAGE: neighbour aggregation that generalises to unseen nodes (Hamilton et al., 2017)
- GAT:       attention over neighbours, so the model can learn *which*
             counterparties matter most (Velickovic et al., 2018)
- MLP:       ignores the graph entirely. A baseline that shows how much of
             the performance actually comes from graph structure.

Every model exposes the same `forward(x, edge_index) -> logits[num_nodes]`
signature, so the training loops (centralized and federated) and
GNNExplainer don't need to know which architecture is in use.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from src.config import ModelConfig

ARCHITECTURES = ("sage", "gcn", "gat", "mlp")


class _GraphModel(nn.Module):
    """Shared stack: N graph layers -> ReLU + dropout -> linear classifier."""

    def __init__(self, cfg: ModelConfig, layers: nn.ModuleList, out_dim: int):
        super().__init__()
        self.convs = layers
        self.classifier = nn.Linear(out_dim, cfg.out_channels)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x).squeeze(-1)  # raw logits, shape [num_nodes]


def _layer_dims(cfg: ModelConfig):
    dims = [cfg.in_channels] + [cfg.hidden_channels] * cfg.num_layers
    return list(zip(dims[:-1], dims[1:]))


class GCN(_GraphModel):
    def __init__(self, cfg: ModelConfig):
        layers = nn.ModuleList(GCNConv(i, o) for i, o in _layer_dims(cfg))
        super().__init__(cfg, layers, cfg.hidden_channels)


class GraphSAGE(_GraphModel):
    def __init__(self, cfg: ModelConfig):
        layers = nn.ModuleList(SAGEConv(i, o) for i, o in _layer_dims(cfg))
        super().__init__(cfg, layers, cfg.hidden_channels)


class GAT(_GraphModel):
    """Multi-head attention; heads are concatenated, so each layer outputs
    `hidden_channels` features in total (hidden_channels // heads per head)."""

    def __init__(self, cfg: ModelConfig):
        heads = cfg.gat_heads
        if cfg.hidden_channels % heads != 0:
            raise ValueError("hidden_channels must be divisible by gat_heads")
        per_head = cfg.hidden_channels // heads
        layers = nn.ModuleList(
            GATConv(i, per_head, heads=heads, dropout=cfg.dropout)
            for i, _ in _layer_dims(cfg)
        )
        super().__init__(cfg, layers, cfg.hidden_channels)


class MLP(nn.Module):
    """Graph-agnostic baseline: same depth and width, but never reads edges."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in _layer_dims(cfg))
        self.classifier = nn.Linear(cfg.hidden_channels, cfg.out_channels)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor = None) -> torch.Tensor:
        for layer in self.layers:
            x = F.relu(layer(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x).squeeze(-1)


def build_model(cfg: ModelConfig) -> nn.Module:
    """Factory so callers just do `model = build_model(cfg.model)`."""
    arch = cfg.architecture.lower()
    if arch == "gcn":
        return GCN(cfg)
    if arch == "sage":
        return GraphSAGE(cfg)
    if arch == "gat":
        return GAT(cfg)
    if arch == "mlp":
        return MLP(cfg)
    raise ValueError(f"Unknown architecture '{cfg.architecture}'. Use one of {ARCHITECTURES}.")
