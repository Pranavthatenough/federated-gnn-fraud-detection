"""
model.py
GCN and GraphSAGE architectures for binary node classification (illicit vs
licit transactions). Both expose the same forward signature so the training
loops (centralized and federated) and GNNExplainer don't need to know which
architecture is in use.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv

from src.config import ModelConfig


class GCN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.convs = nn.ModuleList()
        dims = [cfg.in_channels] + [cfg.hidden_channels] * (cfg.num_layers - 1)
        for i in range(cfg.num_layers - 1):
            self.convs.append(GCNConv(dims[i], dims[i + 1]))
        self.convs.append(GCNConv(dims[-1], cfg.hidden_channels))
        self.classifier = nn.Linear(cfg.hidden_channels, cfg.out_channels)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x).squeeze(-1)  # raw logits, shape [num_nodes]


class GraphSAGE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.convs = nn.ModuleList()
        dims = [cfg.in_channels] + [cfg.hidden_channels] * (cfg.num_layers - 1)
        for i in range(cfg.num_layers - 1):
            self.convs.append(SAGEConv(dims[i], dims[i + 1]))
        self.convs.append(SAGEConv(dims[-1], cfg.hidden_channels))
        self.classifier = nn.Linear(cfg.hidden_channels, cfg.out_channels)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x).squeeze(-1)


def build_model(cfg: ModelConfig) -> nn.Module:
    """Factory so callers just do `model = build_model(cfg.model)`."""
    if cfg.architecture.lower() == "gcn":
        return GCN(cfg)
    elif cfg.architecture.lower() == "sage":
        return GraphSAGE(cfg)
    else:
        raise ValueError(f"Unknown architecture '{cfg.architecture}'. Use 'gcn' or 'sage'.")
