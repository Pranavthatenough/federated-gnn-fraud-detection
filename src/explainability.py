"""
explainability.py
Uses PyTorch Geometric's built-in GNNExplainer to identify which edges and
features drove a specific transaction's fraud prediction, then renders the
explained subgraph with NetworkX + matplotlib so it's human-interpretable
for an analyst / regulator, satisfying the XAI requirement.
"""

import os
from typing import List

import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import k_hop_subgraph

from src.config import Config
from src.utils import get_logger

logger = get_logger(__name__)


class _WrappedModel(nn.Module):
    """
    GNNExplainer expects a forward(x, edge_index) -> [num_nodes, num_classes]
    style output. Our models emit a single logit per node for BCE; wrap it so
    Explainer sees a 2-column pseudo-softmax it can attribute against.
    """

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model

    def forward(self, x, edge_index):
        logit = self.base_model(x, edge_index)  # [num_nodes]
        prob_illicit = torch.sigmoid(logit)
        return torch.stack([1 - prob_illicit, prob_illicit], dim=1)  # [num_nodes, 2]


def explain_node(
    model: nn.Module, data: Data, node_idx: int, cfg: Config
) -> "torch_geometric.explain.Explanation":
    """Run GNNExplainer for a single target node and return the Explanation object."""
    wrapped = _WrappedModel(model)
    wrapped.eval()

    explainer = Explainer(
        model=wrapped,
        algorithm=GNNExplainer(epochs=cfg.explain.epochs, lr=cfg.explain.lr),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="probs",
        ),
    )

    explanation = explainer(data.x, data.edge_index, index=node_idx)
    return explanation


def visualize_explanation(
    explanation, data: Data, node_idx: int, output_path: str, top_k_edges: int = 15
) -> None:
    """
    Draws the 2-hop neighborhood of `node_idx`, coloring the target node red,
    other nodes by predicted class, and scaling edge width by the
    GNNExplainer-derived edge importance mask.
    """
    subset, sub_edge_index, mapping, edge_mask_hop = k_hop_subgraph(
        node_idx, num_hops=2, edge_index=data.edge_index, relabel_nodes=True
    )

    edge_importance = explanation.edge_mask[edge_mask_hop].detach().cpu().numpy()
    labels_sub = data.y[subset].cpu().numpy()

    G = nx.Graph()
    for i in range(subset.size(0)):
        G.add_node(i, label=int(labels_sub[i]))

    edges = sub_edge_index.t().tolist()
    # Keep only the top-k most important edges for a readable plot
    if len(edges) > top_k_edges:
        top_idx = edge_importance.argsort()[-top_k_edges:]
        edges = [edges[i] for i in top_idx]
        edge_importance = edge_importance[top_idx]

    for (u, v), w in zip(edges, edge_importance):
        G.add_edge(u, v, weight=float(w))

    target_local_idx = int(mapping[0])

    node_colors = []
    for i in range(subset.size(0)):
        if i == target_local_idx:
            node_colors.append("#d62728")  # target = red
        elif labels_sub[i] == 1:
            node_colors.append("#ff9896")  # illicit neighbor = light red
        elif labels_sub[i] == 0:
            node_colors.append("#98df8a")  # licit neighbor = light green
        else:
            node_colors.append("#c7c7c7")  # unknown = grey

    weights = [G[u][v]["weight"] * 4 + 0.5 for u, v in G.edges()]

    plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=300)
    nx.draw_networkx_edges(G, pos, width=weights, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=7)
    plt.title(f"GNNExplainer subgraph - Transaction node {node_idx}\n"
              f"(red = flagged transaction, edge width = importance)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved explanation visualization to {output_path}")


def explain_flagged_transactions(
    model: nn.Module, data: Data, cfg: Config
) -> List[int]:
    """
    Selects up to `cfg.explain.num_samples_to_explain` test-set nodes the
    model predicts as illicit, explains each, and saves a PNG per node.
    Returns the list of explained node indices for logging/README purposes.
    """
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = torch.sigmoid(logits)

    test_idx = torch.where(data.test_mask)[0]
    test_probs = probs[test_idx]
    flagged_order = test_idx[test_probs.argsort(descending=True)]

    explained_nodes = []
    n = min(cfg.explain.num_samples_to_explain, len(flagged_order))
    for i in range(n):
        node_idx = int(flagged_order[i].item())
        logger.info(f"Explaining node {node_idx} (predicted illicit prob={probs[node_idx]:.3f})")
        explanation = explain_node(model, data, node_idx, cfg)
        out_path = os.path.join(cfg.paths.output_dir, f"explanation_tx_{node_idx}.png")
        visualize_explanation(explanation, data, node_idx, out_path)
        explained_nodes.append(node_idx)

    return explained_nodes
