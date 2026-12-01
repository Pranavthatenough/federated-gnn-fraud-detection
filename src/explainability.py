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


def draw_explanation(explanation, data: Data, node_idx: int, top_k_edges: int = 15):
    """
    Draw the 2-hop neighbourhood of `node_idx` and return the matplotlib
    figure: the target node in red, neighbours coloured by their true label,
    and edge width scaled by the GNNExplainer edge-importance mask. Only the
    `top_k_edges` most important edges are kept so the plot stays readable.
    """
    subset, sub_edge_index, mapping, edge_mask_hop = k_hop_subgraph(
        node_idx, num_hops=2, edge_index=data.edge_index, relabel_nodes=True
    )

    edge_importance = explanation.edge_mask[edge_mask_hop].detach().cpu().numpy()
    labels_sub = data.y[subset].cpu().numpy()
    target_local_idx = int(mapping[0])

    edges = sub_edge_index.t().tolist()
    if len(edges) > top_k_edges:
        top_idx = edge_importance.argsort()[-top_k_edges:]
        edges = [edges[i] for i in top_idx]
        edge_importance = edge_importance[top_idx]

    G = nx.Graph()
    G.add_node(target_local_idx)
    for (u, v), w in zip(edges, edge_importance):
        # undirected graph: keep the strongest importance seen for each pair
        if G.has_edge(u, v):
            G[u][v]["weight"] = max(G[u][v]["weight"], float(w))
        else:
            G.add_edge(u, v, weight=float(w))

    def color(i):
        if i == target_local_idx:
            return "#d62728"  # flagged transaction = red
        return {1: "#ff9896", 0: "#98df8a"}.get(int(labels_sub[i]), "#c7c7c7")

    nodes = list(G.nodes())
    max_w = max([d["weight"] for _, _, d in G.edges(data=True)] + [1e-9])
    widths = [0.5 + 5.0 * d["weight"] / max_w for _, _, d in G.edges(data=True)]

    fig, ax = plt.subplots(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=42)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=[color(i) for i in nodes],
                           node_size=[500 if i == target_local_idx else 300 for i in nodes],
                           edgecolors="black", linewidths=0.5, ax=ax)
    nx.draw_networkx_edges(G, pos, width=widths, alpha=0.6, ax=ax)
    nx.draw_networkx_labels(G, pos, labels={i: str(int(subset[i])) for i in nodes},
                            font_size=6, ax=ax)

    legend = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="black",
                   markersize=9, label=lbl)
        for c, lbl in [("#d62728", "flagged transaction"), ("#ff9896", "known illicit"),
                       ("#98df8a", "known licit"), ("#c7c7c7", "unlabelled")]
    ]
    ax.legend(handles=legend, loc="lower left", fontsize=8, frameon=True)
    ax.set_title(f"Why was transaction {node_idx} flagged?\n"
                 f"(edge width = GNNExplainer importance, top {top_k_edges} edges)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def top_features(explanation, node_idx: int, k: int = 10) -> List[tuple]:
    """Return the k input features with the highest GNNExplainer importance
    for the target node, as (feature_index, importance) pairs."""
    mask = explanation.node_mask[node_idx].detach().cpu()
    values, idx = mask.topk(min(k, mask.numel()))
    return [(int(i), float(v)) for i, v in zip(idx, values)]


def visualize_explanation(
    explanation, data: Data, node_idx: int, output_path: str, top_k_edges: int = 15
) -> None:
    """Draw the explanation subgraph and save it to `output_path`."""
    fig = draw_explanation(explanation, data, node_idx, top_k_edges)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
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
