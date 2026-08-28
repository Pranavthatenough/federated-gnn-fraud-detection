"""
centralized_trainer.py
Trains the GNN on the full graph with all data visible at once. This is the
performance ceiling / baseline that the federated setup is compared against.
Uses a weighted BCEWithLogitsLoss to counter the heavy class imbalance
(illicit transactions are rare).
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.config import Config
from src.metrics import evaluate
from src.model import build_model
from src.utils import get_logger

logger = get_logger(__name__)


def train_centralized(
    data: Data, cfg: Config
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """
    Returns the trained model and a per-epoch history of validation metrics,
    so training curves can be plotted later.
    """
    device = torch.device(cfg.train.device)
    model = build_model(cfg.model).to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    pos_weight = torch.tensor([cfg.train.pos_class_weight], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history = []
    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, cfg.train.centralized_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)

        loss = criterion(
            logits[data.train_mask], data.y[data.train_mask].float()
        )
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits_eval = model(data.x, data.edge_index)
        val_metrics = evaluate(logits_eval, data.y, data.val_mask)
        val_metrics["epoch"] = epoch
        val_metrics["train_loss"] = float(loss.item())
        history.append(val_metrics)

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"[Centralized] Epoch {epoch:3d} | loss={loss.item():.4f} | "
                f"val_f1={val_metrics['f1']:.3f} | val_recall={val_metrics['recall']:.3f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)  # restore best checkpoint by val F1

    return model, history


def evaluate_on_test(model: nn.Module, data: Data, cfg: Config) -> Dict[str, float]:
    device = torch.device(cfg.train.device)
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
    return evaluate(logits, data.y, data.test_mask)
