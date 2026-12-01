"""
centralized_trainer.py
Trains the GNN on the full graph with all data visible at once. This is the
performance ceiling / baseline that the federated setup is compared against.
Uses a weighted BCEWithLogitsLoss to counter the heavy class imbalance
(illicit transactions are rare).
"""

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.config import Config
from src.metrics import evaluate
from src.model import build_model
from src.utils import get_logger

logger = get_logger(__name__)

ProgressCallback = Optional[Callable[[str, int, int, Dict[str, float]], None]]


def train_centralized(
    data: Data, cfg: Config, progress_callback: ProgressCallback = None
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """
    Returns the best model (by validation PR-AUC) and a per-epoch history of
    validation metrics, so training curves can be plotted later.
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
    best_score = -1.0
    best_state = None
    total = cfg.train.centralized_epochs

    for epoch in range(1, total + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)

        loss = criterion(logits[data.train_mask], data.y[data.train_mask].float())
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits_eval = model(data.x, data.edge_index)
        val_metrics = evaluate(logits_eval, data.y, data.val_mask)
        val_metrics["epoch"] = epoch
        val_metrics["train_loss"] = float(loss.item())
        history.append(val_metrics)

        if val_metrics["pr_auc"] > best_score:
            best_score = val_metrics["pr_auc"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if progress_callback is not None:
            progress_callback("centralized", epoch, total, val_metrics)

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"[Centralized] Epoch {epoch:3d} | loss={loss.item():.4f} | "
                f"val_pr_auc={val_metrics['pr_auc']:.3f} | val_f1={val_metrics['f1']:.3f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)  # restore best checkpoint by val PR-AUC

    return model, history
