"""
pipeline.py
One reusable entry point for a full experiment, shared by the CLI
(`main.py`), the experiment sweep (`experiments/run_sweep.py`) and the
Streamlit dashboard (`app/dashboard.py`), so every surface runs exactly the
same code.

For each trained model the evaluation protocol is:
  1. pick the best checkpoint by validation PR-AUC (inside the trainers)
  2. tune the decision threshold to maximise F1 on the validation set
  3. report test metrics at that fixed threshold (test is never used for tuning)
"""

from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.accountant import privacy_report
from src.centralized_trainer import train_centralized
from src.config import Config
from src.data_loader import build_graph, partition_clients
from src.federated_trainer import train_federated
from src.metrics import evaluate, find_best_threshold
from src.utils import get_logger, set_seed

logger = get_logger(__name__)

ProgressCallback = Optional[Callable[[str, int, int, Dict[str, float]], None]]


@torch.no_grad()
def evaluate_model(model: nn.Module, data: Data, cfg: Config) -> Dict[str, float]:
    """Tune the threshold on validation, then score the test set with it."""
    device = torch.device(cfg.train.device)
    model.eval()
    data = data.to(device)
    logits = model(data.x, data.edge_index)

    threshold = 0.5
    if cfg.train.tune_threshold:
        threshold, _ = find_best_threshold(logits, data.y, data.val_mask)

    metrics = evaluate(logits, data.y, data.test_mask, threshold=threshold)
    metrics["f1_at_0.5"] = evaluate(logits, data.y, data.test_mask, threshold=0.5)["f1"]
    return metrics


def run_experiment(
    cfg: Config,
    mode: str = "both",
    data: Optional[Data] = None,
    explain: bool = True,
    progress_callback: ProgressCallback = None,
) -> Dict:
    """
    Train and evaluate according to `mode` ("centralized", "federated" or
    "both"). Returns a dict with test results, training histories, the
    trained models and the IDs of any explained transactions.
    """
    set_seed(cfg.data.seed)

    if data is None:
        data = build_graph(cfg)
    cfg.model.in_channels = data.x.shape[1]

    out: Dict = {"results": {}, "histories": {}, "models": {}, "explained_nodes": []}

    if mode in ("centralized", "both"):
        logger.info("=== Training centralized baseline ===")
        model, history = train_centralized(data, cfg, progress_callback)
        out["results"]["centralized"] = evaluate_model(model, data, cfg)
        out["histories"]["centralized"] = history
        out["models"]["centralized"] = model
        logger.info(f"[Centralized] TEST metrics: {out['results']['centralized']}")

    if mode in ("federated", "both"):
        logger.info("=== Partitioning clients & training federated model ===")
        set_seed(cfg.data.seed)
        client_masks = partition_clients(data, cfg)
        for i, mask in enumerate(client_masks):
            logger.info(f"  Client {i}: {int(mask.sum())} local training nodes")
        out["client_sizes"] = [int(m.sum()) for m in client_masks]

        model, history = train_federated(data, client_masks, cfg, progress_callback)
        out["results"]["federated"] = evaluate_model(model, data, cfg)
        out["histories"]["federated"] = history
        out["models"]["federated"] = model
        logger.info(f"[Federated] TEST metrics: {out['results']['federated']}")

        if cfg.privacy.enable_dp:
            out["privacy"] = privacy_report(
                noise_multiplier=cfg.privacy.dp_noise_multiplier,
                rounds=cfg.train.federated_rounds,
                client_weights=[max(n, 1) for n in out["client_sizes"]],
                delta=cfg.privacy.dp_delta,
                aggregator=cfg.federation.aggregator,
            )
            eps = out["privacy"]["epsilon"]
            if eps is None:
                logger.info(f"[Privacy] {out['privacy']['note']}")
            else:
                logger.info(
                    f"[Privacy] bank-level ({eps:.2f}, {cfg.privacy.dp_delta:g})-DP "
                    f"after {cfg.train.federated_rounds} rounds"
                )

    # The MLP baseline ignores edges, so there is no subgraph to explain.
    can_explain = cfg.model.architecture != "mlp"
    if explain and can_explain and cfg.explain.num_samples_to_explain > 0 and out["models"]:
        # Explain the federated model when available: it's the one being deployed.
        from src.explainability import explain_flagged_transactions

        target = out["models"].get("federated", out["models"].get("centralized"))
        logger.info("=== Running GNNExplainer on flagged transactions ===")
        out["explained_nodes"] = explain_flagged_transactions(target, data, cfg)

    out["data"] = data
    return out


def results_rows(results: Dict[str, Dict[str, float]]) -> List[Dict[str, float]]:
    """Flatten {setting: metrics} into a list of rows for tables / CSVs."""
    return [{"setting": name, **metrics} for name, metrics in results.items()]
