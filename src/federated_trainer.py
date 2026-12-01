"""
federated_trainer.py
Manual implementation of federated learning for the fraud-detection GNN.
No external FL framework is used -- this keeps every mechanism fully
transparent and avoids setup overhead.

Supported:
- FedAvg (McMahan et al., 2017) and FedProx (Li et al., 2020) local training
- Robust aggregation rules (median, trimmed mean) -- see aggregation.py
- Simulated malicious clients -- see attacks.py
- Optional differential privacy on the shared updates -- see privacy.py

Key privacy property: every `FederatedClient` only ever reads the subset of
`train_mask` it was assigned in `data_loader.partition_clients`. The server
never touches raw node features or labels directly -- it only receives
already-trained model *weights* from each client and aggregates them.
"""

import copy
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.aggregation import aggregate, weighted_mean
from src.attacks import flip_labels, is_malicious, poison_update
from src.config import Config
from src.metrics import evaluate
from src.model import build_model
from src.privacy import privatize_aggregated_update, privatize_client_updates
from src.utils import get_logger

logger = get_logger(__name__)

ProgressCallback = Optional[Callable[[str, int, int, Dict[str, float]], None]]


class FederatedClient:
    """
    Represents one simulated bank. Holds only a reference to the shared graph
    plus its own boolean training mask -- it never sees another client's
    labels, and its local training loop is a self-contained function that
    could, in a real deployment, run on a separate machine.
    """

    def __init__(
        self,
        client_id: int,
        data: Data,
        local_mask: torch.Tensor,
        cfg: Config,
        malicious: bool = False,
    ):
        self.client_id = client_id
        self.data = data
        self.local_mask = local_mask
        self.cfg = cfg
        self.malicious = malicious
        self.num_local_train_nodes = int(local_mask.sum().item())

    def local_train(self, global_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Load the current global weights, train locally for a few epochs on
        ONLY this client's masked nodes, and return the updated state_dict.
        A malicious client returns a poisoned state instead.
        """
        attack = self.cfg.attack.attack_type
        if self.num_local_train_nodes == 0:
            # No training data this round (can happen with skewed non-IID splits)
            honest = copy.deepcopy(global_state)
        else:
            honest = self._train(global_state, flip=self.malicious and attack == "label_flip")

        if self.malicious:
            return poison_update(global_state, honest, attack, self.cfg.attack.scale)
        return honest

    def _train(self, global_state: Dict[str, torch.Tensor], flip: bool) -> Dict[str, torch.Tensor]:

        device = torch.device(self.cfg.train.device)
        model = build_model(self.cfg.model).to(device)
        model.load_state_dict(global_state)
        model.train()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.cfg.train.lr,
            weight_decay=self.cfg.train.weight_decay,
        )
        pos_weight = torch.tensor([self.cfg.train.pos_class_weight], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        labels = self.data.y[self.local_mask].float()
        if flip:
            labels = flip_labels(labels)

        # FedProx: penalise drift from the global weights so heterogeneous
        # (non-IID) clients don't pull the shared model in conflicting directions.
        mu = self.cfg.federation.fedprox_mu
        global_params = [p.detach().clone() for p in model.parameters()] if mu > 0 else None

        for _ in range(self.cfg.train.local_epochs_per_round):
            optimizer.zero_grad()
            logits = model(self.data.x, self.data.edge_index)
            loss = criterion(logits[self.local_mask], labels)
            if global_params is not None:
                prox = sum(
                    ((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params)
                )
                loss = loss + (mu / 2) * prox
            loss.backward()
            optimizer.step()

        return copy.deepcopy(model.state_dict())


class FederatedServer:
    """Coordinates broadcast -> local train -> collect -> aggregate."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        device = torch.device(cfg.train.device)
        self.global_model = build_model(cfg.model).to(device)

    def get_global_state(self) -> Dict[str, torch.Tensor]:
        return copy.deepcopy(self.global_model.state_dict())

    @staticmethod
    def fed_avg(
        client_states: List[Dict[str, torch.Tensor]],
        client_weights: List[float],
    ) -> Dict[str, torch.Tensor]:
        """Weighted average of client state_dicts (weighted by #local samples)."""
        return weighted_mean(client_states, client_weights)

    def aggregate(
        self,
        client_states: List[Dict[str, torch.Tensor]],
        client_weights: List[float],
    ) -> None:
        old_state = self.get_global_state()

        if self.cfg.privacy.enable_dp:
            client_states = privatize_client_updates(
                old_state, client_states, self.cfg.privacy.dp_clip_norm
            )

        fc = self.cfg.federation
        new_state = aggregate(client_states, client_weights, fc.aggregator, fc.trim_ratio)

        if self.cfg.privacy.enable_dp:
            new_state = privatize_aggregated_update(
                old_state,
                new_state,
                self.cfg.privacy.dp_noise_multiplier,
                self.cfg.privacy.dp_clip_norm,
            )

        self.global_model.load_state_dict(new_state)


def train_federated(
    data: Data,
    client_masks: List[torch.Tensor],
    cfg: Config,
    progress_callback: ProgressCallback = None,
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """
    Runs the full federated loop for cfg.train.federated_rounds rounds and
    returns the best global model (by validation PR-AUC, the same selection
    rule as the centralized baseline) plus a per-round validation history.
    """
    device = torch.device(cfg.train.device)
    data = data.to(device)

    server = FederatedServer(cfg)
    num_malicious = cfg.attack.num_malicious
    if num_malicious >= len(client_masks):
        raise ValueError("num_malicious must be smaller than the number of clients")
    clients = [
        FederatedClient(i, data, mask.to(device), cfg, malicious=is_malicious(i, num_malicious))
        for i, mask in enumerate(client_masks)
    ]
    if num_malicious:
        logger.info(
            f"[Federated] {num_malicious} malicious client(s) running a "
            f"'{cfg.attack.attack_type}' attack (scale={cfg.attack.scale})"
        )

    history = []
    best_score, best_state = -1.0, None
    total = cfg.train.federated_rounds

    for round_idx in range(1, total + 1):
        global_state = server.get_global_state()

        client_states = [c.local_train(global_state) for c in clients]
        client_weights = [max(c.num_local_train_nodes, 1) for c in clients]

        server.aggregate(client_states, client_weights)

        server.global_model.eval()
        with torch.no_grad():
            logits = server.global_model(data.x, data.edge_index)
        val_metrics = evaluate(logits, data.y, data.val_mask)
        val_metrics["round"] = round_idx
        history.append(val_metrics)

        if val_metrics["pr_auc"] > best_score:
            best_score = val_metrics["pr_auc"]
            best_state = server.get_global_state()

        if progress_callback is not None:
            progress_callback("federated", round_idx, total, val_metrics)

        logger.info(
            f"[Federated] Round {round_idx:2d}/{total} | "
            f"val_pr_auc={val_metrics['pr_auc']:.3f} | val_f1={val_metrics['f1']:.3f} | "
            f"clients_n={[c.num_local_train_nodes for c in clients]}"
        )

    if best_state is not None:
        server.global_model.load_state_dict(best_state)

    return server.global_model, history
