"""
federated_trainer.py
Manual implementation of Federated Averaging (FedAvg) for the fraud-detection
GNN. No external FL framework is used -- this keeps the mechanism fully
transparent and avoids setup overhead.

Key privacy property: every `FederatedClient` only ever reads the subset of
`train_mask` it was assigned in `data_loader.partition_clients`. The server
never touches raw node features or labels directly -- it only receives
already-trained model *weights* from each client and averages them.
"""

import copy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.config import Config
from src.metrics import evaluate
from src.model import build_model
from src.privacy import privatize_aggregated_update, privatize_client_updates
from src.utils import get_logger

logger = get_logger(__name__)


class FederatedClient:
    """
    Represents one simulated bank. Holds only a reference to the shared graph
    plus its own boolean training mask -- it never sees another client's
    labels, and its local training loop is a self-contained function that
    could, in a real deployment, run on a separate machine.
    """

    def __init__(self, client_id: int, data: Data, local_mask: torch.Tensor, cfg: Config):
        self.client_id = client_id
        self.data = data
        self.local_mask = local_mask
        self.cfg = cfg
        self.num_local_train_nodes = int(local_mask.sum().item())

    def local_train(self, global_state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Load the current global weights, train locally for a few epochs on
        ONLY this client's masked nodes, and return the updated state_dict.
        """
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

        if self.num_local_train_nodes == 0:
            # No training data this round (can happen with skewed non-IID splits)
            return copy.deepcopy(global_state)

        for _ in range(self.cfg.train.local_epochs_per_round):
            optimizer.zero_grad()
            logits = model(self.data.x, self.data.edge_index)
            loss = criterion(
                logits[self.local_mask], self.data.y[self.local_mask].float()
            )
            loss.backward()
            optimizer.step()

        return copy.deepcopy(model.state_dict())


class FederatedServer:
    """Coordinates broadcast -> local train -> collect -> FedAvg aggregate."""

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
        total_weight = sum(client_weights)
        avg_state = copy.deepcopy(client_states[0])
        for key in avg_state:
            avg_state[key] = sum(
                client_states[i][key] * (client_weights[i] / total_weight)
                for i in range(len(client_states))
            )
        return avg_state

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

        new_state = self.fed_avg(client_states, client_weights)

        if self.cfg.privacy.enable_dp:
            new_state = privatize_aggregated_update(
                old_state,
                new_state,
                self.cfg.privacy.dp_noise_multiplier,
                self.cfg.privacy.dp_clip_norm,
            )

        self.global_model.load_state_dict(new_state)


def train_federated(
    data: Data, client_masks: List[torch.Tensor], cfg: Config
) -> Tuple[nn.Module, List[Dict[str, float]]]:
    """
    Runs the full FedAvg loop for cfg.train.federated_rounds rounds and
    returns the final global model plus a per-round validation history.
    """
    device = torch.device(cfg.train.device)
    data = data.to(device)

    server = FederatedServer(cfg)
    clients = [
        FederatedClient(i, data, mask.to(device), cfg)
        for i, mask in enumerate(client_masks)
    ]

    history = []
    for round_idx in range(1, cfg.train.federated_rounds + 1):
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

        logger.info(
            f"[Federated] Round {round_idx:2d}/{cfg.train.federated_rounds} | "
            f"val_f1={val_metrics['f1']:.3f} | val_recall={val_metrics['recall']:.3f} | "
            f"clients_n={[c.num_local_train_nodes for c in clients]}"
        )

    return server.global_model, history


def evaluate_on_test(model: nn.Module, data: Data, cfg: Config) -> Dict[str, float]:
    device = torch.device(cfg.train.device)
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
    return evaluate(logits, data.y, data.test_mask)
