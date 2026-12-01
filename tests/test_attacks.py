"""Attack simulation, FedProx, and end-to-end robustness of the aggregators."""

import pytest
import torch

from src.attacks import flip_labels, is_malicious, poison_update
from src.data_loader import partition_clients
from src.federated_trainer import FederatedClient, train_federated
from src.pipeline import evaluate_model


def test_first_clients_are_malicious():
    assert [is_malicious(i, 2) for i in range(4)] == [True, True, False, False]


def test_flip_labels():
    assert torch.equal(flip_labels(torch.tensor([1, 0, 1])), torch.tensor([0, 1, 0]))


def test_sign_flip_reverses_and_scales_update():
    global_state = {"w": torch.tensor([1.0])}
    honest = {"w": torch.tensor([2.0])}  # honest update = +1
    poisoned = poison_update(global_state, honest, "sign_flip", scale=3.0)
    assert torch.isclose(poisoned["w"], torch.tensor([-2.0]))  # 1 - 3 * 1


def test_unknown_attack_raises():
    with pytest.raises(ValueError):
        poison_update({"w": torch.zeros(1)}, {"w": torch.zeros(1)}, "backdoor", 1.0)


def test_fedprox_keeps_client_closer_to_global(small_cfg, small_graph):
    """A large proximal term should shrink how far local training moves the weights."""
    small_cfg.model.in_channels = small_graph.x.shape[1]
    small_cfg.train.local_epochs_per_round = 5
    mask = small_graph.train_mask

    def drift(mu):
        small_cfg.federation.fedprox_mu = mu
        torch.manual_seed(0)
        client = FederatedClient(0, small_graph, mask, small_cfg)
        from src.model import build_model

        torch.manual_seed(1)
        global_state = build_model(small_cfg.model).state_dict()
        torch.manual_seed(2)
        new_state = client.local_train(global_state)
        return sum(((new_state[k] - global_state[k]) ** 2).sum() for k in global_state).item()

    assert drift(mu=100.0) < drift(mu=0.0)


def test_median_survives_attack_that_breaks_fedavg(small_cfg, small_graph):
    """With one sign-flipping bank, robust aggregation should beat FedAvg."""
    small_cfg.model.in_channels = small_graph.x.shape[1]
    small_cfg.data.num_clients = 5
    small_cfg.train.federated_rounds = 5
    small_cfg.attack.num_malicious = 1
    small_cfg.attack.attack_type = "sign_flip"
    small_cfg.attack.scale = 10.0
    masks = partition_clients(small_graph, small_cfg)

    scores = {}
    for agg in ("fedavg", "median"):
        small_cfg.federation.aggregator = agg
        torch.manual_seed(0)
        model, _ = train_federated(small_graph, masks, small_cfg)
        scores[agg] = evaluate_model(model, small_graph, small_cfg)["roc_auc"]

    assert scores["median"] > scores["fedavg"]


def test_too_many_malicious_clients_raises(small_cfg, small_graph):
    small_cfg.model.in_channels = small_graph.x.shape[1]
    small_cfg.attack.num_malicious = small_cfg.data.num_clients
    masks = partition_clients(small_graph, small_cfg)
    with pytest.raises(ValueError):
        train_federated(small_graph, masks, small_cfg)
