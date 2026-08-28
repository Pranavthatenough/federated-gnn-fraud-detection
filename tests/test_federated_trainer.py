"""
test_federated_trainer.py
Tests the core FedAvg mechanics in isolation from real training, so bugs in
averaging logic are caught independently of model convergence behavior.
Run with:
    pytest tests/test_federated_trainer.py -v
"""

import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.federated_trainer import FederatedServer
from src.config import get_config


def test_fed_avg_simple_mean():
    """With equal weights, FedAvg should equal a plain arithmetic mean."""
    state_a = {"w": torch.tensor([1.0, 2.0, 3.0])}
    state_b = {"w": torch.tensor([3.0, 4.0, 5.0])}

    avg = FederatedServer.fed_avg([state_a, state_b], client_weights=[1.0, 1.0])

    expected = torch.tensor([2.0, 3.0, 4.0])
    assert torch.allclose(avg["w"], expected)


def test_fed_avg_weighted_by_client_size():
    """A client with 3x the samples should be weighted 3x as heavily."""
    state_a = {"w": torch.tensor([0.0])}
    state_b = {"w": torch.tensor([4.0])}

    # client_a has 1 sample, client_b has 3 samples -> weighted avg = (0*1 + 4*3)/4 = 3.0
    avg = FederatedServer.fed_avg([state_a, state_b], client_weights=[1.0, 3.0])

    assert torch.isclose(avg["w"], torch.tensor([3.0]))


def test_fed_avg_multi_key_state_dict():
    """FedAvg must average every parameter tensor independently, not just one key."""
    state_a = {"w1": torch.tensor([1.0, 1.0]), "w2": torch.tensor([10.0])}
    state_b = {"w1": torch.tensor([3.0, 5.0]), "w2": torch.tensor([20.0])}

    avg = FederatedServer.fed_avg([state_a, state_b], client_weights=[1.0, 1.0])

    assert torch.allclose(avg["w1"], torch.tensor([2.0, 3.0]))
    assert torch.allclose(avg["w2"], torch.tensor([15.0]))


def test_server_initializes_model():
    cfg = get_config()
    cfg.model.in_channels = 10
    server = FederatedServer(cfg)
    state = server.get_global_state()
    assert len(state) > 0
    assert all(isinstance(v, torch.Tensor) for v in state.values())
