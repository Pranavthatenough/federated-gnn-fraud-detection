"""Every architecture must accept (x, edge_index) and return one logit per node."""

import pytest
import torch

from src.config import ModelConfig
from src.model import ARCHITECTURES, build_model


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_forward_shape(arch):
    cfg = ModelConfig(architecture=arch, in_channels=12, hidden_channels=16, num_layers=2)
    model = build_model(cfg)
    x = torch.randn(30, 12)
    edge_index = torch.randint(0, 30, (2, 80))

    out = model(x, edge_index)

    assert out.shape == (30,)
    assert torch.isfinite(out).all()


def test_mlp_ignores_graph():
    """The MLP baseline must give identical outputs whatever the edges are."""
    cfg = ModelConfig(architecture="mlp", in_channels=8, hidden_channels=16, num_layers=2)
    model = build_model(cfg).eval()
    x = torch.randn(20, 8)

    a = model(x, torch.randint(0, 20, (2, 40)))
    b = model(x, torch.randint(0, 20, (2, 40)))

    assert torch.allclose(a, b)


def test_gnn_uses_graph():
    """A GNN's output should change when the graph changes."""
    cfg = ModelConfig(architecture="sage", in_channels=8, hidden_channels=16, num_layers=2)
    model = build_model(cfg).eval()
    x = torch.randn(20, 8)

    a = model(x, torch.randint(0, 20, (2, 40)))
    b = model(x, torch.randint(0, 20, (2, 40)))

    assert not torch.allclose(a, b)


def test_unknown_architecture_raises():
    with pytest.raises(ValueError):
        build_model(ModelConfig(architecture="transformer"))


def test_gat_heads_must_divide_hidden():
    with pytest.raises(ValueError):
        build_model(ModelConfig(architecture="gat", hidden_channels=10, gat_heads=4))
