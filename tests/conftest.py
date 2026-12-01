"""Shared pytest fixtures: a small synthetic graph built once per test session."""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import get_config  # noqa: E402
from src.data_loader import build_graph  # noqa: E402
from src.generate_sample_data import generate  # noqa: E402


def make_config(data_dir: str, output_dir: str):
    """Config pointing at a temporary data/output directory, sized for fast tests."""
    cfg = get_config(data_dir=data_dir, output_dir=output_dir)
    cfg.train.centralized_epochs = 5
    cfg.train.federated_rounds = 3
    cfg.train.local_epochs_per_round = 1
    cfg.model.hidden_channels = 16
    cfg.model.num_layers = 2
    cfg.explain.num_samples_to_explain = 0
    return cfg


@pytest.fixture(scope="session")
def small_data_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    generate(data_dir=str(path), num_nodes=1200, seed=7, verbose=False)
    return str(path)


@pytest.fixture
def small_cfg(small_data_dir, tmp_path):
    return make_config(small_data_dir, str(tmp_path / "outputs"))


@pytest.fixture
def small_graph(small_cfg):
    return build_graph(small_cfg)
