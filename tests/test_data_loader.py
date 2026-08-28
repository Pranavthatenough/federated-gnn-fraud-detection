"""
test_data_loader.py
Basic smoke tests for graph construction and client partitioning. Run with:
    pytest tests/test_data_loader.py -v
Requires synthetic data to already exist in data/ (run
src/generate_sample_data.py first) or point cfg.paths.data_dir at real CSVs.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import get_config
from src.data_loader import build_graph, partition_clients
from src.generate_sample_data import generate


def _make_test_config(tmp_data_dir):
    cfg = get_config()
    cfg.paths.data_dir = tmp_data_dir
    cfg.paths.features_csv = os.path.join(tmp_data_dir, "elliptic_txs_features.csv")
    cfg.paths.classes_csv = os.path.join(tmp_data_dir, "elliptic_txs_classes.csv")
    cfg.paths.edgelist_csv = os.path.join(tmp_data_dir, "elliptic_txs_edgelist.csv")
    return cfg


def test_graph_shapes(tmp_path):
    generate(data_dir=str(tmp_path), num_nodes=500, seed=1)
    cfg = _make_test_config(str(tmp_path))

    data = build_graph(cfg)

    assert data.x.shape[0] == 500
    assert data.edge_index.shape[0] == 2
    assert data.y.shape[0] == 500
    # Every node should be assigned to exactly one of train/val/test/unknown
    known = data.train_mask | data.val_mask | data.test_mask
    assert (known == data.known_mask).all()


def test_masks_are_disjoint(tmp_path):
    generate(data_dir=str(tmp_path), num_nodes=500, seed=1)
    cfg = _make_test_config(str(tmp_path))
    data = build_graph(cfg)

    train_val_overlap = (data.train_mask & data.val_mask).sum()
    val_test_overlap = (data.val_mask & data.test_mask).sum()
    train_test_overlap = (data.train_mask & data.test_mask).sum()

    assert train_val_overlap == 0
    assert val_test_overlap == 0
    assert train_test_overlap == 0


def test_client_partition_covers_train_set(tmp_path):
    generate(data_dir=str(tmp_path), num_nodes=800, seed=1)
    cfg = _make_test_config(str(tmp_path))
    cfg.data.num_clients = 4
    data = build_graph(cfg)

    client_masks = partition_clients(data, cfg)
    assert len(client_masks) == 4

    union_mask = torch.zeros_like(data.train_mask)
    for m in client_masks:
        union_mask |= m

    # Every training node should belong to exactly one client (time-based split)
    assert (union_mask == data.train_mask).all()


def test_non_iid_partition_runs(tmp_path):
    generate(data_dir=str(tmp_path), num_nodes=800, seed=1)
    cfg = _make_test_config(str(tmp_path))
    cfg.data.num_clients = 3
    cfg.data.non_iid = True
    data = build_graph(cfg)

    client_masks = partition_clients(data, cfg)
    assert len(client_masks) == 3
    total_assigned = sum(int(m.sum()) for m in client_masks)
    assert total_assigned > 0
