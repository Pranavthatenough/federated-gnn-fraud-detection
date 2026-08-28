"""
data_loader.py
Loads the Elliptic-format CSVs, builds a single PyTorch Geometric `Data`
object for the full transaction graph, and provides utilities to:
  1. Split nodes into train/val/test masks by time step.
  2. Partition the graph into N "bank" clients for federated learning,
     either by contiguous time-step ranges (IID-ish, realistic default)
     or by a Dirichlet-skewed class distribution (non-IID stress test).

Design note: clients are represented as *masks over the same global graph*
rather than physically separate Data objects. This keeps edges that cross
time-step boundaries intact for message passing while still guaranteeing
that a client's local training loop only ever reads labels/features that
belong to its own mask -- mirroring "each bank only trains on its own data"
without discarding graph structure.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.config import Config


def load_raw_csvs(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features_df = pd.read_csv(cfg.paths.features_csv, header=None)
    classes_df = pd.read_csv(cfg.paths.classes_csv)
    edgelist_df = pd.read_csv(cfg.paths.edgelist_csv)
    return features_df, classes_df, edgelist_df


def build_graph(cfg: Config) -> Data:
    """Construct the full-graph PyG Data object with train/val/test masks."""
    features_df, classes_df, edgelist_df = load_raw_csvs(cfg)

    # First two columns of features_df are txId and time_step.
    features_df.columns = ["txId", "time_step"] + [
        f"feat_{i}" for i in range(features_df.shape[1] - 2)
    ]

    merged = features_df.merge(classes_df, on="txId", how="left")
    merged["class"] = merged["class"].fillna("unknown").astype(str)

    tx_ids = merged["txId"].values
    tx_id_to_idx = {tx: i for i, tx in enumerate(tx_ids)}

    time_steps = torch.tensor(merged["time_step"].values, dtype=torch.long)

    feat_cols = [c for c in merged.columns if c.startswith("feat_")]
    x = torch.tensor(merged[feat_cols].values, dtype=torch.float)

    # Label encoding: 1 = illicit, 0 = licit, -1 = unknown (excluded from loss)
    label_map = {"1": 1, "2": 0, "unknown": -1}
    y = torch.tensor(merged["class"].map(label_map).values, dtype=torch.long)

    # Build edge_index, dropping any edge referencing an unknown txId
    valid_edges = edgelist_df[
        edgelist_df["txId1"].isin(tx_id_to_idx) & edgelist_df["txId2"].isin(tx_id_to_idx)
    ]
    src = valid_edges["txId1"].map(tx_id_to_idx).values
    dst = valid_edges["txId2"].map(tx_id_to_idx).values
    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
    # Make undirected (helps message passing; transaction "direction" is
    # still recoverable via original edgelist if needed downstream)
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.time_step = time_steps
    data.known_mask = y != -1

    _assign_temporal_masks(data, cfg)
    return data


def _assign_temporal_masks(data: Data, cfg: Config) -> None:
    """Train = earliest time steps, val = next slice, test = remainder."""
    dc = cfg.data
    train_cut = dc.train_time_steps
    val_cut = dc.train_time_steps + dc.val_time_steps

    train_mask = (data.time_step <= train_cut) & data.known_mask
    val_mask = (
        (data.time_step > train_cut) & (data.time_step <= val_cut) & data.known_mask
    )
    test_mask = (data.time_step > val_cut) & data.known_mask

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask


def partition_clients(data: Data, cfg: Config) -> List[torch.Tensor]:
    """
    Return a list of boolean masks (one per client), each indicating which
    nodes' *training* labels that client is allowed to use. Only applied
    within data.train_mask -- val/test stay global and untouched so every
    client and the centralized baseline are evaluated identically.
    """
    if cfg.data.non_iid:
        return _partition_non_iid(data, cfg)
    return _partition_by_time(data, cfg)


def _partition_by_time(data: Data, cfg: Config) -> List[torch.Tensor]:
    """Default: split training nodes into contiguous time-step ranges,
    simulating each bank observing a different historical window."""
    num_clients = cfg.data.num_clients
    train_idx = torch.where(data.train_mask)[0]
    train_times = data.time_step[train_idx]

    sorted_unique_times = torch.unique(train_times, sorted=True)
    time_chunks = np.array_split(sorted_unique_times.numpy(), num_clients)

    client_masks = []
    for chunk in time_chunks:
        chunk_set = set(chunk.tolist())
        mask = torch.zeros_like(data.train_mask)
        for idx, t in zip(train_idx.tolist(), train_times.tolist()):
            if t in chunk_set:
                mask[idx] = True
        client_masks.append(mask)
    return client_masks


def _partition_non_iid(data: Data, cfg: Config) -> List[torch.Tensor]:
    """Dirichlet-based class-skewed partition: some clients end up with far
    more illicit examples than others, a common realistic FL challenge."""
    rng = np.random.default_rng(cfg.data.seed)
    num_clients = cfg.data.num_clients
    train_idx = torch.where(data.train_mask)[0].numpy()
    train_labels = data.y[train_idx].numpy()

    client_masks = [torch.zeros_like(data.train_mask) for _ in range(num_clients)]

    for class_val in [0, 1]:
        class_idx = train_idx[train_labels == class_val]
        rng.shuffle(class_idx)
        proportions = rng.dirichlet(np.repeat(cfg.data.non_iid_alpha, num_clients))
        split_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
        splits = np.split(class_idx, split_points)
        for client_id, idx_group in enumerate(splits):
            client_masks[client_id][idx_group] = True

    return client_masks


def summarize_split(data: Data) -> str:
    """Human-readable summary for logging / README generation."""
    def count(mask):
        y = data.y[mask]
        return int(mask.sum()), int((y == 1).sum()), int((y == 0).sum())

    lines = []
    for name, mask in [
        ("Train", data.train_mask),
        ("Val", data.val_mask),
        ("Test", data.test_mask),
    ]:
        total, illicit, licit = count(mask)
        lines.append(f"{name}: {total} nodes ({illicit} illicit / {licit} licit)")
    return "\n".join(lines)
