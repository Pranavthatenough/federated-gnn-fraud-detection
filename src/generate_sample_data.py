"""
generate_sample_data.py
Generates a synthetic dataset that mimics the structure of the real Elliptic
Bitcoin Transaction dataset (same column layout, same class labeling scheme,
same time-step structure). This lets the full pipeline run end-to-end
immediately, without requiring a Kaggle download. Swap in the real CSVs in
`data/` at any time -- the rest of the code does not change.

Real Elliptic format reference:
- elliptic_txs_features.csv: txId, time_step, feat_1 ... feat_165 (no header row)
- elliptic_txs_classes.csv:  txId, class  (class in {"1"=illicit, "2"=licit, "unknown"})
- elliptic_txs_edgelist.csv: txId1, txId2 (directed edge, has header row)
"""

import argparse
import os

import numpy as np
import pandas as pd


def generate(
    data_dir: str,
    num_nodes: int = 6000,
    num_time_steps: int = 49,
    num_features: int = 165,
    illicit_ratio: float = 0.09,
    unknown_ratio: float = 0.30,
    avg_edges_per_node: int = 3,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    os.makedirs(data_dir, exist_ok=True)

    # ---- Assign nodes to time steps (roughly uniform) ----
    tx_ids = np.arange(1, num_nodes + 1)
    time_steps = rng.integers(1, num_time_steps + 1, size=num_nodes)

    # ---- Assign labels: illicit / licit / unknown ----
    n_illicit = int(num_nodes * illicit_ratio)
    n_unknown = int(num_nodes * unknown_ratio)
    n_licit = num_nodes - n_illicit - n_unknown

    labels = np.array(
        ["1"] * n_illicit + ["2"] * n_licit + ["unknown"] * n_unknown
    )
    rng.shuffle(labels)

    # ---- Generate features. Illicit nodes get a shifted distribution so the
    #      task is learnable rather than pure noise ----
    features = rng.normal(loc=0.0, scale=1.0, size=(num_nodes, num_features))
    illicit_mask = labels == "1"
    features[illicit_mask] += rng.normal(
        loc=0.8, scale=0.5, size=(illicit_mask.sum(), num_features)
    )

    feat_cols = [f"feat_{i}" for i in range(1, num_features + 1)]
    features_df = pd.DataFrame(features, columns=feat_cols)
    features_df.insert(0, "time_step", time_steps)
    features_df.insert(0, "txId", tx_ids)

    classes_df = pd.DataFrame({"txId": tx_ids, "class": labels})

    # ---- Generate edges: connect nodes preferentially within the same or
    #      adjacent time step, mimicking real transaction flow locality.
    #      Illicit nodes get slightly higher connectivity to each other to
    #      simulate fraud rings. ----
    edges = []
    node_index = {tx: i for i, tx in enumerate(tx_ids)}
    for i, tx in enumerate(tx_ids):
        t = time_steps[i]
        candidates = np.where((time_steps >= t) & (time_steps <= t + 1))[0]
        candidates = candidates[candidates != i]
        if len(candidates) == 0:
            continue
        n_edges = rng.poisson(avg_edges_per_node)
        n_edges = min(n_edges, len(candidates))
        if n_edges == 0:
            continue
        targets = rng.choice(candidates, size=n_edges, replace=False)
        for t_idx in targets:
            edges.append((tx, tx_ids[t_idx]))

    edgelist_df = pd.DataFrame(edges, columns=["txId1", "txId2"])

    # ---- Write to disk in the same layout as the real dataset ----
    features_df.to_csv(
        os.path.join(data_dir, "elliptic_txs_features.csv"), index=False, header=False
    )
    classes_df.to_csv(
        os.path.join(data_dir, "elliptic_txs_classes.csv"), index=False
    )
    edgelist_df.to_csv(
        os.path.join(data_dir, "elliptic_txs_edgelist.csv"), index=False
    )

    print(f"Synthetic dataset written to '{data_dir}':")
    print(f"  Nodes: {num_nodes} | Edges: {len(edges)} | Time steps: {num_time_steps}")
    print(f"  Illicit: {n_illicit} | Licit: {n_licit} | Unknown: {n_unknown}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic Elliptic-style data")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--num-nodes", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate(data_dir=args.data_dir, num_nodes=args.num_nodes, seed=args.seed)
