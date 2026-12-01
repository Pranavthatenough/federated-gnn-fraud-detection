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

Making the task realistic (and non-trivial)
-------------------------------------------
A naive generator that shifts every feature of every illicit node makes the
task trivially separable, so every model scores ~100% and comparisons are
meaningless. This generator instead builds in the properties that make real
fraud detection hard, and that make graph structure genuinely useful:

1. Class imbalance: ~10% of *labelled* transactions are illicit, close to
   the real Elliptic ratio. Most transactions are unlabelled.
2. Weak feature signal: only `num_informative` of the 165 features carry
   any signal, and the shift is small relative to the noise.
3. Camouflaged fraud: a fraction of illicit transactions have *no* feature
   shift at all. They look exactly like licit ones in isolation and can
   only be caught through who they transact with.
4. Fraud rings (homophily): illicit transactions preferentially send funds
   to other illicit transactions, so the neighbourhood carries signal that
   a GNN can exploit and a plain MLP cannot.
5. Temporal locality: edges only connect transactions in the same or the
   next time step, as in real payment flows.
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
    illicit_ratio: float = 0.05,
    unknown_ratio: float = 0.50,
    num_informative: int = 24,
    signal_strength: float = 0.5,
    camouflage_ratio: float = 0.35,
    homophily: float = 0.6,
    avg_edges_per_node: int = 3,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Write the three Elliptic-format CSVs to `data_dir` and return summary stats."""
    rng = np.random.default_rng(seed)
    os.makedirs(data_dir, exist_ok=True)

    # ---- Assign nodes to time steps (roughly uniform) ----
    tx_ids = np.arange(1, num_nodes + 1)
    time_steps = rng.integers(1, num_time_steps + 1, size=num_nodes)

    # ---- Assign hidden ground truth (every node is really illicit or licit) ----
    n_illicit = int(num_nodes * illicit_ratio)
    is_illicit = np.zeros(num_nodes, dtype=bool)
    is_illicit[rng.choice(num_nodes, size=n_illicit, replace=False)] = True

    # ---- Hide some labels as "unknown", like the real dataset ----
    is_unknown = rng.random(num_nodes) < unknown_ratio
    labels = np.where(is_illicit, "1", "2").astype(object)
    labels[is_unknown] = "unknown"

    # ---- Features: weak signal on a few informative columns ----
    features = rng.normal(loc=0.0, scale=1.0, size=(num_nodes, num_features))
    informative_cols = rng.choice(num_features, size=num_informative, replace=False)

    illicit_idx = np.where(is_illicit)[0]
    camouflaged = rng.random(len(illicit_idx)) < camouflage_ratio
    visible_idx = illicit_idx[~camouflaged]  # camouflaged nodes get no shift
    shift = rng.normal(loc=signal_strength, scale=0.3, size=(len(visible_idx), num_informative))
    features[np.ix_(visible_idx, informative_cols)] += shift

    feat_cols = [f"feat_{i}" for i in range(1, num_features + 1)]
    features_df = pd.DataFrame(features, columns=feat_cols)
    features_df.insert(0, "time_step", time_steps)
    features_df.insert(0, "txId", tx_ids)

    classes_df = pd.DataFrame({"txId": tx_ids, "class": labels})

    # ---- Edges: temporal locality + fraud rings ----
    # Pre-index nodes by (time step, class) so edge sampling is fast.
    by_time = {t: np.where(time_steps == t)[0] for t in range(1, num_time_steps + 2)}
    by_time_illicit = {t: idx[is_illicit[idx]] for t, idx in by_time.items()}

    src_list, dst_list = [], []
    for i in range(num_nodes):
        t = time_steps[i]
        candidates = np.concatenate([by_time[t], by_time.get(t + 1, np.array([], dtype=int))])
        candidates = candidates[candidates != i]
        if len(candidates) == 0:
            continue
        n_edges = min(rng.poisson(avg_edges_per_node), len(candidates))
        if n_edges == 0:
            continue

        if is_illicit[i]:
            ring = np.concatenate(
                [by_time_illicit[t], by_time_illicit.get(t + 1, np.array([], dtype=int))]
            )
            ring = ring[ring != i]
            targets = []
            for _ in range(n_edges):
                if len(ring) > 0 and rng.random() < homophily:
                    targets.append(rng.choice(ring))
                else:
                    targets.append(rng.choice(candidates))
            targets = np.unique(targets)
        else:
            targets = rng.choice(candidates, size=n_edges, replace=False)

        src_list.extend([tx_ids[i]] * len(targets))
        dst_list.extend(tx_ids[targets].tolist())

    edgelist_df = pd.DataFrame({"txId1": src_list, "txId2": dst_list})

    # ---- Write to disk in the same layout as the real dataset ----
    features_df.to_csv(
        os.path.join(data_dir, "elliptic_txs_features.csv"), index=False, header=False
    )
    classes_df.to_csv(os.path.join(data_dir, "elliptic_txs_classes.csv"), index=False)
    edgelist_df.to_csv(os.path.join(data_dir, "elliptic_txs_edgelist.csv"), index=False)

    known = ~is_unknown
    stats = {
        "nodes": num_nodes,
        "edges": len(edgelist_df),
        "illicit_labelled": int((is_illicit & known).sum()),
        "licit_labelled": int((~is_illicit & known).sum()),
        "unknown": int(is_unknown.sum()),
        "camouflaged_illicit": int(camouflaged.sum()),
    }
    if verbose:
        print(f"Synthetic dataset written to '{data_dir}':")
        print(f"  Nodes: {stats['nodes']} | Edges: {stats['edges']} | Time steps: {num_time_steps}")
        print(
            f"  Labelled illicit: {stats['illicit_labelled']} | "
            f"Labelled licit: {stats['licit_labelled']} | Unknown: {stats['unknown']}"
        )
        print(f"  Camouflaged illicit (no feature signal): {stats['camouflaged_illicit']}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic Elliptic-style data")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--num-nodes", type=int, default=6000)
    parser.add_argument("--signal-strength", type=float, default=0.5,
                        help="Feature shift for visible illicit nodes (higher = easier)")
    parser.add_argument("--camouflage-ratio", type=float, default=0.35,
                        help="Fraction of illicit nodes with no feature signal")
    parser.add_argument("--homophily", type=float, default=0.6,
                        help="Probability an illicit node's edge goes to another illicit node")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generate(
        data_dir=args.data_dir,
        num_nodes=args.num_nodes,
        signal_strength=args.signal_strength,
        camouflage_ratio=args.camouflage_ratio,
        homophily=args.homophily,
        seed=args.seed,
    )
