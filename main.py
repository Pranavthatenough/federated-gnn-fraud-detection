"""
main.py
End-to-end orchestration CLI for the Federated Graph Fraud Detection project.

Examples:
    # Full pipeline, default settings (synthetic data must exist in data/)
    python main.py --mode both

    # Federated only, 6 clients, non-IID split, with differential privacy
    python main.py --mode federated --num-clients 6 --non-iid --enable-dp

    # Generate synthetic data first, then run everything
    python -m src.generate_sample_data --data-dir data --num-nodes 6000
    python main.py --mode both --explain-samples 3
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import torch

from src.centralized_trainer import train_centralized
from src.centralized_trainer import evaluate_on_test as eval_centralized
from src.config import get_config
from src.data_loader import build_graph, partition_clients, summarize_split
from src.explainability import explain_flagged_transactions
from src.federated_trainer import train_federated
from src.federated_trainer import evaluate_on_test as eval_federated
from src.metrics import format_metrics_row
from src.utils import get_device, get_logger, set_seed

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Federated Graph Fraud Detection")
    parser.add_argument("--mode", choices=["centralized", "federated", "both"], default="both")
    parser.add_argument("--architecture", choices=["gcn", "sage"], default="sage")
    parser.add_argument("--num-clients", type=int, default=4)
    parser.add_argument("--num-rounds", type=int, default=15)
    parser.add_argument("--centralized-epochs", type=int, default=100)
    parser.add_argument("--non-iid", action="store_true")
    parser.add_argument("--enable-dp", action="store_true")
    parser.add_argument("--dp-noise-multiplier", type=float, default=0.3)
    parser.add_argument("--explain-samples", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def apply_cli_overrides(cfg, args):
    cfg.model.architecture = args.architecture
    cfg.data.num_clients = args.num_clients
    cfg.data.non_iid = args.non_iid
    cfg.train.federated_rounds = args.num_rounds
    cfg.train.centralized_epochs = args.centralized_epochs
    cfg.train.device = str(get_device(args.device))
    cfg.privacy.enable_dp = args.enable_dp
    cfg.privacy.dp_noise_multiplier = args.dp_noise_multiplier
    cfg.explain.num_samples_to_explain = args.explain_samples
    cfg.data.seed = args.seed
    return cfg


def plot_training_curves(cent_history, fed_history, output_path):
    plt.figure(figsize=(8, 5))
    if cent_history:
        epochs = [h["epoch"] for h in cent_history]
        f1s = [h["f1"] for h in cent_history]
        plt.plot(epochs, f1s, label="Centralized (val F1 per epoch)")
    if fed_history:
        rounds = [h["round"] for h in fed_history]
        f1s = [h["f1"] for h in fed_history]
        # Rescale federated rounds onto the same x-axis span for comparison
        plt.plot(rounds, f1s, label="Federated (val F1 per round)", marker="o")
    plt.xlabel("Epoch / Round")
    plt.ylabel("Validation F1 (illicit class)")
    plt.title("Training Progress: Centralized vs Federated")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved training curves to {output_path}")


def main():
    args = parse_args()
    cfg = get_config()
    cfg = apply_cli_overrides(cfg, args)
    set_seed(cfg.data.seed)

    logger.info(f"Config: mode={args.mode} | arch={cfg.model.architecture} | "
                f"clients={cfg.data.num_clients} | non_iid={cfg.data.non_iid} | "
                f"dp={cfg.privacy.enable_dp} | device={cfg.train.device}")

    logger.info("Loading graph...")
    data = build_graph(cfg)
    cfg.model.in_channels = data.x.shape[1]
    logger.info(f"Graph loaded: {data.x.shape[0]} nodes, {data.edge_index.shape[1]} edges")
    logger.info(summarize_split(data))

    results = {}
    cent_history, fed_history = [], []
    explained_nodes = []

    if args.mode in ("centralized", "both"):
        logger.info("=== Training centralized baseline ===")
        cent_model, cent_history = train_centralized(data, cfg)
        cent_test_metrics = eval_centralized(cent_model, data, cfg)
        results["centralized"] = cent_test_metrics
        logger.info(f"[Centralized] TEST metrics: {cent_test_metrics}")

    if args.mode in ("federated", "both"):
        logger.info("=== Partitioning clients & training federated model ===")
        client_masks = partition_clients(data, cfg)
        for i, mask in enumerate(client_masks):
            logger.info(f"  Client {i}: {int(mask.sum())} local training nodes")

        fed_model, fed_history = train_federated(data, client_masks, cfg)
        fed_test_metrics = eval_federated(fed_model, data, cfg)
        results["federated"] = fed_test_metrics
        logger.info(f"[Federated] TEST metrics: {fed_test_metrics}")

        if args.explain_samples > 0:
            logger.info("=== Running GNNExplainer on flagged transactions ===")
            explained_nodes = explain_flagged_transactions(fed_model, data, cfg)

    # ---- Save metrics JSON ----
    metrics_path = os.path.join(cfg.paths.output_dir, "metrics_comparison.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "config": {
                    "architecture": cfg.model.architecture,
                    "num_clients": cfg.data.num_clients,
                    "non_iid": cfg.data.non_iid,
                    "federated_rounds": cfg.train.federated_rounds,
                    "enable_dp": cfg.privacy.enable_dp,
                },
                "results": results,
                "explained_nodes": explained_nodes,
            },
            f,
            indent=2,
        )
    logger.info(f"Saved metrics to {metrics_path}")

    # ---- Save markdown results table ----
    table_path = os.path.join(cfg.paths.output_dir, "results_table.md")
    with open(table_path, "w") as f:
        f.write("# Results: Centralized vs Federated\n\n")
        f.write("| Setting | Precision | Recall | F1 | Accuracy | ROC-AUC |\n")
        f.write("|---|---|---|---|---|---|\n")
        if "centralized" in results:
            f.write(format_metrics_row("Centralized", results["centralized"]) + "\n")
        if "federated" in results:
            f.write(format_metrics_row("Federated", results["federated"]) + "\n")
    logger.info(f"Saved results table to {table_path}")

    # ---- Save training curves plot ----
    if cent_history or fed_history:
        plot_training_curves(
            cent_history, fed_history,
            os.path.join(cfg.paths.output_dir, "training_curves.png"),
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
