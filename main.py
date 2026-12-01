"""
main.py
End-to-end orchestration CLI for the Federated Graph Fraud Detection project.

Examples:
    # Generate synthetic data first, then run everything
    python -m src.generate_sample_data --data-dir data --num-nodes 6000
    python main.py --mode both

    # Federated only, 6 clients, non-IID split, with differential privacy
    python main.py --mode federated --num-clients 6 --non-iid --enable-dp

    # Graph attention network instead of GraphSAGE
    python main.py --mode both --architecture gat
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import get_config  # noqa: E402
from src.data_loader import build_graph, summarize_split  # noqa: E402
from src.metrics import METRICS_TABLE_HEADER, format_metrics_row  # noqa: E402
from src.model import ARCHITECTURES  # noqa: E402
from src.pipeline import run_experiment  # noqa: E402
from src.utils import get_device, get_logger  # noqa: E402

logger = get_logger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Federated Graph Fraud Detection")
    parser.add_argument("--mode", choices=["centralized", "federated", "both"], default="both")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="sage")
    parser.add_argument("--num-clients", type=int, default=4)
    parser.add_argument("--num-rounds", type=int, default=15)
    parser.add_argument("--local-epochs", type=int, default=2,
                        help="Local training epochs per client per round")
    parser.add_argument("--centralized-epochs", type=int, default=100)
    parser.add_argument("--non-iid", action="store_true")
    parser.add_argument("--enable-dp", action="store_true")
    parser.add_argument("--dp-noise-multiplier", type=float, default=0.3)
    parser.add_argument("--no-threshold-tuning", action="store_true",
                        help="Use a fixed 0.5 decision threshold instead of tuning on validation")
    parser.add_argument("--explain-samples", type=int, default=3)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def build_config(args):
    cfg = get_config(data_dir=args.data_dir, output_dir=args.output_dir)
    cfg.model.architecture = args.architecture
    cfg.data.num_clients = args.num_clients
    cfg.data.non_iid = args.non_iid
    cfg.train.federated_rounds = args.num_rounds
    cfg.train.local_epochs_per_round = args.local_epochs
    cfg.train.centralized_epochs = args.centralized_epochs
    cfg.train.tune_threshold = not args.no_threshold_tuning
    cfg.train.device = str(get_device(args.device))
    cfg.privacy.enable_dp = args.enable_dp
    cfg.privacy.dp_noise_multiplier = args.dp_noise_multiplier
    cfg.explain.num_samples_to_explain = args.explain_samples
    cfg.data.seed = args.seed
    return cfg


def plot_training_curves(histories, output_path):
    plt.figure(figsize=(8, 5))
    if "centralized" in histories:
        h = histories["centralized"]
        plt.plot([r["epoch"] for r in h], [r["pr_auc"] for r in h],
                 label="Centralized (per epoch)")
    if "federated" in histories:
        h = histories["federated"]
        plt.plot([r["round"] for r in h], [r["pr_auc"] for r in h],
                 label="Federated (per round)", marker="o")
    plt.xlabel("Epoch / Round")
    plt.ylabel("Validation PR-AUC (illicit class)")
    plt.title("Training Progress: Centralized vs Federated")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    logger.info(f"Saved training curves to {output_path}")


def save_outputs(cfg, out):
    results = out["results"]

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
                    "tune_threshold": cfg.train.tune_threshold,
                },
                "results": results,
                "explained_nodes": out["explained_nodes"],
            },
            f,
            indent=2,
        )
    logger.info(f"Saved metrics to {metrics_path}")

    table_path = os.path.join(cfg.paths.output_dir, "results_table.md")
    with open(table_path, "w") as f:
        f.write("# Results: Centralized vs Federated\n\n")
        f.write(METRICS_TABLE_HEADER + "\n")
        for name, metrics in results.items():
            f.write(format_metrics_row(name.capitalize(), metrics) + "\n")
    logger.info(f"Saved results table to {table_path}")

    if out["histories"]:
        plot_training_curves(
            out["histories"], os.path.join(cfg.paths.output_dir, "training_curves.png")
        )


def main(argv=None):
    args = parse_args(argv)
    cfg = build_config(args)

    logger.info(
        f"Config: mode={args.mode} | arch={cfg.model.architecture} | "
        f"clients={cfg.data.num_clients} | non_iid={cfg.data.non_iid} | "
        f"dp={cfg.privacy.enable_dp} | device={cfg.train.device}"
    )

    logger.info("Loading graph...")
    data = build_graph(cfg)
    logger.info(f"Graph loaded: {data.x.shape[0]} nodes, {data.edge_index.shape[1]} edges")
    logger.info(summarize_split(data))

    out = run_experiment(cfg, mode=args.mode, data=data, explain=args.explain_samples > 0)
    save_outputs(cfg, out)
    logger.info("Done.")
    return out


if __name__ == "__main__":
    main()
