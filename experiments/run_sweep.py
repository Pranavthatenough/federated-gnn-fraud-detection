"""
run_sweep.py
Runs the project's full comparison grid over several random seeds and writes
committed, reproducible results:

    results/sweep_results.csv     one row per (experiment, setting, seed)
    results/RESULTS.md            mean +/- std tables
    results/*.png                 charts used in the README

Experiments
-----------
1. architectures: MLP vs GCN vs GraphSAGE vs GAT, centralized and federated
2. federation:    IID vs non-IID clients, FedAvg vs FedProx
3. robustness:    one malicious bank (3 attacks) x 3 aggregation rules
4. privacy:       noise multiplier vs bank-level epsilon vs PR-AUC

Usage:
    python experiments/run_sweep.py                 # full sweep (~15 min on a laptop CPU)
    python experiments/run_sweep.py --quick         # tiny smoke version
    python experiments/run_sweep.py --only privacy  # a single experiment
"""

import argparse
import csv
import logging
import os
import shutil
import sys
import time
import warnings
from collections import defaultdict
from typing import Callable, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.config import Config, get_config  # noqa: E402
from src.data_loader import build_graph  # noqa: E402
from src.generate_sample_data import generate  # noqa: E402
from src.pipeline import run_experiment  # noqa: E402

EXPERIMENTS = ("architectures", "federation", "robustness", "privacy")
METRICS = ("pr_auc", "f1", "roc_auc", "precision", "recall")


def quiet_logs():
    warnings.filterwarnings("ignore")
    for name, logger in logging.Logger.manager.loggerDict.items():
        if isinstance(logger, logging.Logger):
            logger.setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Experiment grid: each entry is (setting label, mode, config modifier)
# ---------------------------------------------------------------------------

def _set(**changes) -> Callable[[Config], None]:
    """Build a modifier that sets dotted config fields, e.g. model__architecture."""

    def apply(cfg: Config) -> None:
        for dotted, value in changes.items():
            section, attr = dotted.split("__")
            setattr(getattr(cfg, section), attr, value)

    return apply


def grid() -> Dict[str, List]:
    attack = dict(attack__num_malicious=1, attack__scale=5.0)
    return {
        "architectures": [
            (arch, "both", _set(model__architecture=arch))
            for arch in ("mlp", "gcn", "sage", "gat")
        ],
        "federation": [
            ("IID + FedAvg", "federated", _set()),
            ("Non-IID + FedAvg", "federated", _set(data__non_iid=True)),
            ("Non-IID + FedProx (mu=0.01)", "federated",
             _set(data__non_iid=True, federation__fedprox_mu=0.01)),
            ("Non-IID + FedProx (mu=0.1)", "federated",
             _set(data__non_iid=True, federation__fedprox_mu=0.1)),
        ],
        "robustness": [
            (f"{atk} | {agg}", "federated",
             _set(federation__aggregator=agg, attack__attack_type=atk,
                  **(attack if atk != "none" else {})))
            for atk in ("none", "sign_flip", "gaussian", "label_flip")
            for agg in ("fedavg", "median", "trimmed_mean")
        ],
        "privacy": [
            ("no DP", "federated", _set())
        ] + [
            (f"z={z}", "federated",
             _set(privacy__enable_dp=True, privacy__dp_noise_multiplier=z))
            for z in (0.005, 0.01, 0.02, 0.05, 0.25, 1.0)
        ],
    }


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run_grid(args, data_dir: str) -> List[Dict]:
    rows = []
    experiments = [args.only] if args.only else EXPERIMENTS
    seeds = list(range(42, 42 + args.seeds))
    base_cfg = get_config(data_dir=data_dir, output_dir=os.path.join(args.out, "_tmp"))
    data = build_graph(base_cfg)

    for exp in experiments:
        for label, mode, modify in grid()[exp]:
            for seed in seeds:
                cfg = get_config(data_dir=data_dir, output_dir=os.path.join(args.out, "_tmp"))
                cfg.data.seed = seed
                cfg.explain.num_samples_to_explain = 0
                if args.quick:
                    cfg.train.centralized_epochs = 5
                    cfg.train.federated_rounds = 2
                modify(cfg)

                start = time.time()
                out = run_experiment(cfg, mode=mode, data=data, explain=False)
                elapsed = time.time() - start

                eps = (out.get("privacy") or {}).get("epsilon")
                for training, metrics in out["results"].items():
                    rows.append({
                        "experiment": exp,
                        "setting": label,
                        "training": training,
                        "seed": seed,
                        **{m: round(metrics[m], 4) for m in METRICS},
                        "epsilon": "" if eps is None else round(eps, 2),
                        "seconds": round(elapsed, 1),
                    })
                print(f"  [{exp}] {label:32s} seed={seed} "
                      f"pr_auc={out['results'][list(out['results'])[-1]]['pr_auc']:.3f} "
                      f"({elapsed:.0f}s)", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def load_rows(csv_path: str) -> List[Dict]:
    """Read a saved sweep_results.csv back into typed rows."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["seed"] = int(r["seed"])
        for m in METRICS:
            r[m] = float(r[m])
        r["epsilon"] = float(r["epsilon"]) if r["epsilon"] != "" else ""
    return rows


def summarise(rows: List[Dict]) -> Dict:
    """Group rows by (experiment, setting, training) -> {metric: (mean, std)}."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["experiment"], r["setting"], r["training"])].append(r)
    summary = {}
    for key, rs in groups.items():
        stats = {m: (np.mean([r[m] for r in rs]), np.std([r[m] for r in rs])) for m in METRICS}
        eps = [r["epsilon"] for r in rs if r["epsilon"] != ""]
        stats["epsilon"] = eps[0] if eps else None
        stats["n"] = len(rs)
        summary[key] = stats
    return summary


def fmt(stat) -> str:
    mean, std = stat
    return f"{mean:.3f} ± {std:.3f}"


def write_markdown(summary: Dict, path: str, n_seeds: int, data_stats: Dict) -> None:
    order = list(dict.fromkeys(k[:2] for k in summary))  # preserve run order
    lines = [
        "# Experiment Results",
        "",
        "Generated by `python experiments/run_sweep.py`. Every number is the mean ± std "
        f"over {n_seeds} random seed{'s' if n_seeds != 1 else ''} on the same synthetic dataset "
        f"({data_stats['nodes']:,} transactions, {data_stats['edges']:,} edges, "
        f"{data_stats['illicit_labelled']} labelled illicit vs {data_stats['licit_labelled']:,} "
        "labelled licit). All metrics are for the illicit class on the held-out future "
        "time steps, with the decision threshold tuned on validation.",
        "",
    ]

    titles = {
        "architectures": "1. Model architectures",
        "federation": "2. Federation under heterogeneous (non-IID) banks",
        "robustness": "3. Robustness to one malicious bank (out of 4)",
        "privacy": "4. Privacy vs utility (bank-level differential privacy, delta = 1e-5)",
    }

    for exp in EXPERIMENTS:
        keys = [k for k in summary if k[0] == exp]
        if not keys:
            continue
        lines += [f"## {titles[exp]}", ""]
        if exp == "architectures":
            lines += ["| Model | Training | PR-AUC | F1 | ROC-AUC |", "|---|---|---|---|---|"]
            for e, s in order:
                if e != exp:
                    continue
                for training in ("centralized", "federated"):
                    st = summary.get((e, s, training))
                    if st:
                        lines.append(f"| {s.upper()} | {training} | {fmt(st['pr_auc'])} | "
                                     f"{fmt(st['f1'])} | {fmt(st['roc_auc'])} |")
        elif exp == "privacy":
            lines += ["| Noise | Bank-level ε | PR-AUC | F1 | ROC-AUC |", "|---|---|---|---|---|"]
            for e, s in order:
                if e != exp:
                    continue
                st = summary[(e, s, "federated")]
                eps = st["epsilon"]
                eps = "∞" if eps is None else (f"{eps:,.0f}" if eps >= 100 else f"{eps:.2f}")
                lines.append(f"| {s} | {eps} | {fmt(st['pr_auc'])} | {fmt(st['f1'])} | "
                             f"{fmt(st['roc_auc'])} |")
        elif exp == "robustness":
            names = {"none": "no attack", "sign_flip": "sign flip", "gaussian": "gaussian noise",
                     "label_flip": "label flip"}
            lines += ["| Attack | Aggregator | PR-AUC | F1 | ROC-AUC |", "|---|---|---|---|---|"]
            for e, s in order:
                if e != exp:
                    continue
                st = summary[(e, s, "federated")]
                attack, agg = [part.strip() for part in s.split("|")]
                lines.append(f"| {names.get(attack, attack)} | {agg} | {fmt(st['pr_auc'])} | "
                             f"{fmt(st['f1'])} | {fmt(st['roc_auc'])} |")
        else:
            lines += ["| Setting | PR-AUC | F1 | ROC-AUC |", "|---|---|---|---|"]
            for e, s in order:
                if e != exp:
                    continue
                st = summary[(e, s, "federated")]
                lines.append(f"| {s} | {fmt(st['pr_auc'])} | {fmt(st['f1'])} | "
                             f"{fmt(st['roc_auc'])} |")
        lines.append("")

    with open(path, "w") as f:
        f.write("\n".join(lines))


def _bar(ax, labels, means, stds, colors=None):
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def plot_architectures(summary, path):
    archs = [s for (e, s, t) in summary if e == "architectures" and t == "centralized"]
    if not archs:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(archs))
    w = 0.38
    for i, (training, color) in enumerate([("centralized", "#4C72B0"), ("federated", "#DD8452")]):
        means = [summary[("architectures", a, training)]["pr_auc"][0] for a in archs]
        stds = [summary[("architectures", a, training)]["pr_auc"][1] for a in archs]
        ax.bar(x + (i - 0.5) * w, means, w, yerr=stds, capsize=4, label=training.capitalize(),
               color=color, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([a.upper() for a in archs])
    ax.set_ylabel("Test PR-AUC (illicit class)")
    ax.set_title("Graph models beat the graph-blind MLP; federated stays close to centralized")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_robustness(summary, path):
    attacks = ["none", "sign_flip", "gaussian", "label_flip"]
    aggs = [("fedavg", "#C44E52"), ("median", "#55A868"), ("trimmed_mean", "#4C72B0")]
    if ("robustness", "none | fedavg", "federated") not in summary:
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(attacks))
    w = 0.27
    for i, (agg, color) in enumerate(aggs):
        st = [summary[("robustness", f"{a} | {agg}", "federated")]["roc_auc"] for a in attacks]
        ax.bar(x + (i - 1) * w, [s[0] for s in st], w, yerr=[s[1] for s in st], capsize=3,
               label=agg, color=color, edgecolor="black", linewidth=0.5)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="random guessing")
    ax.set_xticks(x)
    ax.set_xticklabels(["no attack", "sign flip", "gaussian noise", "label flip"])
    ax.set_ylabel("Test ROC-AUC")
    ax.set_ylim(0.3, 1.08)
    ax.set_title("One malicious bank breaks FedAvg; robust aggregation holds up")
    ax.legend(loc="upper center", ncol=4, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_privacy(summary, path):
    keys = [k for k in summary if k[0] == "privacy" and summary[k]["epsilon"] is not None]
    if not keys:
        return
    keys.sort(key=lambda k: summary[k]["epsilon"])
    eps = [summary[k]["epsilon"] for k in keys]
    mean = [summary[k]["pr_auc"][0] for k in keys]
    std = [summary[k]["pr_auc"][1] for k in keys]
    no_dp = summary.get(("privacy", "no DP", "federated"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(eps, mean, yerr=std, marker="o", capsize=4, color="#8172B2", label="With DP")
    if no_dp:
        ax.axhline(no_dp["pr_auc"][0], color="#55A868", linestyle="--", label="No DP")
    for e, m, k in zip(eps, mean, keys):
        ax.annotate(k[1], (e, m), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Bank-level ε (log scale; lower = stronger privacy)")
    ax.set_ylabel("Test PR-AUC (illicit class)")
    ax.set_title("With only 4 banks, meaningful privacy (small ε) costs almost all utility")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_example_explanation(data_dir: str, out_dir: str):
    """
    Train one federated GAT model and save a GNNExplainer plot for the README.
    For illustration it picks a *correctly* flagged illicit test transaction,
    preferring one whose neighbourhood contains known illicit counterparties.
    """
    import matplotlib.pyplot as plt
    import torch

    from src.explainability import draw_explanation, explain_node

    cfg = get_config(data_dir=data_dir, output_dir=os.path.join(out_dir, "_tmp"))
    cfg.model.architecture = "gat"
    out = run_experiment(cfg, mode="federated", explain=False)
    model, data = out["models"]["federated"], out["data"]

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(data.x, data.edge_index))
    test_idx = torch.where(data.test_mask & (data.y == 1))[0]
    top = test_idx[probs[test_idx].argsort(descending=True)][:30]

    src, dst = data.edge_index
    def illicit_neighbours(n):
        return int((data.y[dst[src == n]] == 1).sum())

    node = int(max(top.tolist(), key=lambda n: (illicit_neighbours(n), float(probs[n]))))
    explanation = explain_node(model, data, node, cfg)
    fig = draw_explanation(explanation, data, node)
    fig.savefig(os.path.join(out_dir, "example_explanation.png"), dpi=150)
    plt.close(fig)
    print(f"Example explanation: transaction {node} (p_illicit={float(probs[node]):.2f}, "
          f"{illicit_neighbours(node)} known illicit neighbours)")


def main():
    parser = argparse.ArgumentParser(description="Run the full experiment sweep")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--num-nodes", type=int, default=12000)
    parser.add_argument("--only", choices=EXPERIMENTS, default=None)
    parser.add_argument("--quick", action="store_true", help="Tiny smoke version for CI")
    parser.add_argument("--report-only", action="store_true",
                        help="Rebuild RESULTS.md and charts from an existing sweep_results.csv")
    parser.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = parser.parse_args()
    if args.quick:
        args.seeds, args.num_nodes = 1, 1500

    quiet_logs()
    os.makedirs(args.out, exist_ok=True)
    data_dir = os.path.join(ROOT, "data", "sweep")
    print(f"Generating synthetic dataset ({args.num_nodes} nodes) in {data_dir} ...")
    data_stats = generate(data_dir=data_dir, num_nodes=args.num_nodes, seed=42, verbose=False)
    quiet_logs()

    start = time.time()
    csv_path = os.path.join(args.out, "sweep_results.csv")
    if args.report_only:
        rows = load_rows(csv_path)
        args.seeds = len({r["seed"] for r in rows})
    else:
        rows = run_grid(args, data_dir)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary = summarise(rows)
    write_markdown(summary, os.path.join(args.out, "RESULTS.md"), args.seeds, data_stats)
    plot_architectures(summary, os.path.join(args.out, "architectures.png"))
    plot_robustness(summary, os.path.join(args.out, "robustness.png"))
    plot_privacy(summary, os.path.join(args.out, "privacy_tradeoff.png"))
    if not args.only and not args.report_only:
        save_example_explanation(data_dir, args.out)

    shutil.rmtree(os.path.join(args.out, "_tmp"), ignore_errors=True)
    print(f"Done in {(time.time() - start) / 60:.1f} min. Results in {args.out}")


if __name__ == "__main__":
    main()
