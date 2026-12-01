"""End-to-end smoke tests: the whole pipeline and CLI run and produce sane output."""

import json
import os

import pytest

import main as cli
from src.pipeline import run_experiment


@pytest.mark.parametrize("arch", ["sage", "gat", "mlp"])
def test_run_experiment_both_modes(small_cfg, small_graph, arch):
    small_cfg.model.architecture = arch

    out = run_experiment(small_cfg, mode="both", data=small_graph, explain=False)

    assert set(out["results"]) == {"centralized", "federated"}
    for metrics in out["results"].values():
        for key in ("precision", "recall", "f1", "roc_auc", "pr_auc", "threshold"):
            assert 0.0 <= metrics[key] <= 1.0
    assert len(out["histories"]["federated"]) == small_cfg.train.federated_rounds
    assert sum(out["client_sizes"]) == int(small_graph.train_mask.sum())


def test_progress_callback_is_called(small_cfg, small_graph):
    calls = []
    run_experiment(
        small_cfg, mode="federated", data=small_graph, explain=False,
        progress_callback=lambda stage, step, total, m: calls.append((stage, step, total)),
    )
    assert calls == [("federated", i, 3) for i in range(1, 4)]


def test_cli_writes_outputs(small_data_dir, tmp_path):
    out_dir = tmp_path / "out"
    cli.main([
        "--mode", "both", "--data-dir", small_data_dir, "--output-dir", str(out_dir),
        "--centralized-epochs", "3", "--num-rounds", "2", "--explain-samples", "1",
    ])

    with open(out_dir / "metrics_comparison.json") as f:
        saved = json.load(f)
    assert set(saved["results"]) == {"centralized", "federated"}
    assert len(saved["explained_nodes"]) == 1
    assert os.path.exists(out_dir / "results_table.md")
    assert os.path.exists(out_dir / "training_curves.png")
    assert os.path.exists(out_dir / f"explanation_tx_{saved['explained_nodes'][0]}.png")
