"""Metric correctness, including PR-AUC and validation threshold tuning."""

import torch

from src.metrics import evaluate, find_best_threshold


def _logits_from_probs(probs):
    probs = torch.tensor(probs, dtype=torch.float)
    return torch.log(probs / (1 - probs))


def test_perfect_predictions():
    logits = _logits_from_probs([0.9, 0.8, 0.1, 0.2])
    y = torch.tensor([1, 1, 0, 0])
    mask = torch.ones(4, dtype=torch.bool)

    m = evaluate(logits, y, mask)

    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0


def test_threshold_changes_predictions():
    logits = _logits_from_probs([0.4, 0.35, 0.1, 0.2])  # positives score below 0.5
    y = torch.tensor([1, 1, 0, 0])
    mask = torch.ones(4, dtype=torch.bool)

    assert evaluate(logits, y, mask, threshold=0.5)["recall"] == 0.0
    assert evaluate(logits, y, mask, threshold=0.3)["recall"] == 1.0


def test_best_threshold_recovers_separating_cutoff():
    logits = _logits_from_probs([0.4, 0.35, 0.1, 0.2, 0.15])
    y = torch.tensor([1, 1, 0, 0, 0])
    mask = torch.ones(5, dtype=torch.bool)

    threshold, f1 = find_best_threshold(logits, y, mask)

    assert f1 == 1.0
    assert 0.2 < threshold <= 0.35
    assert evaluate(logits, y, mask, threshold=threshold)["f1"] == 1.0


def test_single_class_mask_is_handled():
    logits = _logits_from_probs([0.9, 0.8])
    y = torch.tensor([0, 0])
    mask = torch.ones(2, dtype=torch.bool)

    m = evaluate(logits, y, mask)
    assert m["f1"] == 0.0 and m["pr_auc"] == 0.0
    assert find_best_threshold(logits, y, mask) == (0.5, 0.0)


def test_mask_restricts_evaluation():
    logits = _logits_from_probs([0.9, 0.1, 0.9])
    y = torch.tensor([1, 0, 0])
    mask = torch.tensor([True, True, False])  # the false positive is masked out

    assert evaluate(logits, y, mask)["precision"] == 1.0
