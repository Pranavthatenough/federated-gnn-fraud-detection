"""Aggregation rules: correctness and robustness to a malicious outlier."""

import pytest
import torch

from src.aggregation import aggregate, coordinate_median, trimmed_mean, weighted_mean


def _states(*values):
    return [{"w": torch.tensor(v, dtype=torch.float)} for v in values]


def test_weighted_mean_respects_weights():
    out = weighted_mean(_states([0.0], [4.0]), weights=[1, 3])
    assert torch.isclose(out["w"], torch.tensor([3.0]))


def test_median_is_coordinate_wise():
    out = coordinate_median(_states([1.0, 9.0], [2.0, 1.0], [3.0, 5.0]))
    assert torch.allclose(out["w"], torch.tensor([2.0, 5.0]))


def test_trimmed_mean_drops_extremes():
    # With 4 clients and ratio 0.25, the single highest and lowest are dropped
    out = trimmed_mean(_states([1.0], [2.0], [3.0], [100.0]), trim_ratio=0.25)
    assert torch.isclose(out["w"], torch.tensor([2.5]))


def test_trimmed_mean_rejects_ratio_that_trims_everyone():
    with pytest.raises(ValueError):
        trimmed_mean(_states([1.0], [2.0]), trim_ratio=0.5)


def test_robust_rules_resist_a_huge_outlier():
    honest = [[1.0], [1.1], [0.9], [1.0]]
    attacker = [[1000.0]]
    states = _states(*(honest + attacker))
    weights = [1] * 5

    mean = aggregate(states, weights, "fedavg")["w"].item()
    median = aggregate(states, weights, "median")["w"].item()
    trimmed = aggregate(states, weights, "trimmed_mean", trim_ratio=0.2)["w"].item()

    assert mean > 100  # the mean is dragged far away
    assert abs(median - 1.0) < 0.1
    assert abs(trimmed - 1.0) < 0.1


def test_unknown_aggregator_raises():
    with pytest.raises(ValueError):
        aggregate(_states([1.0]), [1], "krum")
