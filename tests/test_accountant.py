"""Privacy accountant: closed-form checks and the properties epsilon must satisfy."""

import math

import pytest

from src.accountant import (
    compute_epsilon,
    effective_noise_multiplier,
    gaussian_rdp,
    privacy_report,
    rdp_to_epsilon,
)


def test_effective_noise_uses_largest_client_share():
    # Largest client holds half the data -> sensitivity is C/2 -> sigma doubles
    assert effective_noise_multiplier(1.0, [2, 1, 1]) == pytest.approx(2.0)
    assert effective_noise_multiplier(1.0, [1, 1, 1, 1]) == pytest.approx(4.0)


def test_gaussian_rdp_closed_form():
    assert gaussian_rdp(sigma=2.0, rounds=3, orders=[2.0]) == [pytest.approx(3 * 2 / 8)]


def test_conversion_matches_hand_computation():
    # Single order alpha=2, RDP=1, delta=1e-5:
    # eps = 1 + log(1/2) - (log(1e-5) + log(2)) / 1
    expected = 1 + math.log(0.5) - (math.log(1e-5) + math.log(2))
    assert rdp_to_epsilon([1.0], [2.0], 1e-5) == pytest.approx(expected)


def test_known_value_single_gaussian():
    # One Gaussian mechanism with sigma=1, delta=1e-5. Optimising the RDP bound
    # over alpha gives about 4.73, matching Opacus' RDP accountant for this setting.
    eps = compute_epsilon(noise_multiplier=0.25, rounds=1, client_weights=[1, 1, 1, 1])
    assert 4.0 < eps < 5.0


def test_more_noise_means_less_epsilon():
    weights = [1, 1, 1, 1]
    assert compute_epsilon(1.0, 10, weights) < compute_epsilon(0.5, 10, weights)


def test_more_rounds_means_more_epsilon():
    weights = [1, 1, 1, 1]
    assert compute_epsilon(0.5, 20, weights) > compute_epsilon(0.5, 5, weights)


def test_smaller_delta_means_more_epsilon():
    weights = [1, 1, 1, 1]
    assert compute_epsilon(0.5, 10, weights, delta=1e-7) > compute_epsilon(0.5, 10, weights, delta=1e-3)


def test_no_noise_is_infinite_epsilon():
    assert compute_epsilon(0.0, 10, [1, 1]) == math.inf


def test_report_skips_robust_aggregators():
    report = privacy_report(1.0, 10, [1, 1, 1], 1e-5, aggregator="median")
    assert report["epsilon"] is None and "fedavg" in report["note"]


def test_pipeline_reports_epsilon(small_cfg, small_graph):
    from src.pipeline import run_experiment

    small_cfg.privacy.enable_dp = True
    small_cfg.privacy.dp_noise_multiplier = 1.0
    out = run_experiment(small_cfg, mode="federated", data=small_graph, explain=False)

    assert out["privacy"]["epsilon"] > 0
    assert out["privacy"]["rounds"] == small_cfg.train.federated_rounds
