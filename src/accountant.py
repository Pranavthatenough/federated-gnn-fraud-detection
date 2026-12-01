"""
accountant.py
Formal privacy accounting for the DP mechanism in privacy.py, using Rényi
Differential Privacy (RDP; Mironov, 2017).

What is protected
-----------------
Bank-level (client-level) DP: the guarantee bounds how much the final model
can reveal about whether any *single bank* took part at all, i.e. about its
entire dataset, not just one transaction. Neighbouring datasets differ by one
bank's full contribution being replaced with a zero update.

The mechanism (per round)
-------------------------
1. Each bank's update is clipped to L2 norm <= C.
2. The server takes the weighted mean with weights w_i (summing to 1).
3. Gaussian noise N(0, (z * C)^2) is added to the averaged update.

Replacing one bank's update with zero moves the weighted mean by at most
w_i * C, so the L2 sensitivity is max_i(w_i) * C and the *effective* noise
multiplier is

    sigma = (z * C) / (max_i(w_i) * C) = z / max_i(w_i).

Composition and conversion
--------------------------
A Gaussian mechanism with noise multiplier sigma satisfies
(alpha, alpha / (2 sigma^2))-RDP for every order alpha > 1. Every bank takes
part in every round (no subsampling, so no amplification), and RDP composes
additively over T rounds:

    RDP(alpha) = T * alpha / (2 sigma^2)

which is converted to (epsilon, delta)-DP with the tight conversion of
Balle et al. (2020), the same one Opacus uses:

    epsilon = min_alpha [ RDP(alpha) + log((alpha - 1) / alpha)
                          - (log(delta) + log(alpha)) / (alpha - 1) ]

Assumptions: an honest-but-curious server that adds the noise itself, and
weighted-mean (FedAvg) aggregation. Median and trimmed mean have a different
sensitivity, so no epsilon is reported for them.
"""

import math
from typing import Dict, Iterable, List, Optional, Sequence

DEFAULT_ORDERS: List[float] = [1 + x / 10.0 for x in range(1, 100)] + list(range(11, 257))


def effective_noise_multiplier(noise_multiplier: float, client_weights: Sequence[float]) -> float:
    """Noise std relative to sensitivity, given the aggregation weights."""
    total = float(sum(client_weights))
    max_share = max(client_weights) / total
    return noise_multiplier / max_share


def gaussian_rdp(sigma: float, rounds: int, orders: Iterable[float]) -> List[float]:
    """RDP of `rounds` compositions of a Gaussian mechanism, at each order."""
    return [rounds * a / (2 * sigma**2) for a in orders]


def rdp_to_epsilon(rdp: Sequence[float], orders: Sequence[float], delta: float) -> float:
    """Convert an RDP curve to the tightest (epsilon, delta)-DP guarantee."""
    best = math.inf
    for r, a in zip(rdp, orders):
        eps = r + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1)
        best = min(best, eps)
    return max(best, 0.0)


def compute_epsilon(
    noise_multiplier: float,
    rounds: int,
    client_weights: Sequence[float],
    delta: float = 1e-5,
    orders: Optional[Sequence[float]] = None,
) -> float:
    """Bank-level epsilon after `rounds` rounds of clipped, noised FedAvg."""
    if noise_multiplier <= 0:
        return math.inf
    orders = list(orders or DEFAULT_ORDERS)
    sigma = effective_noise_multiplier(noise_multiplier, client_weights)
    return rdp_to_epsilon(gaussian_rdp(sigma, rounds, orders), orders, delta)


def privacy_report(
    noise_multiplier: float,
    rounds: int,
    client_weights: Sequence[float],
    delta: float,
    aggregator: str,
) -> Dict[str, Optional[float]]:
    """Summary dict stored alongside the federated results."""
    if aggregator != "fedavg":
        return {
            "epsilon": None,
            "delta": delta,
            "note": f"epsilon not computed: accounting assumes fedavg, got '{aggregator}'",
        }
    return {
        "epsilon": compute_epsilon(noise_multiplier, rounds, client_weights, delta),
        "delta": delta,
        "noise_multiplier": noise_multiplier,
        "effective_noise_multiplier": effective_noise_multiplier(noise_multiplier, client_weights),
        "rounds": rounds,
    }
