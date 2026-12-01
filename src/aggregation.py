"""
aggregation.py
Server-side rules for combining client models into a new global model.

- fedavg:       sample-size-weighted mean (McMahan et al., 2017). Optimal when
                every client is honest, but a single malicious client can drag
                the average arbitrarily far.
- median:       coordinate-wise median. Each parameter takes the middle value
                across clients, so a minority of outliers has bounded influence
                (Yin et al., 2018).
- trimmed_mean: for each parameter, drop the `trim_ratio` largest and smallest
                client values and average the rest (Yin et al., 2018). A middle
                ground: more robust than the mean, less wasteful than the median.

Robust rules ignore sample-size weights: if a client could raise its weight
just by claiming more data, weighting would hand an attacker a free lever.
"""

from typing import Dict, List

import torch

AGGREGATORS = ("fedavg", "median", "trimmed_mean")

State = Dict[str, torch.Tensor]


def weighted_mean(states: List[State], weights: List[float]) -> State:
    """Sample-size-weighted average of client state_dicts (FedAvg)."""
    total = float(sum(weights))
    return {
        key: sum(state[key].float() * (w / total) for state, w in zip(states, weights))
        for key in states[0]
    }


def coordinate_median(states: List[State]) -> State:
    """Coordinate-wise median across clients."""
    return {
        key: torch.stack([s[key].float() for s in states]).median(dim=0).values
        for key in states[0]
    }


def trimmed_mean(states: List[State], trim_ratio: float = 0.25) -> State:
    """Coordinate-wise mean after dropping the k highest and k lowest values,
    with k = floor(trim_ratio * num_clients)."""
    n = len(states)
    k = int(trim_ratio * n)
    if 2 * k >= n:
        raise ValueError(
            f"trim_ratio={trim_ratio} trims all {n} clients; use a smaller ratio or more clients"
        )
    out = {}
    for key in states[0]:
        stacked = torch.stack([s[key].float() for s in states]).sort(dim=0).values
        out[key] = stacked[k : n - k].mean(dim=0)
    return out


def aggregate(
    states: List[State], weights: List[float], method: str = "fedavg", trim_ratio: float = 0.25
) -> State:
    """Dispatch to the chosen aggregation rule."""
    if method == "fedavg":
        return weighted_mean(states, weights)
    if method == "median":
        return coordinate_median(states)
    if method == "trimmed_mean":
        return trimmed_mean(states, trim_ratio)
    raise ValueError(f"Unknown aggregator '{method}'. Use one of {AGGREGATORS}.")
