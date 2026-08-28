"""
privacy.py
Lightweight, opt-in differential-privacy mechanism applied to each client's
model *update* (not raw gradients per-step, to keep this simple and fast for
a one-day-scale project). This is a simplified DP-FedAvg style mechanism:

  1. Clip each client's update (new_weights - old_weights) to a max L2 norm.
  2. Add Gaussian noise to the *aggregated* update before applying it to the
     global model.

This does not carry a formal (epsilon, delta) privacy accounting proof --
that would require a proper moments accountant / Opacus-style integration.
It exists to demonstrate the mechanism and let you empirically compare
utility (F1) vs. privacy (noise level), which is exactly what the
`--enable-dp` flag in main.py is for.
"""

from typing import Dict, List

import torch


def compute_update(
    old_state: Dict[str, torch.Tensor], new_state: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """delta = new_weights - old_weights, per parameter tensor."""
    return {k: new_state[k] - old_state[k] for k in old_state}


def clip_update(update: Dict[str, torch.Tensor], clip_norm: float) -> Dict[str, torch.Tensor]:
    """Clip the *total* L2 norm of a client's flattened update to `clip_norm`."""
    total_norm = torch.sqrt(
        sum(torch.sum(v.float() ** 2) for v in update.values())
    )
    scale = clip_norm / (total_norm + 1e-6)
    scale = torch.clamp(scale, max=1.0)  # only shrink, never grow
    return {k: v * scale for k, v in update.items()}


def add_gaussian_noise(
    update: Dict[str, torch.Tensor], noise_multiplier: float, clip_norm: float
) -> Dict[str, torch.Tensor]:
    """Add N(0, (noise_multiplier * clip_norm)^2) noise to each parameter tensor."""
    sigma = noise_multiplier * clip_norm
    return {k: v + torch.randn_like(v) * sigma for k, v in update.items()}


def apply_update(
    old_state: Dict[str, torch.Tensor], update: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    return {k: old_state[k] + update[k] for k in old_state}


def privatize_client_updates(
    global_state: Dict[str, torch.Tensor],
    client_states: List[Dict[str, torch.Tensor]],
    clip_norm: float,
) -> List[Dict[str, torch.Tensor]]:
    """Clip every client's update relative to the global state (step 1 of DP-FedAvg)."""
    clipped = []
    for state in client_states:
        update = compute_update(global_state, state)
        update = clip_update(update, clip_norm)
        clipped.append(apply_update(global_state, update))
    return clipped


def privatize_aggregated_update(
    old_global_state: Dict[str, torch.Tensor],
    new_global_state: Dict[str, torch.Tensor],
    noise_multiplier: float,
    clip_norm: float,
) -> Dict[str, torch.Tensor]:
    """Add noise to the aggregated (already-averaged) update (step 2 of DP-FedAvg)."""
    update = compute_update(old_global_state, new_global_state)
    noisy_update = add_gaussian_noise(update, noise_multiplier, clip_norm)
    return apply_update(old_global_state, noisy_update)
