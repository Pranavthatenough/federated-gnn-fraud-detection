"""
attacks.py
Simulated malicious ("Byzantine") banks, used to test how robust each
aggregation rule is when not every participant can be trusted.

Attack types
------------
- label_flip: data poisoning. The malicious bank trains honestly, but on
              inverted labels (illicit <-> licit), teaching the shared model
              to whitelist fraud.
- sign_flip:  model poisoning. The bank sends the *opposite* of its honest
              update, scaled up: global - scale * (local - global). This
              pushes the global model away from where honest clients want it
              to go (Fang et al., 2020; Baruch et al., 2019).
- gaussian:   the bank sends random noise in place of a real update,
              modelling a faulty or compromised participant.

Malicious banks are always the first `num_malicious` clients, so runs are
reproducible and comparable across aggregation rules.
"""

from typing import Dict

import torch

ATTACKS = ("label_flip", "sign_flip", "gaussian")

State = Dict[str, torch.Tensor]


def is_malicious(client_id: int, num_malicious: int) -> bool:
    return client_id < num_malicious


def flip_labels(labels: torch.Tensor) -> torch.Tensor:
    """Swap illicit (1) and licit (0) labels for a label-flipping attacker."""
    return 1 - labels


def poison_update(
    global_state: State, honest_state: State, attack: str, scale: float
) -> State:
    """Turn an honestly trained state into a poisoned one (model-poisoning attacks)."""
    if attack == "sign_flip":
        return {
            k: global_state[k] - scale * (honest_state[k] - global_state[k])
            for k in global_state
        }
    if attack == "gaussian":
        return {
            k: global_state[k] + torch.randn_like(global_state[k].float()) * scale
            for k in global_state
        }
    if attack == "label_flip":
        return honest_state  # already poisoned during training
    raise ValueError(f"Unknown attack '{attack}'. Use one of {ATTACKS}.")
