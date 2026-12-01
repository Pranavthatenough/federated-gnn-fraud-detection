"""
config.py
Central configuration for the Federated Graph Fraud Detection project.
All hyperparameters, paths, and toggles live here so every module and the
CLI (main.py) stay in sync and experiments are reproducible.
"""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class PathConfig:
    data_dir: str = "data"
    output_dir: str = "outputs"

    features_csv: str = field(init=False)
    classes_csv: str = field(init=False)
    edgelist_csv: str = field(init=False)

    def __post_init__(self):
        self.features_csv = os.path.join(self.data_dir, "elliptic_txs_features.csv")
        self.classes_csv = os.path.join(self.data_dir, "elliptic_txs_classes.csv")
        self.edgelist_csv = os.path.join(self.data_dir, "elliptic_txs_edgelist.csv")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)


@dataclass
class DataConfig:
    num_time_steps: int = 49
    train_time_steps: int = 34       # first ~70% of time steps -> train
    val_time_steps: int = 5          # next slice -> validation
    # remaining time steps -> test
    num_clients: int = 4
    non_iid: bool = False            # if True, skew class distribution per client
    non_iid_alpha: float = 0.5       # Dirichlet concentration (lower = more skewed)
    seed: int = 42


@dataclass
class ModelConfig:
    architecture: str = "sage"       # "sage", "gcn", "gat" or "mlp" (graph-free baseline)
    in_channels: int = 165           # Elliptic feature dim (excluding txId/time step col)
    hidden_channels: int = 64
    num_layers: int = 3
    dropout: float = 0.3
    out_channels: int = 1            # binary logit (illicit vs licit)
    gat_heads: int = 4               # attention heads per GAT layer


@dataclass
class TrainConfig:
    centralized_epochs: int = 100
    local_epochs_per_round: int = 2
    federated_rounds: int = 15
    lr: float = 0.01
    weight_decay: float = 5e-4
    pos_class_weight: float = 3.0    # upweight rare illicit class in BCE loss
    tune_threshold: bool = True      # pick the F1-optimal threshold on validation
    device: str = "cpu"              # "cuda" if available


@dataclass
class FederationConfig:
    aggregator: str = "fedavg"       # "fedavg", "median" or "trimmed_mean"
    trim_ratio: float = 0.25         # fraction trimmed from EACH end (trimmed_mean)
    fedprox_mu: float = 0.0          # FedProx proximal strength; 0 = plain FedAvg local training


@dataclass
class AttackConfig:
    num_malicious: int = 0           # first N clients act maliciously
    attack_type: str = "sign_flip"   # "label_flip", "sign_flip" or "gaussian"
    scale: float = 5.0               # update scale (sign_flip) or noise std (gaussian)


@dataclass
class PrivacyConfig:
    enable_dp: bool = False
    dp_clip_norm: float = 1.0        # per-client update clipping threshold
    dp_noise_multiplier: float = 0.3 # Gaussian noise scale added to aggregated update
    dp_delta: float = 1e-5           # target delta for the reported (epsilon, delta) guarantee


@dataclass
class ExplainConfig:
    num_samples_to_explain: int = 3
    epochs: int = 200
    lr: float = 0.01


@dataclass
class Config:
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    federation: FederationConfig = field(default_factory=FederationConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)


def get_config(data_dir: str = "data", output_dir: str = "outputs") -> Config:
    """Single entry point every module should import to stay in sync."""
    return Config(paths=PathConfig(data_dir=data_dir, output_dir=output_dir))
