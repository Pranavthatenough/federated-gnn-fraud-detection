"""
utils.py
Reproducibility helpers, logging setup, and device selection shared across
every module in the project.
"""

import logging
import random
import sys

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix all relevant RNGs so centralized vs federated runs are comparable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(preferred: str = "cpu") -> torch.device:
    """Return a torch.device, falling back to CPU if CUDA isn't available."""
    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_logger(name: str = "fgl_fraud") -> logging.Logger:
    """Return a configured logger that writes to stdout with timestamps."""
    logger = logging.getLogger(name)
    if not logger.handlers:  # avoid duplicate handlers on re-import
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def count_parameters(model: torch.nn.Module) -> int:
    """Total trainable parameter count, useful for README/reporting."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
