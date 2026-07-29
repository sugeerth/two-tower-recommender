"""Two-tower (dual-encoder) JOB <-> CANDIDATE matcher."""

from __future__ import annotations

__version__ = "0.1.0"

from .data import generate_dataset
from .device import get_device
from .model import TextTower, TwoTowerModel
from .train import TrainConfig, train

__all__ = [
    "__version__",
    "TwoTowerModel",
    "TextTower",
    "get_device",
    "generate_dataset",
    "train",
    "TrainConfig",
]
