"""Two-tower (dual-encoder) JOB <-> CANDIDATE matcher."""

from __future__ import annotations

__version__ = "0.2.0"

from .data import generate_dataset
from .device import get_device
from .features import featurize
from .io import load_interactions, load_records
from .model import TextTower, TwoTowerModel
from .recommender import Match, Recommender, RecommenderConfig
from .train import TrainConfig, train

__all__ = [
    "__version__",
    "Recommender",
    "RecommenderConfig",
    "Match",
    "featurize",
    "load_records",
    "load_interactions",
    "TwoTowerModel",
    "TextTower",
    "get_device",
    "generate_dataset",
    "train",
    "TrainConfig",
]
