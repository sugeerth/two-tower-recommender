"""Shared pytest fixtures and path setup for the two_tower test suite.

Inserts the repository root onto ``sys.path`` so ``import two_tower`` works
without installing the package, and forces fully deterministic / offline /
CPU-only behaviour so tests are fast and reproducible on any machine.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# --- Make `import two_tower` work without an editable install -------------
# conftest.py lives in <repo_root>/tests/, so the repo root is its parent.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# --- Keep everything offline & deterministic ------------------------------
# Guard against accidental network use / thread non-determinism in CI.
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest  # noqa: E402  (import after sys.path tweak)
import torch  # noqa: E402

# Tiny configs keep the whole suite well under the runtime budget.
TINY_N_CANDIDATES = 80
TINY_N_JOBS = 40
TINY_EPOCHS = 3


@pytest.fixture(scope="session", autouse=True)
def _deterministic_torch() -> None:
    """Pin torch thread count so CPU runs are reproducible and fast."""
    torch.manual_seed(0)
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


@pytest.fixture(scope="session")
def cpu_device() -> "torch.device":
    """Force CPU for tests: avoids MPS/CUDA flakiness and keeps it portable."""
    return torch.device("cpu")


@pytest.fixture(scope="session")
def tiny_dataset():
    """A small deterministic dataset reused across data/eval/retrieval tests."""
    from two_tower.data import generate_dataset

    return generate_dataset(
        n_candidates=TINY_N_CANDIDATES,
        n_jobs=TINY_N_JOBS,
        seed=0,
    )


@pytest.fixture(scope="session")
def tiny_vocab(tiny_dataset):
    """Vocab built from all candidate + job texts of the tiny dataset."""
    from two_tower.data import Vocab

    texts = [ex.text for ex in tiny_dataset.candidates]
    texts += [ex.text for ex in tiny_dataset.jobs]
    return Vocab.build(texts, min_freq=1)


@pytest.fixture
def tiny_train_config():
    """A fast TrainConfig (3 epochs, tiny data) for training-related tests."""
    from two_tower.train import TrainConfig

    return TrainConfig(
        epochs=TINY_EPOCHS,
        batch_size=64,
        lr=1e-3,
        seed=0,
        n_candidates=TINY_N_CANDIDATES,
        n_jobs=TINY_N_JOBS,
        k=10,
    )
