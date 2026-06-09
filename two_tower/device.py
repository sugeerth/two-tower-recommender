"""Device selection utilities for the two-tower matcher."""

from __future__ import annotations

import torch

__all__ = ["get_device"]


def get_device(prefer: str | None = None) -> torch.device:
    """Return the best available torch device.

    Preference order when ``prefer`` is ``None`` is MPS > CUDA > CPU. When
    ``prefer`` is one of ``"cpu"``, ``"mps"`` or ``"cuda"`` that backend is
    forced *if it is available*; otherwise we silently fall back to the best
    available device.

    Args:
        prefer: Optional backend hint (``"cpu"``, ``"mps"`` or ``"cuda"``).

    Returns:
        The selected :class:`torch.device`.
    """
    mps_available = torch.backends.mps.is_available()
    cuda_available = torch.cuda.is_available()

    if prefer is not None:
        choice = prefer.lower()
        if choice == "cpu":
            return torch.device("cpu")
        if choice == "mps" and mps_available:
            return torch.device("mps")
        if choice == "cuda" and cuda_available:
            return torch.device("cuda")
        # Requested backend unavailable -> fall through to auto-selection.

    if mps_available:
        return torch.device("mps")
    if cuda_available:
        return torch.device("cuda")
    return torch.device("cpu")
