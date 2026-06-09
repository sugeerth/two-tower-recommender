"""Tests for two_tower.device.get_device."""

from __future__ import annotations

import torch

from two_tower.device import get_device


def test_get_device_returns_torch_device() -> None:
    dev = get_device()
    assert isinstance(dev, torch.device)
    assert dev.type in {"mps", "cuda", "cpu"}


def test_prefer_cpu_is_honored() -> None:
    # CPU is always available, so prefer="cpu" must yield CPU.
    dev = get_device(prefer="cpu")
    assert isinstance(dev, torch.device)
    assert dev.type == "cpu"


def test_prefer_available_backend_is_honored() -> None:
    # For any backend that is actually available, prefer must force it.
    if torch.cuda.is_available():
        assert get_device(prefer="cuda").type == "cuda"
    if torch.backends.mps.is_available():
        assert get_device(prefer="mps").type == "mps"


def test_unavailable_preference_falls_back_gracefully() -> None:
    # Preferring an unavailable backend must not crash; falls back sensibly.
    if not torch.cuda.is_available():
        dev = get_device(prefer="cuda")
        assert isinstance(dev, torch.device)
        assert dev.type in {"mps", "cpu"}


def test_default_priority_mps_over_cuda_over_cpu() -> None:
    # With no preference, selection follows MPS > CUDA > CPU.
    dev = get_device()
    if torch.backends.mps.is_available():
        assert dev.type == "mps"
    elif torch.cuda.is_available():
        assert dev.type == "cuda"
    else:
        assert dev.type == "cpu"
