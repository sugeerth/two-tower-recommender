"""Tests for two_tower.losses.in_batch_softmax_loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from two_tower.losses import in_batch_softmax_loss


def test_loss_is_finite_scalar() -> None:
    torch.manual_seed(0)
    logits = torch.randn(8, 8)
    loss = in_batch_softmax_loss(logits)
    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0  # scalar
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_loss_is_symmetric_clip_form() -> None:
    # Must equal 0.5 * (CE(logits, t) + CE(logits.T, t)) with t = arange(B).
    torch.manual_seed(1)
    logits = torch.randn(6, 6)
    t = torch.arange(6)
    expected = 0.5 * (F.cross_entropy(logits, t) + F.cross_entropy(logits.t(), t))
    got = in_batch_softmax_loss(logits)
    assert torch.allclose(got, expected, atol=1e-6)


def test_perfectly_aligned_logits_have_near_zero_loss() -> None:
    # A strongly diagonal logit matrix => the correct (i, i) is the argmax =>
    # loss approaches 0.
    b = 8
    logits = torch.eye(b) * 100.0
    loss = in_batch_softmax_loss(logits)
    assert loss.item() < 1e-3


def test_loss_lower_for_aligned_than_random_embeddings() -> None:
    # Build similarity logits from real embeddings: aligned candidate/job
    # embeddings (diagonal positives) should give a *lower* in-batch loss than
    # random, misaligned embeddings.
    torch.manual_seed(0)
    b, d = 16, 32
    temperature = 0.07

    # Aligned: candidate i and job i point in (almost) the same direction.
    base = F.normalize(torch.randn(b, d), dim=1)
    noise = 0.01 * torch.randn(b, d)
    cand_aligned = F.normalize(base, dim=1)
    job_aligned = F.normalize(base + noise, dim=1)
    aligned_logits = (cand_aligned @ job_aligned.t()) / temperature

    # Random: independent embeddings, no structured positives.
    cand_rand = F.normalize(torch.randn(b, d), dim=1)
    job_rand = F.normalize(torch.randn(b, d), dim=1)
    random_logits = (cand_rand @ job_rand.t()) / temperature

    aligned_loss = in_batch_softmax_loss(aligned_logits)
    random_loss = in_batch_softmax_loss(random_logits)
    assert aligned_loss.item() < random_loss.item()


def test_loss_is_differentiable() -> None:
    logits = torch.randn(5, 5, requires_grad=True)
    loss = in_batch_softmax_loss(logits)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
