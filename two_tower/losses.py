"""Contrastive losses for two-tower training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def in_batch_softmax_loss(logits: torch.Tensor) -> torch.Tensor:
    """Symmetric CLIP-style in-batch-negatives loss.

    The diagonal entries of `logits` are the positive (candidate, job) pairs;
    all off-diagonal entries serve as in-batch negatives. The loss is the mean
    of the candidate->job and job->candidate cross-entropies.

    Args:
        logits: similarity logits [B, B] (rows=candidates, cols=jobs).

    Returns:
        Scalar loss tensor.
    """
    batch_size = logits.shape[0]
    targets = torch.arange(batch_size, device=logits.device)
    loss_c2j = F.cross_entropy(logits, targets)
    loss_j2c = F.cross_entropy(logits.T, targets)
    return 0.5 * (loss_c2j + loss_j2c)
