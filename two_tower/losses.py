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


def masked_in_batch_softmax_loss(
    logits: torch.Tensor,
    query_ids: torch.Tensor,
    item_ids: torch.Tensor,
) -> torch.Tensor:
    """In-batch softmax loss that ignores *false* in-batch negatives.

    With real data the same item (or query) often appears several times in one
    batch. Treating those duplicates as negatives pushes a query away from an
    item it actually matched. This variant masks them out:

    * query -> item direction: column ``j`` is ignored for row ``i`` when
      ``item_ids[j] == item_ids[i]`` and ``i != j``;
    * item -> query direction: symmetric, using ``query_ids``.

    Args:
        logits: ``[B, B]`` similarity logits (rows = queries, cols = items).
        query_ids: ``[B]`` integer ids of the queries in the batch.
        item_ids: ``[B]`` integer ids of the items in the batch.
    """
    batch_size = logits.shape[0]
    eye = torch.eye(batch_size, dtype=torch.bool, device=logits.device)
    neg_inf = torch.finfo(logits.dtype).min

    same_item = (item_ids[None, :] == item_ids[:, None]) & ~eye
    same_query = (query_ids[None, :] == query_ids[:, None]) & ~eye

    targets = torch.arange(batch_size, device=logits.device)
    loss_q2i = F.cross_entropy(logits.masked_fill(same_item, neg_inf), targets)
    loss_i2q = F.cross_entropy(logits.T.masked_fill(same_query, neg_inf), targets)
    return 0.5 * (loss_q2i + loss_i2q)
