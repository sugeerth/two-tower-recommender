"""Encoding helpers and retrieval-quality metrics for the two-tower matcher.

This module encodes candidate/job examples into normalized embeddings and
computes ranking metrics (Recall@K, MRR, NDCG@K) for held-out validation
candidates against ground-truth relevant jobs.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

from .data import Example, JobMatchDataset, Vocab, collate
from .model import TwoTowerModel


def encode_examples(
    encode_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    examples: list[Example],
    vocab: Vocab,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    """Encode examples to ``[N, out_dim]`` L2-normalized embeddings.

    Args:
        encode_fn: A tower encoder, e.g. ``model.encode_candidate`` or
            ``model.encode_job``; called as ``encode_fn(flat_input, offsets)``.
        examples: Examples to encode (their ``.text`` is tokenized via ``vocab``).
        vocab: Vocabulary used to encode text to token ids.
        device: Device on which to run the encoder.
        batch_size: Number of examples encoded per forward pass.

    Returns:
        A ``[N, out_dim]`` float tensor on CPU (one normalized row per example).
    """
    if len(examples) == 0:
        return torch.empty(0, 0)

    chunks: list[torch.Tensor] = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        token_lists = [vocab.encode(ex.text) for ex in batch]
        flat_input, offsets = collate(token_lists)
        flat_input = flat_input.to(device)
        offsets = offsets.to(device)
        with torch.no_grad():
            emb = encode_fn(flat_input, offsets)
        chunks.append(emb.detach().cpu())

    return torch.cat(chunks, dim=0)


def recall_at_k(ranked: list[list[int]], relevant: dict[int, set[int]], k: int) -> float:
    """Mean Recall@K: fraction of relevant items captured in the top-k per query.

    ``ranked`` is parallel to the query order used to build it; ``relevant``
    maps the same query keys to their ground-truth relevant item sets. Queries
    with no relevant items are skipped.
    """
    scores: list[float] = []
    for query_id, rel in _iter_queries(ranked, relevant):
        topk = ranked[query_id][:k]
        hits = sum(1 for idx in topk if idx in rel)
        scores.append(hits / len(rel))
    return float(sum(scores) / len(scores)) if scores else 0.0


def mrr(ranked: list[list[int]], relevant: dict[int, set[int]]) -> float:
    """Mean Reciprocal Rank of the first relevant item per query."""
    scores: list[float] = []
    for query_id, rel in _iter_queries(ranked, relevant):
        rr = 0.0
        for rank, idx in enumerate(ranked[query_id], start=1):
            if idx in rel:
                rr = 1.0 / rank
                break
        scores.append(rr)
    return float(sum(scores) / len(scores)) if scores else 0.0


def ndcg_at_k(ranked: list[list[int]], relevant: dict[int, set[int]], k: int) -> float:
    """Mean NDCG@K with binary relevance gains."""
    scores: list[float] = []
    for query_id, rel in _iter_queries(ranked, relevant):
        topk = ranked[query_id][:k]
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, idx in enumerate(topk, start=1)
            if idx in rel
        )
        ideal_hits = min(len(rel), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        scores.append(dcg / idcg if idcg > 0 else 0.0)
    return float(sum(scores) / len(scores)) if scores else 0.0


def _iter_queries(ranked: list[list[int]], relevant: dict[int, set[int]]):
    """Yield ``(query_id, relevant_set)`` for queries that have >=1 relevant item.

    ``query_id`` indexes into ``ranked``; the relevant set is looked up by the
    same id in ``relevant``. Queries with empty/missing relevant sets are
    skipped so they do not deflate averaged metrics.
    """
    for query_id in range(len(ranked)):
        rel = relevant.get(query_id)
        if rel:
            yield query_id, rel


def evaluate(
    model: TwoTowerModel,
    vocab: Vocab,
    dataset: JobMatchDataset,
    device: torch.device,
    k: int = 10,
) -> dict:
    """Encode all candidates/jobs once and score retrieval over val candidates.

    For every candidate appearing in ``dataset.val_pairs`` we rank all jobs by
    cosine similarity (embeddings are L2-normalized, so dot product = cosine)
    and compute Recall@K, MRR and NDCG@K against ``dataset.relevant_jobs``.

    Returns:
        ``{"recall_at_k": float, "mrr": float, "ndcg_at_k": float, "k": k}``.
    """
    model.eval()

    cand_emb = encode_examples(model.encode_candidate, dataset.candidates, vocab, device)
    job_emb = encode_examples(model.encode_job, dataset.jobs, vocab, device)

    # Deterministic, sorted set of candidates that appear in the val split.
    val_candidates = sorted({c_idx for c_idx, _ in dataset.val_pairs})

    if not val_candidates or job_emb.numel() == 0:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0, "k": k}

    # Restrict to <=k jobs when fewer exist so topk does not overflow.
    n_jobs = job_emb.shape[0]
    topn = min(k, n_jobs) if k > 0 else 0

    # ranked is indexed by position in `val_candidates`; remap relevant sets to
    # the same positional keys so metric helpers line up.
    queries = cand_emb[val_candidates]  # [Q, out_dim]
    sims = queries @ job_emb.t()        # [Q, n_jobs] cosine scores
    _, top_idx = torch.topk(sims, topn, dim=1)

    ranked: list[list[int]] = [row.tolist() for row in top_idx]
    relevant: dict[int, set[int]] = {
        pos: dataset.relevant_jobs.get(c_idx, set())
        for pos, c_idx in enumerate(val_candidates)
    }

    return {
        "recall_at_k": recall_at_k(ranked, relevant, k),
        "mrr": mrr(ranked, relevant),
        "ndcg_at_k": ndcg_at_k(ranked, relevant, k),
        "k": k,
    }
