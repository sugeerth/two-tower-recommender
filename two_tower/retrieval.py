"""Brute-force (optionally FAISS-backed) nearest-neighbor retrieval over embeddings."""

from __future__ import annotations

import torch

from .data import JobMatchDataset, Vocab, collate
from .model import TwoTowerModel

# Guarded optional FAISS import: fall back to brute force when unavailable.
try:  # pragma: no cover - depends on environment
    import faiss  # type: ignore

    _HAS_FAISS = True
except Exception:  # pragma: no cover - faiss not installed / import failure
    faiss = None  # type: ignore
    _HAS_FAISS = False


class Index:
    """Cosine/dot-product index over pre-normalized embeddings.

    Uses FAISS inner-product search when available, else a brute-force
    ``torch.topk`` over the full score matrix.
    """

    def __init__(self, embeddings: torch.Tensor) -> None:
        if embeddings.dim() != 2:
            raise ValueError(f"embeddings must be 2-D [N, d], got shape {tuple(embeddings.shape)}")
        # Store on CPU in float32 contiguous form for stable, deterministic search.
        self.embeddings: torch.Tensor = embeddings.detach().to("cpu", torch.float32).contiguous()
        self.n, self.d = self.embeddings.shape

        self._faiss_index = None
        if _HAS_FAISS and self.n > 0:
            try:  # pragma: no cover - exercised only with faiss installed
                index = faiss.IndexFlatIP(self.d)
                index.add(self.embeddings.numpy())
                self._faiss_index = index
            except Exception:  # pragma: no cover - any faiss failure -> brute force
                self._faiss_index = None

    def search(self, queries: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (scores[Q, k], indices[Q, k]) for top-k by cosine/dot similarity.

        Embeddings are assumed L2-normalized, so inner product == cosine.
        """
        if queries.dim() != 2:
            raise ValueError(f"queries must be 2-D [Q, d], got shape {tuple(queries.shape)}")
        q = queries.detach().to("cpu", torch.float32).contiguous()
        k = max(0, min(k, self.n))
        if k == 0:
            empty_scores = torch.empty((q.shape[0], 0), dtype=torch.float32)
            empty_idx = torch.empty((q.shape[0], 0), dtype=torch.long)
            return empty_scores, empty_idx

        if self._faiss_index is not None:  # pragma: no cover - faiss path
            scores_np, idx_np = self._faiss_index.search(q.numpy(), k)
            scores = torch.from_numpy(scores_np).to(torch.float32)
            indices = torch.from_numpy(idx_np).to(torch.long)
            return scores, indices

        scores_all = q @ self.embeddings.T  # [Q, N]
        scores, indices = torch.topk(scores_all, k, dim=1, largest=True, sorted=True)
        return scores, indices.to(torch.long)


def build_index(embeddings: torch.Tensor) -> Index:
    """Build an :class:`Index` over (pre-normalized) embeddings."""
    return Index(embeddings)


def top_k_jobs(
    model: TwoTowerModel,
    vocab: Vocab,
    dataset: JobMatchDataset,
    candidate_idx: int,
    k: int,
    device: torch.device,
) -> list[tuple[int, float]]:
    """Return ``[(job_idx, score)]`` for the top-k jobs matching one candidate."""
    if not 0 <= candidate_idx < len(dataset.candidates):
        raise IndexError(f"candidate_idx {candidate_idx} out of range [0, {len(dataset.candidates)})")

    model.eval()
    with torch.no_grad():
        # Encode all jobs and build an index over them.
        job_texts = [job.text for job in dataset.jobs]
        job_ids = [vocab.encode(t) for t in job_texts]
        j_flat, j_off = collate(job_ids)
        job_emb = model.encode_job(j_flat.to(device), j_off.to(device))
        index = build_index(job_emb)

        # Encode the single query candidate.
        c_flat, c_off = collate([vocab.encode(dataset.candidates[candidate_idx].text)])
        cand_emb = model.encode_candidate(c_flat.to(device), c_off.to(device))

        scores, indices = index.search(cand_emb, k)

    return [(int(j), float(s)) for j, s in zip(indices[0].tolist(), scores[0].tolist())]
