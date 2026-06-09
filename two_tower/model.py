"""Two-tower (dual-encoder) model for JOB <-> CANDIDATE matching."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TextTower(nn.Module):
    """Encode token-id bags into L2-normalized embeddings.

    Pipeline: EmbeddingBag(mode="mean") -> Linear -> ReLU -> Linear -> L2-normalize.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        out_dim: int = 64,
        embedding_bag: nn.EmbeddingBag | None = None,
    ) -> None:
        super().__init__()
        # Allow sharing an external EmbeddingBag table (e.g. between towers).
        self.embedding = embedding_bag or nn.EmbeddingBag(
            vocab_size, embed_dim, mode="mean", padding_idx=0
        )
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, flat_input: Tensor, offsets: Tensor) -> Tensor:
        """Encode a batch of variable-length token bags.

        Args:
            flat_input: LongTensor[sum_lengths] of concatenated token ids.
            offsets: LongTensor[B] start index of each sample in `flat_input`.

        Returns:
            L2-normalized embeddings of shape [B, out_dim].
        """
        pooled = self.embedding(flat_input, offsets)
        projected = self.mlp(pooled)
        return F.normalize(projected, dim=-1)


class TwoTowerModel(nn.Module):
    """Dual encoder producing scaled cosine-similarity logits between towers."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        out_dim: int = 64,
        temperature: float = 0.07,
        share_embeddings: bool = False,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)

        shared_bag: nn.EmbeddingBag | None = None
        if share_embeddings:
            shared_bag = nn.EmbeddingBag(
                vocab_size, embed_dim, mode="mean", padding_idx=0
            )

        self.candidate_tower = TextTower(
            vocab_size, embed_dim, hidden_dim, out_dim, embedding_bag=shared_bag
        )
        self.job_tower = TextTower(
            vocab_size, embed_dim, hidden_dim, out_dim, embedding_bag=shared_bag
        )

    def encode_candidate(self, flat_input: Tensor, offsets: Tensor) -> Tensor:
        """Return L2-normalized candidate embeddings [B, out_dim]."""
        return self.candidate_tower(flat_input, offsets)

    def encode_job(self, flat_input: Tensor, offsets: Tensor) -> Tensor:
        """Return L2-normalized job embeddings [B, out_dim]."""
        return self.job_tower(flat_input, offsets)

    def forward(
        self,
        c_input: Tensor,
        c_offsets: Tensor,
        j_input: Tensor,
        j_offsets: Tensor,
    ) -> Tensor:
        """Return similarity logits [B, B] = (cand_emb @ job_emb.T) / temperature.

        Rows index candidates, columns index jobs.
        """
        cand_emb = self.encode_candidate(c_input, c_offsets)
        job_emb = self.encode_job(j_input, j_offsets)
        return (cand_emb @ job_emb.T) / self.temperature
