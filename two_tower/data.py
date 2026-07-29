"""Synthetic data generation, vocabulary, and batching for the matcher.

This module is the foundation the rest of the package builds on. It provides a
deterministic synthetic generator of candidate / job examples whose relevance
is driven by shared skills (Jaccard overlap), a simple whitespace ``Vocab``,
and a ``collate`` helper that produces ``nn.EmbeddingBag`` offsets for
variable-length token-id lists.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import torch

__all__ = [
    "SKILLS",
    "ROLES",
    "SENIORITIES",
    "Example",
    "JobMatchDataset",
    "Vocab",
    "generate_dataset",
    "collate",
]

# ~30 fixed skill tokens, grouped loosely by role to create learnable clusters.
SKILLS: list[str] = [
    # backend
    "python", "java", "go", "rust", "sql", "postgres", "redis", "grpc",
    # frontend
    "react", "typescript", "javascript", "css", "html", "webpack", "graphql",
    # ml
    "pytorch", "tensorflow", "numpy", "pandas", "transformers",
    # data
    "spark", "airflow", "kafka", "snowflake",
    # devops
    "kubernetes", "docker", "terraform", "aws",
    # mobile
    "swift", "kotlin",
]

ROLES: list[str] = ["backend", "frontend", "ml", "data", "devops", "mobile"]

SENIORITIES: list[str] = ["junior", "mid", "senior", "staff"]

# Skills most associated with each role; the generator samples a candidate /
# job's skills predominantly from its role cluster so that shared-role pairs
# overlap heavily and become relevant.
_ROLE_SKILLS: dict[str, list[str]] = {
    "backend": ["python", "java", "go", "rust", "sql", "postgres", "redis", "grpc"],
    "frontend": ["react", "typescript", "javascript", "css", "html", "webpack", "graphql"],
    "ml": ["pytorch", "tensorflow", "numpy", "pandas", "transformers", "python"],
    "data": ["spark", "airflow", "kafka", "snowflake", "sql", "python"],
    "devops": ["kubernetes", "docker", "terraform", "aws", "go"],
    "mobile": ["swift", "kotlin", "java", "typescript"],
}

# Filler words to make texts read more naturally without carrying signal.
_FILLER: list[str] = [
    "experienced", "engineer", "looking", "for", "role", "with", "strong",
    "skills", "in", "and", "team", "building", "scalable", "systems",
    "passionate", "about", "we", "are", "hiring", "an", "to", "join",
    "develop", "maintain", "production", "services", "the",
]


@dataclass
class Example:
    """A single candidate or job example.

    Attributes:
        text: Natural-ish text built from skills, role, seniority and filler.
        skills: Ground-truth skill set used for relevance labeling.
        role: One of :data:`ROLES`.
        seniority: One of :data:`SENIORITIES`.
    """

    text: str
    skills: set[str]
    role: str
    seniority: str


@dataclass
class JobMatchDataset:
    """A generated candidate <-> job matching dataset.

    Attributes:
        candidates: All candidate examples.
        jobs: All job examples.
        train_pairs: Positive ``(candidate_idx, job_idx)`` pairs for training.
        val_pairs: Held-out positive pairs (disjoint candidate set from train).
        relevant_jobs: ``candidate_idx -> set(job_idx)`` ground-truth relevance.
    """

    candidates: list[Example]
    jobs: list[Example]
    train_pairs: list[tuple[int, int]]
    val_pairs: list[tuple[int, int]]
    relevant_jobs: dict[int, set[int]] = field(default_factory=dict)


class Vocab:
    """A simple whitespace tokenizer + token->id mapping.

    Slot ``0`` is reserved for padding and slot ``1`` for unknown tokens.
    Tokenization lowercases and splits on whitespace.
    """

    pad_id: int = 0
    unk_id: int = 1

    def __init__(self, itos: list[str]) -> None:
        """Build from an ordered id->token list (index 0/1 must be pad/unk)."""
        self.itos: list[str] = itos
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase and split on whitespace."""
        return text.lower().split()

    def encode(self, text: str) -> list[int]:
        """Encode ``text`` to token ids.

        Out-of-vocabulary tokens map to :attr:`unk_id`. The result always
        contains at least one id (an empty / all-whitespace string yields a
        single ``unk_id``) so that ``EmbeddingBag`` never sees an empty bag.
        """
        ids = [self.stoi.get(tok, self.unk_id) for tok in self._tokenize(text)]
        if not ids:
            ids = [self.unk_id]
        return ids

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 1) -> "Vocab":
        """Build a vocabulary from ``texts``.

        Tokens appearing at least ``min_freq`` times are added after the
        reserved ``<pad>`` (0) and ``<unk>`` (1) slots, in descending frequency
        then lexicographic order for determinism.
        """
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(cls._tokenize(text))

        itos: list[str] = ["<pad>", "<unk>"]
        kept = [(tok, freq) for tok, freq in counter.items() if freq >= min_freq]
        # Sort by frequency desc, then token asc -> fully deterministic.
        kept.sort(key=lambda kv: (-kv[1], kv[0]))
        itos.extend(tok for tok, _ in kept)
        return cls(itos)


def _jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two sets (0.0 when both are empty)."""
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _build_text(skills: list[str], role: str, seniority: str, rng: random.Random) -> str:
    """Compose a natural-ish text from skills, role, seniority and filler."""
    # Interleave a few filler words around the signal tokens.
    head = [rng.choice(_FILLER), seniority, role, rng.choice(_FILLER)]
    body = list(skills)
    rng.shuffle(body)
    tail = [rng.choice(_FILLER) for _ in range(rng.randint(2, 4))]
    return " ".join(head + body + tail)


def _sample_skills(role: str, rng: random.Random) -> set[str]:
    """Sample a skill set biased toward ``role``'s cluster."""
    cluster = _ROLE_SKILLS[role]
    # Take most of the role cluster (strong in-role overlap) ...
    n_core = rng.randint(max(2, len(cluster) - 2), len(cluster))
    skills = set(rng.sample(cluster, n_core))
    # ... plus an occasional cross-role skill for mild noise.
    if rng.random() < 0.3:
        skills.add(rng.choice(SKILLS))
    return skills


def generate_dataset(
    n_candidates: int = 400,
    n_jobs: int = 200,
    seed: int = 0,
    match_threshold: float = 0.3,
) -> JobMatchDataset:
    """Deterministically generate a synthetic candidate/job matching dataset.

    Candidate and job skill sets are sampled from per-role clusters, so pairs
    sharing a role overlap heavily and clear the Jaccard ``match_threshold``,
    yielding a genuinely learnable signal. A ``(cand, job)`` pair is *relevant*
    when ``Jaccard(cand.skills, job.skills) >= match_threshold``.

    Train / val positive pairs are split with no candidate overlap (a candidate
    appears in at most one split). Every validation candidate is guaranteed to
    have at least one relevant job.

    Args:
        n_candidates: Number of candidate examples to generate.
        n_jobs: Number of job examples to generate.
        seed: Seed controlling all randomness.
        match_threshold: Minimum Jaccard skill overlap for relevance.

    Returns:
        A populated :class:`JobMatchDataset`.
    """
    rng = random.Random(seed)

    jobs: list[Example] = []
    for _ in range(n_jobs):
        role = rng.choice(ROLES)
        seniority = rng.choice(SENIORITIES)
        skills = _sample_skills(role, rng)
        jobs.append(
            Example(
                text=_build_text(sorted(skills), role, seniority, rng),
                skills=skills,
                role=role,
                seniority=seniority,
            )
        )

    candidates: list[Example] = []
    for _ in range(n_candidates):
        role = rng.choice(ROLES)
        seniority = rng.choice(SENIORITIES)
        skills = _sample_skills(role, rng)
        candidates.append(
            Example(
                text=_build_text(sorted(skills), role, seniority, rng),
                skills=skills,
                role=role,
                seniority=seniority,
            )
        )

    # Ground-truth relevance via Jaccard skill overlap.
    relevant_jobs: dict[int, set[int]] = {}
    for ci, cand in enumerate(candidates):
        rel = {
            ji
            for ji, job in enumerate(jobs)
            if _jaccard(cand.skills, job.skills) >= match_threshold
        }
        relevant_jobs[ci] = rel

    # Candidates with at least one relevant job are the only usable ones for
    # supervised positive pairs.
    usable = [ci for ci in range(n_candidates) if relevant_jobs[ci]]
    rng.shuffle(usable)

    # No-leakage split: a candidate is wholly in train or wholly in val.
    n_val = max(1, len(usable) // 5)  # ~20% of usable candidates for val
    val_candidates = usable[:n_val]
    train_candidates = usable[n_val:]

    def _positive_pairs(cand_indices: list[int]) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        for ci in cand_indices:
            rel_sorted = sorted(relevant_jobs[ci])
            # Cap per-candidate positives so training batches stay balanced;
            # every val candidate keeps >=1 relevant job by construction.
            k = min(len(rel_sorted), 5)
            chosen = rng.sample(rel_sorted, k)
            pairs.extend((ci, ji) for ji in chosen)
        return pairs

    train_pairs = _positive_pairs(train_candidates)
    val_pairs = _positive_pairs(val_candidates)

    # Deterministic ordering of emitted pairs.
    train_pairs.sort()
    val_pairs.sort()

    return JobMatchDataset(
        candidates=candidates,
        jobs=jobs,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        relevant_jobs=relevant_jobs,
    )


def collate(token_id_lists: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Flatten variable-length token-id lists for ``nn.EmbeddingBag``.

    Args:
        token_id_lists: A batch of per-example token-id lists.

    Returns:
        A tuple ``(flat_input, offsets)`` where ``flat_input`` is a 1-D
        ``LongTensor`` of all token ids concatenated, and ``offsets`` is a
        ``LongTensor`` of length ``B`` whose ``i``-th entry is the start index
        of sample ``i`` within ``flat_input`` (``offsets[0] == 0``).
    """
    flat: list[int] = []
    offsets: list[int] = []
    running = 0
    for ids in token_id_lists:
        offsets.append(running)
        flat.extend(ids)
        running += len(ids)

    flat_input = torch.tensor(flat, dtype=torch.long)
    offsets_tensor = torch.tensor(offsets, dtype=torch.long)
    return flat_input, offsets_tensor
