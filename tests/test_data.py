"""Tests for two_tower.data: vocab, synthetic generation, collate."""

from __future__ import annotations

import torch

from two_tower.data import (
    ROLES,
    SENIORITIES,
    SKILLS,
    Example,
    JobMatchDataset,
    Vocab,
    collate,
    generate_dataset,
)

# Small but valid sizes; constrained per the test-budget conventions.
N_CAND = 80
N_JOBS = 40


# --------------------------------------------------------------------------
# Fixed token tables
# --------------------------------------------------------------------------
def test_skill_role_seniority_tables() -> None:
    assert len(SKILLS) >= 20  # contract says "~30 fixed skill tokens"
    assert len(set(SKILLS)) == len(SKILLS)  # unique
    # A couple of the named skills must be present.
    for s in ("python", "pytorch", "sql"):
        assert s in SKILLS
    assert len(ROLES) >= 2 and len(set(ROLES)) == len(ROLES)
    assert len(SENIORITIES) >= 2 and len(set(SENIORITIES)) == len(SENIORITIES)


# --------------------------------------------------------------------------
# Vocab
# --------------------------------------------------------------------------
def test_vocab_pad_unk_ids() -> None:
    v = Vocab.build(["python pytorch sql", "react frontend"])
    assert v.pad_id == 0
    assert v.unk_id == 1
    assert len(v) >= 2


def test_vocab_encode_lowercases_and_tokenizes() -> None:
    v = Vocab.build(["python pytorch"])
    ids_lower = v.encode("python pytorch")
    ids_upper = v.encode("PYTHON   PyTorch")  # case + extra whitespace
    assert ids_lower == ids_upper
    assert len(ids_lower) == 2


def test_vocab_encode_oov_maps_to_unk_and_never_empty() -> None:
    v = Vocab.build(["python"])
    ids = v.encode("zzz_totally_unknown_token another_oov")
    assert all(i == v.unk_id for i in ids)
    # encode must always return >= 1 id (offsets for EmbeddingBag rely on this).
    assert len(v.encode("")) >= 1
    assert len(v.encode("   ")) >= 1


def test_vocab_min_freq_filters_rare_tokens() -> None:
    texts = ["python python python", "rareword"]
    v = Vocab.build(texts, min_freq=2)
    # "rareword" appears once -> filtered -> encodes to unk.
    assert v.encode("rareword") == [v.unk_id]
    # "python" appears thrice -> kept -> not unk.
    assert v.encode("python") != [v.unk_id]


# --------------------------------------------------------------------------
# generate_dataset
# --------------------------------------------------------------------------
def test_generate_dataset_shapes_and_types() -> None:
    ds = generate_dataset(n_candidates=N_CAND, n_jobs=N_JOBS, seed=0)
    assert isinstance(ds, JobMatchDataset)
    assert len(ds.candidates) == N_CAND
    assert len(ds.jobs) == N_JOBS
    assert all(isinstance(c, Example) for c in ds.candidates)
    assert all(isinstance(j, Example) for j in ds.jobs)
    assert len(ds.train_pairs) > 0
    assert len(ds.val_pairs) > 0


def test_generate_dataset_deterministic_same_seed() -> None:
    a = generate_dataset(n_candidates=N_CAND, n_jobs=N_JOBS, seed=123)
    b = generate_dataset(n_candidates=N_CAND, n_jobs=N_JOBS, seed=123)
    assert [c.text for c in a.candidates] == [c.text for c in b.candidates]
    assert [j.text for j in a.jobs] == [j.text for j in b.jobs]
    assert a.train_pairs == b.train_pairs
    assert a.val_pairs == b.val_pairs
    assert a.relevant_jobs == b.relevant_jobs


def test_generate_dataset_differs_across_seeds() -> None:
    a = generate_dataset(n_candidates=N_CAND, n_jobs=N_JOBS, seed=1)
    b = generate_dataset(n_candidates=N_CAND, n_jobs=N_JOBS, seed=2)
    # Vanishingly unlikely to be identical for different seeds.
    assert [c.text for c in a.candidates] != [c.text for c in b.candidates]


def test_relevant_pairs_share_skills() -> None:
    # By construction, a relevant (cand, job) pair must have Jaccard >= threshold,
    # which in particular means a non-empty skill intersection.
    thr = 0.3
    ds = generate_dataset(n_candidates=N_CAND, n_jobs=N_JOBS, seed=0,
                          match_threshold=thr)
    checked = 0
    for cand_idx, job_set in ds.relevant_jobs.items():
        cand_skills = ds.candidates[cand_idx].skills
        for j in job_set:
            job_skills = ds.jobs[j].skills
            inter = cand_skills & job_skills
            union = cand_skills | job_skills
            assert inter, "relevant pair must share at least one skill"
            jacc = len(inter) / len(union) if union else 0.0
            assert jacc >= thr - 1e-9
            checked += 1
    assert checked > 0  # ensure we actually exercised relevant pairs


def test_train_val_no_candidate_overlap_and_val_has_relevant() -> None:
    ds = generate_dataset(n_candidates=N_CAND, n_jobs=N_JOBS, seed=0)
    train_cands = {c for c, _ in ds.train_pairs}
    val_cands = {c for c, _ in ds.val_pairs}
    # No candidate-overlap leakage between train and val splits.
    assert train_cands.isdisjoint(val_cands)
    # Each val candidate must have at least one relevant job.
    for c in val_cands:
        assert len(ds.relevant_jobs.get(c, set())) >= 1


def test_pairs_indices_in_range() -> None:
    ds = generate_dataset(n_candidates=N_CAND, n_jobs=N_JOBS, seed=0)
    for c, j in ds.train_pairs + ds.val_pairs:
        assert 0 <= c < N_CAND
        assert 0 <= j < N_JOBS


# --------------------------------------------------------------------------
# collate
# --------------------------------------------------------------------------
def test_collate_offsets_and_flat_input() -> None:
    token_lists = [[3, 4, 5], [6], [7, 8]]
    flat, offsets = collate(token_lists)
    assert isinstance(flat, torch.Tensor) and isinstance(offsets, torch.Tensor)
    assert flat.dtype == torch.long and offsets.dtype == torch.long
    # flat is the concatenation of all token ids.
    assert flat.tolist() == [3, 4, 5, 6, 7, 8]
    # offsets[i] = start index of sample i in flat.
    assert offsets.tolist() == [0, 3, 4]
    assert offsets.shape[0] == len(token_lists)


def test_collate_works_with_embeddingbag_mean() -> None:
    # The collate output must drive nn.EmbeddingBag(mode="mean") directly.
    bag = torch.nn.EmbeddingBag(num_embeddings=16, embedding_dim=8, mode="mean")
    flat, offsets = collate([[1, 2], [3], [4, 5, 6]])
    out = bag(flat, offsets)
    assert out.shape == (3, 8)
    assert torch.isfinite(out).all()
