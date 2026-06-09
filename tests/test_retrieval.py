"""Tests for two_tower.retrieval: Index, build_index, top_k_jobs, plus eval metrics."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from two_tower.eval import mrr, ndcg_at_k, recall_at_k
from two_tower.retrieval import Index, build_index, top_k_jobs


# --------------------------------------------------------------------------
# Index / build_index
# --------------------------------------------------------------------------
def test_index_search_returns_exactly_k() -> None:
    torch.manual_seed(0)
    n, d, q, k = 40, 16, 5, 7
    emb = F.normalize(torch.randn(n, d), dim=1)
    idx = build_index(emb)
    assert isinstance(idx, Index)
    queries = F.normalize(torch.randn(q, d), dim=1)
    scores, indices = idx.search(queries, k=k)
    assert scores.shape == (q, k)
    assert indices.shape == (q, k)
    # All returned indices are valid item ids.
    assert int(indices.min()) >= 0
    assert int(indices.max()) < n


def test_index_scores_are_descending() -> None:
    torch.manual_seed(0)
    emb = F.normalize(torch.randn(30, 8), dim=1)
    idx = build_index(emb)
    queries = F.normalize(torch.randn(3, 8), dim=1)
    scores, _ = idx.search(queries, k=5)
    # Top-k scores must be sorted high-to-low per query.
    for row in scores:
        diffs = row[:-1] - row[1:]
        assert (diffs >= -1e-5).all()


def test_identical_query_ranks_its_item_first() -> None:
    # A query identical to a stored item should retrieve that item at rank 0
    # with (near) maximal cosine score of 1.0.
    torch.manual_seed(0)
    emb = F.normalize(torch.randn(25, 12), dim=1)
    idx = build_index(emb)
    target = 11
    query = emb[target : target + 1].clone()
    scores, indices = idx.search(query, k=3)
    assert int(indices[0, 0]) == target
    assert abs(float(scores[0, 0]) - 1.0) < 1e-4


# --------------------------------------------------------------------------
# top_k_jobs against a real (tiny) model
# --------------------------------------------------------------------------
def test_top_k_jobs_shape_and_ordering(tiny_dataset, cpu_device) -> None:
    from two_tower.data import Vocab
    from two_tower.model import TwoTowerModel

    torch.manual_seed(0)
    texts = [e.text for e in tiny_dataset.candidates] + [
        e.text for e in tiny_dataset.jobs
    ]
    vocab = Vocab.build(texts)
    model = TwoTowerModel(vocab_size=len(vocab), out_dim=16).to(cpu_device)
    model.eval()

    k = 5
    results = top_k_jobs(model, vocab, tiny_dataset, candidate_idx=0, k=k,
                         device=cpu_device)
    assert len(results) == k
    job_ids = [j for j, _ in results]
    scores = [s for _, s in results]
    # Valid job indices, unique, scores descending.
    assert all(0 <= j < len(tiny_dataset.jobs) for j in job_ids)
    assert len(set(job_ids)) == len(job_ids)
    assert all(scores[i] >= scores[i + 1] - 1e-5 for i in range(len(scores) - 1))


def test_candidate_identical_to_job_ranks_that_job_high(cpu_device) -> None:
    # Build a model where candidate & job towers share weights, then make a
    # candidate whose text is identical to a job's text. That job must rank
    # at (or very near) the top.
    from two_tower.data import Vocab, generate_dataset
    from two_tower.model import TwoTowerModel

    torch.manual_seed(0)
    ds = generate_dataset(n_candidates=20, n_jobs=20, seed=0)
    # Overwrite candidate 0's text to be identical to job 3's text.
    target_job = 3
    ds.candidates[0].text = ds.jobs[target_job].text

    texts = [e.text for e in ds.candidates] + [e.text for e in ds.jobs]
    vocab = Vocab.build(texts)
    # Sharing the embedding table + identical text makes the two encoders see
    # the same input; the matching job should score highest.
    model = TwoTowerModel(vocab_size=len(vocab), out_dim=16,
                          share_embeddings=True).to(cpu_device)
    model.eval()

    results = top_k_jobs(model, vocab, ds, candidate_idx=0, k=5,
                         device=cpu_device)
    top_jobs = [j for j, _ in results]
    assert target_job in top_jobs
    # It should be highly ranked (top-3 is a generous, robust bound).
    assert top_jobs.index(target_job) < 3


# --------------------------------------------------------------------------
# Ranking metrics sanity (used by eval / retrieval)
# --------------------------------------------------------------------------
def test_recall_mrr_ndcg_perfect_ranking() -> None:
    ranked = {0: [2, 5, 9], 1: [4, 1, 0]}
    relevant = {0: {2}, 1: {4}}
    ranked_lists = [ranked[0], ranked[1]]
    rel = {0: relevant[0], 1: relevant[1]}
    # Relevant item is at rank 0 for both queries.
    assert recall_at_k(ranked_lists, rel, k=3) == 1.0
    assert mrr(ranked_lists, rel) == 1.0
    assert abs(ndcg_at_k(ranked_lists, rel, k=3) - 1.0) < 1e-9


def test_recall_at_k_partial() -> None:
    # Query 0: relevant item at rank 2 (within k=3) -> hit.
    # Query 1: relevant item not in the top-k list -> miss.
    ranked_lists = [[7, 8, 2], [3, 6, 1]]
    rel = {0: {2}, 1: {9}}
    assert recall_at_k(ranked_lists, rel, k=3) == 0.5
    # MRR for query 0 is 1/3; query 1 contributes 0 => mean 1/6.
    assert abs(mrr(ranked_lists, rel) - (1.0 / 3.0) / 2.0) < 1e-9
