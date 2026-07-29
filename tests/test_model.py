"""Tests for two_tower.model: TextTower and TwoTowerModel."""

from __future__ import annotations

import torch

from two_tower.data import collate
from two_tower.model import TextTower, TwoTowerModel


def _make_batch(token_lists):
    """Helper: collate a list of token-id lists into (flat, offsets)."""
    return collate(token_lists)


# --------------------------------------------------------------------------
# TextTower
# --------------------------------------------------------------------------
def test_text_tower_output_shape_and_l2_norm() -> None:
    torch.manual_seed(0)
    out_dim = 64
    tower = TextTower(vocab_size=50, embed_dim=32, hidden_dim=48, out_dim=out_dim)
    tower.eval()
    flat, offsets = _make_batch([[2, 3, 4], [5], [6, 7]])
    with torch.no_grad():
        emb = tower(flat, offsets)
    assert emb.shape == (3, out_dim)
    norms = emb.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_text_tower_respects_out_dim() -> None:
    torch.manual_seed(0)
    tower = TextTower(vocab_size=30, out_dim=16)
    tower.eval()
    flat, offsets = _make_batch([[1, 2], [3, 4, 5]])
    with torch.no_grad():
        emb = tower(flat, offsets)
    assert emb.shape == (2, 16)


# --------------------------------------------------------------------------
# TwoTowerModel
# --------------------------------------------------------------------------
def test_encode_candidate_and_job_are_normalized() -> None:
    torch.manual_seed(0)
    model = TwoTowerModel(vocab_size=40, embed_dim=24, hidden_dim=32, out_dim=16)
    model.eval()
    c_flat, c_off = _make_batch([[2, 3], [4], [5, 6, 7]])
    j_flat, j_off = _make_batch([[8, 9], [10], [11, 12]])
    with torch.no_grad():
        c_emb = model.encode_candidate(c_flat, c_off)
        j_emb = model.encode_job(j_flat, j_off)
    assert c_emb.shape == (3, 16)
    assert j_emb.shape == (3, 16)
    for emb in (c_emb, j_emb):
        norms = emb.norm(dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_forward_returns_bxb_logits_scaled_by_temperature() -> None:
    torch.manual_seed(0)
    temp = 0.07
    model = TwoTowerModel(vocab_size=40, out_dim=16, temperature=temp)
    model.eval()
    c_flat, c_off = _make_batch([[2, 3], [4, 5], [6, 7]])
    j_flat, j_off = _make_batch([[8, 9], [10, 11], [12, 13]])
    with torch.no_grad():
        logits = model(c_flat, c_off, j_flat, j_off)
        c_emb = model.encode_candidate(c_flat, c_off)
        j_emb = model.encode_job(j_flat, j_off)
    assert logits.shape == (3, 3)  # [B, B], rows = candidates
    assert torch.isfinite(logits).all()
    # logits == (cand @ job.T) / temperature.
    expected = (c_emb @ j_emb.t()) / temp
    assert torch.allclose(logits, expected, atol=1e-5)
    # Cosine similarities are in [-1, 1], so |logits| <= 1/temperature + eps.
    assert logits.abs().max().item() <= (1.0 / temp) + 1e-3


def test_separate_towers_by_default() -> None:
    torch.manual_seed(0)
    model = TwoTowerModel(vocab_size=40, out_dim=16, share_embeddings=False)
    assert hasattr(model, "candidate_tower")
    assert hasattr(model, "job_tower")
    assert model.candidate_tower is not model.job_tower


def test_share_embeddings_ties_bag_table() -> None:
    torch.manual_seed(0)
    model = TwoTowerModel(vocab_size=40, out_dim=16, share_embeddings=True)
    cand_bag = _find_embedding_bag(model.candidate_tower)
    job_bag = _find_embedding_bag(model.job_tower)
    assert cand_bag is not None and job_bag is not None
    # Shared embedding table -> same underlying weight tensor.
    assert cand_bag.weight.data_ptr() == job_bag.weight.data_ptr()


def _find_embedding_bag(module: torch.nn.Module):
    for m in module.modules():
        if isinstance(m, torch.nn.EmbeddingBag):
            return m
    return None
