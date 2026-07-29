"""Tests for two_tower.train: seeding, training loop, evaluation, checkpoints."""

from __future__ import annotations

import os

import torch

from two_tower.train import (
    TrainConfig,
    TrainResult,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    train,
)


# --------------------------------------------------------------------------
# set_seed
# --------------------------------------------------------------------------
def test_set_seed_makes_torch_reproducible() -> None:
    set_seed(7)
    a = torch.randn(5)
    set_seed(7)
    b = torch.randn(5)
    assert torch.equal(a, b)


# --------------------------------------------------------------------------
# train: loss decreases, recall beats random baseline
# --------------------------------------------------------------------------
def test_train_loss_decreases_and_beats_random(cpu_device) -> None:
    cfg = TrainConfig(
        epochs=3,
        batch_size=64,
        lr=1e-3,
        seed=0,
        n_candidates=80,
        n_jobs=40,
        k=10,
    )
    result = train(cfg, device=cpu_device, verbose=False)
    assert isinstance(result, TrainResult)
    history = result.history
    assert len(history) == cfg.epochs

    # Per-epoch records carry the contracted fields.
    for rec in history:
        assert "epoch" in rec and "loss" in rec
        assert "recall_at_k" in rec and "mrr" in rec
        assert torch.isfinite(torch.tensor(float(rec["loss"])))

    # Loss must decrease over training.
    assert history[-1]["loss"] < history[0]["loss"]

    # Final recall@k must clearly beat the random baseline (k / n_jobs).
    random_baseline = cfg.k / cfg.n_jobs
    assert history[-1]["recall_at_k"] > random_baseline


def test_train_is_deterministic_given_seed(cpu_device) -> None:
    cfg = TrainConfig(epochs=2, batch_size=64, seed=0,
                      n_candidates=80, n_jobs=40, k=10)
    r1 = train(cfg, device=cpu_device, verbose=False)
    r2 = train(cfg, device=cpu_device, verbose=False)
    losses1 = [round(rec["loss"], 6) for rec in r1.history]
    losses2 = [round(rec["loss"], 6) for rec in r2.history]
    assert losses1 == losses2


# --------------------------------------------------------------------------
# evaluate via train result
# --------------------------------------------------------------------------
def test_evaluate_returns_metric_dict(cpu_device) -> None:
    from two_tower.eval import evaluate

    cfg = TrainConfig(epochs=2, batch_size=64, seed=0,
                      n_candidates=80, n_jobs=40, k=10)
    result = train(cfg, device=cpu_device, verbose=False)
    metrics = evaluate(result.model, result.vocab, result.dataset,
                       cpu_device, k=cfg.k)
    for key in ("recall_at_k", "mrr", "ndcg_at_k", "k"):
        assert key in metrics
    assert metrics["k"] == cfg.k
    for key in ("recall_at_k", "mrr", "ndcg_at_k"):
        assert 0.0 <= metrics[key] <= 1.0


# --------------------------------------------------------------------------
# checkpoint round-trip
# --------------------------------------------------------------------------
def test_checkpoint_save_and_load_preserves_eval(tmp_path, cpu_device) -> None:
    from two_tower.eval import evaluate

    cfg = TrainConfig(epochs=2, batch_size=64, seed=0,
                      n_candidates=80, n_jobs=40, k=10)
    result = train(cfg, device=cpu_device, verbose=False)

    path = os.path.join(str(tmp_path), "ckpt.pt")
    save_checkpoint(path, result)
    assert os.path.exists(path)

    loaded = load_checkpoint(path, device=cpu_device)
    assert isinstance(loaded, TrainResult)

    before = evaluate(result.model, result.vocab, result.dataset,
                      cpu_device, k=cfg.k)
    after = evaluate(loaded.model, loaded.vocab, loaded.dataset,
                     cpu_device, k=cfg.k)
    # A faithful round-trip reproduces the same retrieval metrics.
    assert abs(before["recall_at_k"] - after["recall_at_k"]) < 1e-5
    assert abs(before["mrr"] - after["mrr"]) < 1e-5
