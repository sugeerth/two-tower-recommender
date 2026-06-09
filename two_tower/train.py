"""Training loop, seeding and checkpointing for the two-tower matcher.

Trains a :class:`TwoTowerModel` with in-batch softmax (CLIP-style) negatives on
synthetic candidate/job positive pairs, evaluating retrieval metrics on a
held-out validation split after every epoch. Everything is deterministic given
a seed and runs cheaply on CPU/MPS.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.optim import AdamW

from .data import JobMatchDataset, Vocab, collate, generate_dataset
from .device import get_device
from .eval import evaluate
from .losses import in_batch_softmax_loss
from .model import TwoTowerModel


@dataclass
class TrainConfig:
    """Hyperparameters and dataset sizing for a training run."""

    epochs: int = 5
    batch_size: int = 128
    lr: float = 1e-3
    embed_dim: int = 64
    hidden_dim: int = 128
    out_dim: int = 64
    temperature: float = 0.07
    seed: int = 0
    n_candidates: int = 400
    n_jobs: int = 200
    k: int = 10


@dataclass
class TrainResult:
    """Outputs of a training run: trained model, vocab, data and per-epoch log."""

    model: TwoTowerModel
    vocab: Vocab
    dataset: JobMatchDataset
    history: list[dict] = field(default_factory=list)


def set_seed(seed: int) -> None:
    """Seed ``random``, ``numpy`` and ``torch`` for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_vocab(dataset: JobMatchDataset) -> Vocab:
    """Build a vocabulary from all candidate and job texts."""
    texts = [ex.text for ex in dataset.candidates]
    texts += [ex.text for ex in dataset.jobs]
    return Vocab.build(texts)


def _encode_pair_batch(
    dataset: JobMatchDataset,
    vocab: Vocab,
    pairs: list[tuple[int, int]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate both sides of a batch of (candidate_idx, job_idx) positive pairs.

    Returns ``(c_input, c_offsets, j_input, j_offsets)`` ready for
    ``TwoTowerModel.forward``.
    """
    cand_tokens = [vocab.encode(dataset.candidates[c_idx].text) for c_idx, _ in pairs]
    job_tokens = [vocab.encode(dataset.jobs[j_idx].text) for _, j_idx in pairs]

    c_input, c_offsets = collate(cand_tokens)
    j_input, j_offsets = collate(job_tokens)

    return (
        c_input.to(device),
        c_offsets.to(device),
        j_input.to(device),
        j_offsets.to(device),
    )


def train(config: TrainConfig, device: torch.device | None = None, verbose: bool = True) -> TrainResult:
    """Train a two-tower model and evaluate it on validation each epoch.

    Builds the dataset and vocabulary, batches ``train_pairs`` (both sides
    collated for ``nn.EmbeddingBag``), optimizes with AdamW and the symmetric
    in-batch softmax loss, and records ``{epoch, loss, recall_at_k, mrr}`` per
    epoch. Deterministic for a fixed ``config.seed``.
    """
    set_seed(config.seed)
    if device is None:
        device = get_device()

    dataset = generate_dataset(
        n_candidates=config.n_candidates,
        n_jobs=config.n_jobs,
        seed=config.seed,
    )
    vocab = _build_vocab(dataset)

    model = TwoTowerModel(
        vocab_size=len(vocab),
        embed_dim=config.embed_dim,
        hidden_dim=config.hidden_dim,
        out_dim=config.out_dim,
        temperature=config.temperature,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=config.lr)

    # Seeded generator so per-epoch pair shuffling is reproducible.
    shuffle_rng = random.Random(config.seed)
    train_pairs = list(dataset.train_pairs)

    history: list[dict] = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        shuffle_rng.shuffle(train_pairs)

        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(train_pairs), config.batch_size):
            batch = train_pairs[start : start + config.batch_size]
            # In-batch negatives need >=2 distinct rows to be meaningful.
            if len(batch) < 2:
                continue

            c_input, c_offsets, j_input, j_offsets = _encode_pair_batch(
                dataset, vocab, batch, device
            )

            logits = model(c_input, c_offsets, j_input, j_offsets)
            loss = in_batch_softmax_loss(logits)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.detach())
            n_batches += 1

        avg_loss = epoch_loss / n_batches if n_batches else 0.0
        metrics = evaluate(model, vocab, dataset, device, k=config.k)

        record = {
            "epoch": epoch,
            "loss": avg_loss,
            "recall_at_k": metrics["recall_at_k"],
            "mrr": metrics["mrr"],
        }
        history.append(record)

        if verbose:
            print(
                f"epoch {epoch:>2d} | loss {avg_loss:.4f} | "
                f"recall@{config.k} {metrics['recall_at_k']:.4f} | "
                f"mrr {metrics['mrr']:.4f}"
            )

    return TrainResult(model=model, vocab=vocab, dataset=dataset, history=history)


def _infer_model_kwargs(result: TrainResult) -> dict:
    """Infer constructor kwargs from a model's tensor shapes.

    Reads dimensions straight off the state dict so we don't depend on how
    ``TextTower`` happens to store its hyperparameters as attributes:
      * embed_dim  = EmbeddingBag weight columns
      * hidden_dim = first Linear layer rows
      * out_dim    = final Linear layer rows
    """
    state = result.model.state_dict()

    def _find(suffix: str, dim: int) -> int:
        for name, tensor in state.items():
            if name.endswith(suffix):
                return int(tensor.shape[dim])
        raise KeyError(f"could not locate '{suffix}' in model state dict")

    # EmbeddingBag table: [vocab_size, embed_dim]. The tower stores it as
    # ``<tower>.embedding.weight`` (an nn.EmbeddingBag).
    embed_w = next(
        t
        for n, t in state.items()
        if n.endswith("embedding.weight") and t.dim() == 2
    )
    embed_dim = int(embed_w.shape[1])

    # MLP Linear weights are [out_features, in_features]; the first has in=embed_dim,
    # the last produces out_dim. Restrict to the candidate tower's MLP linears so
    # the EmbeddingBag table (also a 2D ``.weight``) is never mistaken for a Linear.
    linears = [
        (int(t.shape[1]), int(t.shape[0]))
        for n, t in state.items()
        if ".mlp." in n and n.endswith(".weight") and t.dim() == 2 and "candidate" in n.lower()
    ]
    if not linears:
        linears = [
            (int(t.shape[1]), int(t.shape[0]))
            for n, t in state.items()
            if ".mlp." in n and n.endswith(".weight") and t.dim() == 2
        ]
    # First Linear: in_features == embed_dim, out_features == hidden_dim.
    first = next((out for in_f, out in linears if in_f == embed_dim), None)
    hidden_dim = first if first is not None else (linears[0][1] if linears else embed_dim)
    # Final Linear: its in_features == hidden_dim, out_features == out_dim.
    last = next((out for in_f, out in linears if in_f == hidden_dim), None)
    out_dim = last if last is not None else (linears[-1][1] if linears else embed_dim)

    return {
        "vocab_size": len(result.vocab),
        "embed_dim": embed_dim,
        "hidden_dim": hidden_dim,
        "out_dim": out_dim,
        "temperature": float(result.model.temperature),
    }


def save_checkpoint(path: str, result: TrainResult) -> None:
    """Serialize model weights, vocab, dataset and history to ``path``.

    Stored on CPU so the checkpoint loads on any device.
    """
    payload = {
        "version": "0.1.0",
        "model_state": {k: v.cpu() for k, v in result.model.state_dict().items()},
        "model_kwargs": _infer_model_kwargs(result),
        "vocab": result.vocab,
        "dataset": result.dataset,
        "history": result.history,
    }
    torch.save(payload, path)


def load_checkpoint(path: str, device: torch.device | None = None) -> TrainResult:
    """Load a checkpoint produced by :func:`save_checkpoint`.

    Rebuilds the :class:`TwoTowerModel` from stored kwargs, restores weights and
    returns a :class:`TrainResult` on the requested (or auto-detected) device.
    """
    if device is None:
        device = get_device()

    payload = torch.load(path, map_location="cpu", weights_only=False)

    kwargs = payload["model_kwargs"]
    model = TwoTowerModel(
        vocab_size=kwargs["vocab_size"],
        embed_dim=kwargs["embed_dim"],
        hidden_dim=kwargs["hidden_dim"],
        out_dim=kwargs["out_dim"],
        temperature=kwargs["temperature"],
    )
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()

    return TrainResult(
        model=model,
        vocab=payload["vocab"],
        dataset=payload["dataset"],
        history=payload["history"],
    )
