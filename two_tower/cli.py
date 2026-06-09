"""Command-line interface for the two-tower job/candidate matcher."""

from __future__ import annotations

import argparse

from .device import get_device
from .eval import evaluate
from .retrieval import top_k_jobs
from .train import TrainConfig, TrainResult, load_checkpoint, save_checkpoint, train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="two_tower",
        description="Two-tower (dual-encoder) JOB <-> CANDIDATE matcher.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train a model and save a checkpoint.")
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument(
        "--out",
        type=str,
        default=None,
        help="Checkpoint output path (default: no checkpoint written).",
    )

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a saved checkpoint.")
    p_eval.add_argument("--checkpoint", type=str, required=True)
    p_eval.add_argument("--k", type=int, default=10)

    # match
    p_match = sub.add_parser("match", help="Show top-k jobs for a candidate.")
    p_match.add_argument("--candidate", type=int, required=True, help="Candidate index.")
    p_match.add_argument("--k", type=int, default=10)
    p_match.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint; if omitted, trains a quick model first.",
    )

    return parser


def _cmd_train(args: argparse.Namespace) -> None:
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    device = get_device()
    result = train(config, device=device, verbose=True)
    if args.out is not None:
        save_checkpoint(args.out, result)
        print(f"Saved checkpoint to {args.out}")
    final = result.history[-1] if result.history else {}
    if final:
        print(
            f"Final epoch {final.get('epoch')}: "
            f"loss={final.get('loss'):.4f} "
            f"recall_at_k={final.get('recall_at_k'):.4f} "
            f"mrr={final.get('mrr'):.4f}"
        )


def _cmd_evaluate(args: argparse.Namespace) -> None:
    device = get_device()
    result = load_checkpoint(args.checkpoint, device=device)
    metrics = evaluate(result.model, result.vocab, result.dataset, device, k=args.k)
    print(f"Evaluation (k={metrics['k']}):")
    print(f"  recall_at_k = {metrics['recall_at_k']:.4f}")
    print(f"  mrr         = {metrics['mrr']:.4f}")
    print(f"  ndcg_at_k   = {metrics['ndcg_at_k']:.4f}")


def _cmd_match(args: argparse.Namespace) -> None:
    device = get_device()
    if args.checkpoint is not None:
        result: TrainResult = load_checkpoint(args.checkpoint, device=device)
    else:
        print("No checkpoint provided; training a quick model (epochs=3)...")
        result = train(TrainConfig(epochs=3), device=device, verbose=True)

    dataset = result.dataset
    if not 0 <= args.candidate < len(dataset.candidates):
        raise SystemExit(
            f"candidate index {args.candidate} out of range "
            f"[0, {len(dataset.candidates)})"
        )

    candidate = dataset.candidates[args.candidate]
    print(f"Candidate [{args.candidate}] ({candidate.role}/{candidate.seniority}):")
    print(f"  {candidate.text}")
    print()

    results = top_k_jobs(result.model, result.vocab, dataset, args.candidate, args.k, device)
    print(f"Top-{args.k} jobs:")
    for rank, (job_idx, score) in enumerate(results, start=1):
        job = dataset.jobs[job_idx]
        print(f"  {rank:>2}. job[{job_idx}] score={score:.4f} ({job.role}/{job.seniority})")
        print(f"      {job.text}")


def main(argv: list[str] | None = None) -> None:
    """Entry point: parse args and dispatch to the requested subcommand."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        _cmd_train(args)
    elif args.command == "evaluate":
        _cmd_evaluate(args)
    elif args.command == "match":
        _cmd_match(args)
    else:  # pragma: no cover - argparse enforces a valid command
        parser.error(f"unknown command: {args.command}")
