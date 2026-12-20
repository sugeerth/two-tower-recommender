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
        description="Two-tower (dual-encoder) recommender: train on your own data, query, serve.",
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

    # ---- generic recommender on your own data ---------------------------
    p_fit = sub.add_parser("fit", help="Train a recommender on your own CSV/JSON/JSONL files.")
    p_fit.add_argument("--queries", required=True, help="Query records file (needs an id column).")
    p_fit.add_argument("--items", required=True, help="Item records file (needs an id column).")
    p_fit.add_argument("--interactions", required=True, help="Positive pairs file (query_id,item_id).")
    p_fit.add_argument("--val-interactions", default=None, help="Optional held-out pairs for early stopping.")
    p_fit.add_argument("--val-fraction", type=float, default=0.1,
                       help="If no --val-interactions, hold out this fraction of queries (0 disables).")
    p_fit.add_argument("--query-col", default="query_id")
    p_fit.add_argument("--item-col", default="item_id")
    p_fit.add_argument("--epochs", type=int, default=30)
    p_fit.add_argument("--batch-size", type=int, default=128)
    p_fit.add_argument("--lr", type=float, default=3e-3)
    p_fit.add_argument("--dim", type=int, default=64, help="Embedding output dimension.")
    p_fit.add_argument("--seed", type=int, default=0)
    p_fit.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto)")
    p_fit.add_argument("--out", required=True, help="Output model directory.")

    p_rec = sub.add_parser("recommend", help="Top-k items for a free-text query or a known query id.")
    p_rec.add_argument("--model", required=True)
    g = p_rec.add_mutually_exclusive_group(required=True)
    g.add_argument("--query", help="Free text query.")
    g.add_argument("--query-id", help="Known query id.")
    p_rec.add_argument("--k", type=int, default=5)
    p_rec.add_argument("--json", action="store_true", help="Print JSON.")

    p_serve = sub.add_parser("serve", help="Serve a model over HTTP (FastAPI).")
    p_serve.add_argument("--model", required=True)
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    p_web = sub.add_parser("export-web", help="Export a JSON bundle for the static browser demo.")
    p_web.add_argument("--model", required=True)
    p_web.add_argument("--out", default="web/model.json")

    return parser


def _split_holdout(pairs, fraction, seed):
    """Hold out a fraction of *queries* (all their pairs) for validation."""
    import random

    qids = sorted({q for q, _ in pairs})
    random.Random(seed).shuffle(qids)
    held = set(qids[: int(len(qids) * fraction)])
    return [p for p in pairs if p[0] not in held], [p for p in pairs if p[0] in held]


def _cmd_fit(args: argparse.Namespace) -> None:
    from .io import load_interactions, load_records
    from .recommender import Recommender, RecommenderConfig

    queries = load_records(args.queries)
    items = load_records(args.items)
    pairs = load_interactions(args.interactions, args.query_col, args.item_col)
    if args.val_interactions:
        train_pairs, val_pairs = pairs, load_interactions(args.val_interactions, args.query_col, args.item_col)
    elif args.val_fraction > 0:
        train_pairs, val_pairs = _split_holdout(pairs, args.val_fraction, args.seed)
    else:
        train_pairs, val_pairs = pairs, None
    print(f"{len(queries)} queries, {len(items)} items, {len(train_pairs)} train / {len(val_pairs or [])} val pairs")
    cfg = RecommenderConfig(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                            out_dim=args.dim, seed=args.seed)
    rec = Recommender(cfg, device=args.device).fit(queries, items, train_pairs, val_pairs)
    print(f"Saved model to {rec.save(args.out)}")


def _cmd_recommend(args: argparse.Namespace) -> None:
    import json

    from .features import record_to_text
    from .recommender import Recommender

    rec = Recommender.load(args.model)
    matches = rec.recommend(args.query_id or args.query, k=args.k, explain=True)
    if args.json:
        print(json.dumps([m.to_dict() for m in matches], indent=2))
        return
    for rank, m in enumerate(matches, 1):
        why = f"  (shared: {', '.join(m.reasons)})" if m.reasons else ""
        print(f"{rank:>2}. [{m.id}] {m.score:.3f}  {record_to_text(m.record)}{why}")


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .recommender import Recommender
    from .server import create_app

    uvicorn.run(create_app(Recommender.load(args.model)), host=args.host, port=args.port)


def _cmd_export_web(args: argparse.Namespace) -> None:
    from .recommender import Recommender

    print(f"Wrote {Recommender.load(args.model, device='cpu').export_web(args.out)}")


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
    elif args.command == "fit":
        _cmd_fit(args)
    elif args.command == "recommend":
        _cmd_recommend(args)
    elif args.command == "serve":
        _cmd_serve(args)
    elif args.command == "export-web":
        _cmd_export_web(args)
    else:  # pragma: no cover - argparse enforces a valid command
        parser.error(f"unknown command: {args.command}")
