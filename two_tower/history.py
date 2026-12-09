"""Represent users by what they interacted with ("history" queries).

Many recommenders have no text about the user at all, only a log: books they
rated, movies they watched, products they bought. The two-tower recipe for
that (YouTube DNN style) is to make the *query* a bag of the user's history:

* the history item ids themselves (``liked_ids=...``, one learned embedding each);
* aggregated content of those items (their authors, genres, tags, ...).

``history_record`` builds such a query for a list of item ids, and
``sequence_examples`` turns per-user interaction logs into training examples
where the query is a slice of history and the target is an item *not* in it,
so the model learns to predict what comes next, not to echo the input.

Set ``RecommenderConfig(history_field="liked_ids")`` so that items already in
a query's history are never recommended back.
"""

from __future__ import annotations

import random
from typing import Any, Iterable, Mapping, Sequence

__all__ = ["history_record", "sequence_examples", "split_last"]


def _flat(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if v is not None and str(v).strip()]
    s = str(value).strip()
    return [s] if s else []


def history_record(
    item_ids: Sequence[Any],
    items: Mapping[str, Mapping[str, Any]],
    fields: Sequence[str] = (),
    max_len: int = 50,
    history_field: str = "liked_ids",
) -> dict[str, list[str]]:
    """Build a query record from a user's (most recent last) item history.

    Args:
        item_ids: Item ids the user interacted with, oldest first.
        items: ``{item_id: record}`` catalog to pull content ``fields`` from.
        fields: Item fields to aggregate into the query (e.g. ``["authors", "tags"]``).
        max_len: Keep only the most recent ``max_len`` items.
        history_field: Name of the id field; must end in ``_ids``.
    """
    ids = [str(i) for i in item_ids][-max_len:]
    rec: dict[str, list[str]] = {history_field: ids}
    for f in fields:
        vals: list[str] = []
        for i in ids:
            item = items.get(i)
            if isinstance(item, Mapping):
                vals.extend(_flat(item.get(f)))
        if vals:
            rec[f] = vals
    return rec


def sequence_examples(
    sequences: Mapping[Any, Sequence[Any]],
    items: Mapping[str, Mapping[str, Any]],
    fields: Sequence[str] = (),
    max_len: int = 50,
    min_history: int = 2,
    per_user: int = 5,
    ordered: bool = True,
    seed: int = 0,
    history_field: str = "liked_ids",
) -> tuple[dict[str, dict], list[tuple[str, str]]]:
    """Turn interaction logs into ``(queries, pairs)`` for :meth:`Recommender.fit`.

    For each user, up to ``per_user`` target positions are sampled. With
    ``ordered=True`` (timestamps available) the query is the history *before*
    the target. With ``ordered=False`` (a set, no time) the query is a random
    sample of the user's *other* items.

    Returns:
        ``queries`` as ``{"<user>#<n>": history_record}`` and ``pairs`` as
        ``[("<user>#<n>", target_item_id)]``.
    """
    rng = random.Random(seed)
    queries: dict[str, dict] = {}
    pairs: list[tuple[str, str]] = []
    for user, seq in sequences.items():
        seq = [str(i) for i in seq if str(i) in items]
        if len(seq) <= min_history:
            continue
        positions = list(range(min_history, len(seq)))
        rng.shuffle(positions)
        for n, t in enumerate(positions[:per_user]):
            if ordered:
                hist = seq[max(0, t - max_len) : t]
            else:
                others = seq[:t] + seq[t + 1 :]
                hist = rng.sample(others, min(len(others), max_len))
            qid = f"{user}#{n}"
            queries[qid] = history_record(hist, items, fields, max_len, history_field)
            pairs.append((qid, seq[t]))
    return queries, pairs


def split_last(
    sequences: Mapping[Any, Sequence[Any]], n_last: int = 1, min_len: int = 3
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Leave-last-out split: ``(train_sequences, held_out_last_items)``."""
    train, test = {}, {}
    for user, seq in sequences.items():
        seq = [str(i) for i in seq]
        if len(seq) >= min_len:
            train[str(user)], test[str(user)] = seq[:-n_last], seq[-n_last:]
        else:
            train[str(user)] = seq
    return train, test


def iter_histories(sequences: Mapping[Any, Iterable[Any]]):  # pragma: no cover - tiny helper
    for user, seq in sequences.items():
        yield str(user), [str(i) for i in seq]
