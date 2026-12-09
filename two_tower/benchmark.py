"""Honest offline evaluation: ranking metrics + standard baselines.

A recommender is only interesting relative to simple alternatives, so every
example in this repo reports the same table:

* **random**
* **popularity**: most-interacted items first (a surprisingly strong baseline)
* **tf-idf**: keyword match between query and item text (content-only)
* **item-kNN**: "people who liked X also liked Y" co-occurrence (history queries only)
* **two-tower**

All scorers share one signature, ``score(query_ids) -> np.ndarray[Q, n_items]``,
and :func:`rank_metrics` applies the same exclusions (already-seen items) to all.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import torch

from .features import Record, featurize

__all__ = [
    "rank_metrics",
    "popularity_scorer",
    "random_scorer",
    "TfidfScorer",
    "ItemKNN",
    "compare",
    "format_table",
]

Scorer = Callable[[Sequence[str]], np.ndarray]


def rank_metrics(
    scorer: Scorer,
    relevant: Mapping[str, set[str]],
    item_ids: Sequence[str],
    k: int = 10,
    exclude: Mapping[str, set[str]] | None = None,
    batch_size: int = 512,
) -> dict[str, float]:
    """Mean recall@k, hit_rate@k, ndcg@k and MRR over queries in ``relevant``."""
    col = {iid: n for n, iid in enumerate(item_ids)}
    qids = [q for q, rel in relevant.items() if any(i in col for i in rel)]
    tot = Counter()
    for s0 in range(0, len(qids), batch_size):
        chunk = qids[s0 : s0 + batch_size]
        scores = torch.as_tensor(np.asarray(scorer(chunk), dtype=np.float32))
        for row, q in enumerate(chunk):
            s = scores[row]
            rel = {i for i in relevant[q] if i in col}
            if exclude and q in exclude:
                idx = [col[i] for i in exclude[q] - rel if i in col]
                if idx:
                    s[idx] = -math.inf
            rel_idx = torch.tensor([col[i] for i in rel])
            ranks = (s[None, :] > s[rel_idx][:, None]).sum(dim=1).sort().values.tolist()
            hits = [r for r in ranks if r < k]
            tot["recall"] += len(hits) / len(rel)
            tot["hit"] += 1.0 if hits else 0.0
            tot["ndcg"] += sum(1 / math.log2(r + 2) for r in hits) / sum(
                1 / math.log2(n + 2) for n in range(min(k, len(rel)))
            )
            tot["mrr"] += 1.0 / (ranks[0] + 1)
    n = max(1, len(qids))
    return {
        f"recall@{k}": tot["recall"] / n,
        f"hit_rate@{k}": tot["hit"] / n,
        f"ndcg@{k}": tot["ndcg"] / n,
        "mrr": tot["mrr"] / n,
    }


def random_scorer(n_items: int, seed: int = 0) -> Scorer:
    rng = np.random.default_rng(seed)
    return lambda qids: rng.random((len(qids), n_items))


def popularity_scorer(train_pairs: Iterable[tuple[str, str]], item_ids: Sequence[str]) -> Scorer:
    pop = Counter(str(i) for _, i in train_pairs)
    vec = np.array([pop.get(i, 0) for i in item_ids], dtype=np.float32)
    return lambda qids: np.tile(vec, (len(qids), 1))


class TfidfScorer:
    """TF-IDF cosine over the same tokens the model sees (inverted index; no deps)."""

    def __init__(self, items: Mapping[str, Record], item_ids: Sequence[str], queries: Mapping[str, Record],
                 bigrams: bool = True) -> None:
        self.item_ids = list(item_ids)
        self.queries = queries
        self.bigrams = bigrams
        docs = [Counter(featurize(items[i], bigrams=bigrams)) for i in self.item_ids]
        df = Counter(t for d in docs for t in d)
        n = len(docs)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for row, d in enumerate(docs):
            for t, w in self._vec(d).items():
                self.postings[t].append((row, w))

    def _vec(self, counts: Counter) -> dict[str, float]:
        v = {t: c * self.idf.get(t, 0.0) for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items() if x}

    def __call__(self, qids: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(qids), len(self.item_ids)), dtype=np.float32)
        for r, q in enumerate(qids):
            for t, w in self._vec(Counter(featurize(self.queries[q], bigrams=self.bigrams))).items():
                for row, iw in self.postings.get(t, ()):
                    out[r, row] += w * iw
        return out


class ItemKNN:
    """Item-to-item co-occurrence ("also liked"), cosine-normalized.

    ``score(history) = sum_h cooc(h, i) / sqrt(pop(h) * pop(i))``, computed as
    two sparse products so it scales to large catalogs without a dense
    item x item matrix.
    """

    def __init__(self, train_histories: Iterable[Sequence[str]], item_ids: Sequence[str],
                 query_histories: Mapping[str, Sequence[str]]) -> None:
        self.col = {iid: n for n, iid in enumerate(item_ids)}
        self.n_items = len(item_ids)
        self.query_histories = query_histories
        rows, cols = [], []
        u = 0
        for hist in train_histories:
            idx = {self.col[i] for i in hist if i in self.col}
            if len(idx) < 2:
                continue
            rows.extend([u] * len(idx))
            cols.extend(idx)
            u += 1
        vals = torch.ones(len(rows))
        x = torch.sparse_coo_tensor(torch.tensor([rows, cols]), vals, (u, self.n_items)).coalesce()
        pop = torch.zeros(self.n_items).index_add_(0, torch.tensor(cols, dtype=torch.long), vals)
        self.inv_sqrt_pop = 1.0 / torch.sqrt(pop.clamp(min=1.0))
        self.x = x.to_sparse_csr()
        self.xt = x.t().coalesce().to_sparse_csr()

    def __call__(self, qids: Sequence[str]) -> np.ndarray:
        h = torch.zeros(len(qids), self.n_items)
        for r, q in enumerate(qids):
            idx = [self.col[i] for i in self.query_histories.get(q, ()) if i in self.col]
            if idx:
                h[r, idx] = 1.0
        h = h * self.inv_sqrt_pop
        users = torch.sparse.mm(self.x, h.T)            # [U, Q]
        scores = torch.sparse.mm(self.xt, users).T        # [Q, I]
        return (scores * self.inv_sqrt_pop).numpy()


def compare(scorers: Mapping[str, Scorer], relevant: Mapping[str, set[str]], item_ids: Sequence[str],
            k: int = 10, exclude: Mapping[str, set[str]] | None = None) -> dict[str, dict[str, float]]:
    """Run :func:`rank_metrics` for every scorer; returns ``{name: metrics}``."""
    return {name: rank_metrics(fn, relevant, item_ids, k, exclude) for name, fn in scorers.items()}


def format_table(rows: Mapping[str, Mapping[str, float]], highlight: str = "two-tower") -> str:
    cols = list(next(iter(rows.values())))
    best = {c: max(r[c] for r in rows.values()) for c in cols}
    lines = [f"  {'method':<18}" + "".join(f"{c:>12}" for c in cols)]
    for name, m in rows.items():
        cells = "".join(f"{m[c]:>11.3f}{'*' if m[c] == best[c] else ' '}" for c in cols)
        lines.append(f"  {name:<18}{cells}" + ("  <-" if name == highlight else ""))
    lines.append("  (* = best in column)")
    return "\n".join(lines)
