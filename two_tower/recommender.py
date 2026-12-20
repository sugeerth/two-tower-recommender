"""High-level, domain-agnostic two-tower recommender.

``Recommender`` is the API most people should use. It trains a two-tower model
on *your* data -- any two kinds of things that get matched (candidates & jobs,
users & products, questions & answers, ...) -- and serves fast top-k retrieval.

Vocabulary used throughout:

* **query**: the side you search *from* (a candidate, a user, a search string).
* **item**: the side you search *over* (a job, a product, a document).
* **interaction**: a positive ``(query_id, item_id)`` pair (applied, hired,
  clicked, purchased, ...). These are the only labels the model needs.

Records can be plain strings or dicts of fields; see :mod:`two_tower.features`.

Example::

    from two_tower import Recommender

    rec = Recommender().fit(queries, items, interactions)
    rec.recommend("senior python engineer who knows kubernetes", k=5)
    rec.save("models/jobs")
    rec = Recommender.load("models/jobs")
"""

from __future__ import annotations

import base64
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import torch
from torch.optim import AdamW

from .data import collate
from .device import get_device
from .features import Record, featurize
from .losses import masked_in_batch_softmax_loss
from .model import TwoTowerModel

__all__ = ["RecommenderConfig", "Match", "Recommender"]

FORMAT_VERSION = 1
PAD, UNK = "<pad>", "<unk>"

# Words never shown as match "reasons" (they carry no meaning for a human).
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have i in is it its of on or our the to us we will with you your "
    "yrs years year engineer looking want".split()
)


@dataclass
class RecommenderConfig:
    """Model + training hyperparameters. Defaults work well for 1k-100k rows."""

    embed_dim: int = 64
    hidden_dim: int = 128
    out_dim: int = 64
    temperature: float = 0.15
    share_embeddings: bool = True  # one vocabulary table: aliases learned on either side help both
    epochs: int = 30
    batch_size: int = 128
    lr: float = 3e-3
    weight_decay: float = 1e-4
    min_freq: int = 1
    bigrams: bool = True
    seed: int = 0
    patience: int = 5  # early-stopping patience (epochs) when validating
    eval_k: int = 10
    # For history-style queries (see two_tower.history): the query field that
    # lists already-consumed item ids. Those items are never recommended back.
    history_field: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RecommenderConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Match:
    """One retrieval result."""

    id: str
    score: float
    record: Record
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "score": round(self.score, 6), "record": self.record, "reasons": self.reasons}


def _as_records(data: Mapping[Any, Record] | Sequence[Mapping[str, Any]] | Sequence[str]) -> dict[str, Record]:
    """Normalize the accepted input shapes into ``{id: record}``."""
    if isinstance(data, Mapping):
        return {str(k): v for k, v in data.items()}
    out: dict[str, Record] = {}
    for i, rec in enumerate(data):
        if isinstance(rec, Mapping) and "id" in rec:
            out[str(rec["id"])] = dict(rec)
        else:
            out[str(i)] = rec
    return out


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Recommender:
    """Train, query, update, evaluate and persist a two-tower recommender."""

    def __init__(self, config: RecommenderConfig | None = None, device: str | torch.device | None = None) -> None:
        self.config = config or RecommenderConfig()
        self.device = torch.device(device) if isinstance(device, str) else (device or get_device())
        self.model: TwoTowerModel | None = None
        self.itos: list[str] = []
        self.stoi: dict[str, int] = {}
        self.queries: dict[str, Record] = {}
        self.items: dict[str, Record] = {}
        self.seen: dict[str, set[str]] = {}
        self.history: list[dict[str, float]] = []
        self._item_ids: list[str] = []
        self._item_emb: torch.Tensor = torch.empty(0, 0)
        self._query_ids: list[str] = []
        self._query_emb: torch.Tensor | None = None

    # ------------------------------------------------------------------ text
    def _tokens(self, record: Record) -> list[str]:
        return featurize(record, bigrams=self.config.bigrams)

    def _ids(self, record: Record) -> list[int]:
        unk = self.stoi[UNK]
        ids = [self.stoi[t] for t in self._tokens(record) if t in self.stoi]
        return ids or [unk]

    def _build_vocab(self, records: Iterable[Record]) -> None:
        counter: Counter[str] = Counter()
        for rec in records:
            counter.update(set(self._tokens(rec)))
        kept = sorted(
            (t for t, c in counter.items() if c >= self.config.min_freq),
            key=lambda t: (-counter[t], t),
        )
        self.itos = [PAD, UNK] + kept
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    # -------------------------------------------------------------- encoding
    def _require_model(self) -> TwoTowerModel:
        if self.model is None:
            raise RuntimeError("Recommender is not fitted: call fit() or Recommender.load() first.")
        return self.model

    @torch.no_grad()
    def _encode(self, records: Sequence[Record], side: str, batch_size: int = 1024) -> torch.Tensor:
        model = self._require_model()
        model.eval()
        fn = model.encode_candidate if side == "query" else model.encode_job
        if not records:
            return torch.empty(0, self.config.out_dim)
        chunks = []
        for s in range(0, len(records), batch_size):
            flat, off = collate([self._ids(r) for r in records[s : s + batch_size]])
            chunks.append(fn(flat.to(self.device), off.to(self.device)).cpu())
        return torch.cat(chunks)

    def encode_queries(self, records: Sequence[Record]) -> np.ndarray:
        """Embed query records -> ``[N, out_dim]`` float32 (L2-normalized)."""
        return self._encode(list(records), "query").numpy()

    def encode_items(self, records: Sequence[Record]) -> np.ndarray:
        """Embed item records -> ``[N, out_dim]`` float32 (L2-normalized)."""
        return self._encode(list(records), "item").numpy()

    def _reindex(self) -> None:
        self._item_ids = list(self.items)
        self._item_emb = self._encode([self.items[i] for i in self._item_ids], "item")
        self._query_emb = None  # query index is built lazily (only reverse search needs it)

    def _query_index(self) -> tuple[list[str], torch.Tensor]:
        if self._query_emb is None:
            self._query_ids = list(self.queries)
            self._query_emb = self._encode([self.queries[q] for q in self._query_ids], "query")
        return self._query_ids, self._query_emb

    def _history_ban(self, record: Record) -> set[str]:
        field_name = self.config.history_field
        if not field_name or not isinstance(record, Mapping):
            return set()
        value = record.get(field_name) or []
        return {str(v) for v in (value if isinstance(value, (list, tuple, set)) else [value])}

    # --------------------------------------------------------------- training
    def fit(
        self,
        queries: Mapping[Any, Record] | Sequence[Any],
        items: Mapping[Any, Record] | Sequence[Any],
        interactions: Iterable[tuple[Any, Any]],
        val_interactions: Iterable[tuple[Any, Any]] | None = None,
        verbose: bool = True,
        store_queries: bool = True,
    ) -> "Recommender":
        """Train on positive ``(query_id, item_id)`` interactions.

        Args:
            queries: ``{id: record}`` or a list of records (dicts with an
                ``"id"`` key, or anything else indexed by position).
            items: Same shapes as ``queries``.
            interactions: Positive pairs. Unknown ids are skipped with a warning.
            val_interactions: Optional held-out pairs; enables per-epoch
                Recall@K / MRR reporting, early stopping and best-epoch restore.
            verbose: Print one line per epoch.
            store_queries: Keep the training queries afterwards (needed for
                ``recommend("<known id>")`` and reverse search). Set False for
                large generated training sets, e.g. from ``sequence_examples``.
        """
        cfg = self.config
        _set_seed(cfg.seed)
        self.queries = _as_records(queries)
        self.items = _as_records(items)
        pairs = self._clean_pairs(interactions, "interactions")
        if len(pairs) < 2:
            raise ValueError("need at least 2 valid interactions to train")
        val_pairs = self._clean_pairs(val_interactions, "val_interactions") if val_interactions else []

        self.seen = {}
        for q, i in pairs:
            self.seen.setdefault(q, set()).add(i)

        self._build_vocab(list(self.queries.values()) + list(self.items.values()))
        self.model = TwoTowerModel(
            vocab_size=len(self.itos),
            embed_dim=cfg.embed_dim,
            hidden_dim=cfg.hidden_dim,
            out_dim=cfg.out_dim,
            temperature=cfg.temperature,
            share_embeddings=cfg.share_embeddings,
        ).to(self.device)

        # Pre-tokenize once.
        q_tok = {q: self._ids(r) for q, r in self.queries.items()}
        i_tok = {i: self._ids(r) for i, r in self.items.items()}
        q_num = {q: n for n, q in enumerate(self.queries)}
        i_num = {i: n for n, i in enumerate(self.items)}

        opt = AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        rng = random.Random(cfg.seed)
        order = list(pairs)
        self.history = []
        best_score, best_state, bad_epochs = -math.inf, None, 0

        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            rng.shuffle(order)
            total, n_batches = 0.0, 0
            for s in range(0, len(order), cfg.batch_size):
                batch = order[s : s + cfg.batch_size]
                if len(batch) < 2:
                    continue
                cq, co = collate([q_tok[q] for q, _ in batch])
                jq, jo = collate([i_tok[i] for _, i in batch])
                logits = self.model(cq.to(self.device), co.to(self.device), jq.to(self.device), jo.to(self.device))
                qids = torch.tensor([q_num[q] for q, _ in batch], device=self.device)
                iids = torch.tensor([i_num[i] for _, i in batch], device=self.device)
                loss = masked_in_batch_softmax_loss(logits, qids, iids)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach())
                n_batches += 1

            rec: dict[str, float] = {"epoch": epoch, "loss": total / max(1, n_batches)}
            if val_pairs:
                self._reindex()
                metrics = self.evaluate(val_pairs, k=cfg.eval_k, exclude_seen=True)
                rec.update(metrics)
                score = metrics[f"recall@{cfg.eval_k}"]
                if score > best_score + 1e-6:
                    best_score, bad_epochs = score, 0
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                else:
                    bad_epochs += 1
            self.history.append(rec)
            if verbose:
                print("  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            if val_pairs and bad_epochs >= cfg.patience:
                if verbose:
                    print(f"early stopping at epoch {epoch} (best recall@{cfg.eval_k}={best_score:.4f})")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        if not store_queries:
            self.queries, self.seen = {}, {}
        self._reindex()
        return self

    def _clean_pairs(self, interactions: Iterable[tuple[Any, Any]] | None, name: str) -> list[tuple[str, str]]:
        out, skipped = [], 0
        for pair in interactions or []:
            q, i = str(pair[0]), str(pair[1])
            if q in self.queries and i in self.items:
                out.append((q, i))
            else:
                skipped += 1
        if skipped:
            print(f"warning: skipped {skipped} {name} referencing unknown ids")
        return out

    # -------------------------------------------------------------- retrieval
    def _resolve(self, query: Record | str, side: str) -> tuple[str | None, Record]:
        store = self.queries if side == "query" else self.items
        if isinstance(query, str) and query in store:
            return query, store[query]
        return None, query

    def recommend(
        self,
        query: Record | str,
        k: int = 10,
        exclude: Iterable[str] = (),
        exclude_seen: bool = True,
        filter_fn: Callable[[str, Record], bool] | None = None,
        explain: bool = False,
    ) -> list[Match]:
        """Top-k items for a query.

        Args:
            query: A known query id, or any new record (free text / dict) --
                new queries need no retraining (that's the point of two towers).
            k: Number of results.
            exclude: Item ids to never return.
            exclude_seen: For known query ids, hide items they already
                interacted with in training.
            filter_fn: Optional business-rule filter ``(item_id, record) -> keep``.
            explain: Attach shared tokens as human-readable ``reasons``.
        """
        qid, record = self._resolve(query, "query")
        q = self._encode([record], "query")
        banned = set(exclude) | self._history_ban(record)
        if exclude_seen and qid is not None:
            banned |= self.seen.get(qid, set())
        return self._search(q[0], self._item_ids, self._item_emb, self.items, k, banned, filter_fn, record if explain else None)

    def recommend_queries(
        self,
        item: Record | str,
        k: int = 10,
        exclude: Iterable[str] = (),
        filter_fn: Callable[[str, Record], bool] | None = None,
        explain: bool = False,
    ) -> list[Match]:
        """Reverse direction: top-k queries for an item (e.g. best candidates for a job)."""
        _, record = self._resolve(item, "item")
        v = self._encode([record], "item")
        ids, matrix = self._query_index()
        return self._search(v[0], ids, matrix, self.queries, k, set(exclude), filter_fn, record if explain else None)

    def similar_items(self, item: Record | str, k: int = 10, explain: bool = False) -> list[Match]:
        """Items most similar to an item, in item-embedding space."""
        iid, record = self._resolve(item, "item")
        v = self._encode([record], "item")
        banned = {iid} if iid is not None else set()
        return self._search(v[0], self._item_ids, self._item_emb, self.items, k, banned, None, record if explain else None)

    def _search(self, vec, ids, matrix, store, k, banned, filter_fn, explain_record) -> list[Match]:
        if not ids or k <= 0:
            return []
        scores = matrix @ vec
        order = torch.argsort(scores, descending=True).tolist()
        out: list[Match] = []
        explain_tokens = set(self._tokens(explain_record)) if explain_record is not None else None
        for n in order:
            rid = ids[n]
            if rid in banned or (filter_fn is not None and not filter_fn(rid, store[rid])):
                continue
            reasons = self._reasons(explain_tokens, store[rid]) if explain_tokens is not None else []
            out.append(Match(rid, float(scores[n]), store[rid], reasons))
            if len(out) >= k:
                break
        return out

    def _reasons(self, tokens: set[str], record: Record, limit: int = 6) -> list[str]:
        """Shared, in-vocabulary unigram tokens, rarest (most informative) first."""
        shared = [t for t in tokens & set(self._tokens(record)) if "_" not in t and "=" not in t and t in self.stoi
                  and t not in _STOPWORDS and not t.isdigit()]
        shared.sort(key=lambda t: -self.stoi[t])  # higher id == rarer token
        return shared[:limit]

    def score(self, query: Record | str, item: Record | str) -> float:
        """Cosine similarity between one query and one item."""
        _, q = self._resolve(query, "query")
        _, i = self._resolve(item, "item")
        return float(self._encode([q], "query")[0] @ self._encode([i], "item")[0])

    # ---------------------------------------------------------- live updates
    def add_items(self, items: Mapping[Any, Record] | Sequence[Any]) -> None:
        """Add or replace items without retraining (cold-start friendly)."""
        self._require_model()
        self.items.update(_as_records(items))
        self._reindex()

    def remove_items(self, ids: Iterable[str]) -> None:
        for i in ids:
            self.items.pop(str(i), None)
        self._reindex()

    def add_queries(self, queries: Mapping[Any, Record] | Sequence[Any]) -> None:
        self._require_model()
        self.queries.update(_as_records(queries))
        self._reindex()

    # ------------------------------------------------------------ evaluation
    def evaluate(
        self,
        interactions: Iterable[tuple[Any, Any]],
        k: int = 10,
        exclude_seen: bool = True,
        queries: Mapping[str, Record] | None = None,
    ) -> dict[str, float]:
        """Ranking metrics over held-out interactions, grouped by query.

        Args:
            interactions: Held-out ``(query_id, item_id)`` positives.
            k: Cut-off for recall / hit rate / NDCG.
            exclude_seen: Hide each query's *training* positives (and, with
                ``history_field`` set, its history items) from the ranking.
            queries: Records for query ids not stored in the model (e.g.
                held-out users). Falls back to the model's own queries.

        Returns ``recall@k``, ``hit_rate@k``, ``ndcg@k`` and ``mrr``.
        """
        store = dict(self.queries)
        if queries:
            store.update({str(q): r for q, r in queries.items()})
        relevant: dict[str, set[str]] = {}
        for q, i in interactions:
            q, i = str(q), str(i)
            if q in store and i in self.items:
                relevant.setdefault(q, set()).add(i)
        if not relevant:
            return {f"recall@{k}": 0.0, f"hit_rate@{k}": 0.0, f"ndcg@{k}": 0.0, "mrr": 0.0}

        qids = list(relevant)
        col = {iid: n for n, iid in enumerate(self._item_ids)}
        recall = hit = ndcg = mrr = 0.0
        for s0 in range(0, len(qids), 512):
            chunk = qids[s0 : s0 + 512]
            scores = self._encode([store[q] for q in chunk], "query") @ self._item_emb.T
            for row, q in enumerate(chunk):
                rel = relevant[q]
                s = scores[row]
                if exclude_seen:
                    hide = (self.seen.get(q, set()) | self._history_ban(store[q])) - rel
                    idx = [col[i] for i in hide if i in col]
                    if idx:
                        s[idx] = -math.inf
                rel_idx = torch.tensor([col[i] for i in rel])
                # rank of each relevant item = number of items scoring strictly higher
                ranks = (s[None, :] > s[rel_idx][:, None]).sum(dim=1).sort().values.tolist()
                hits = [r for r in ranks if r < k]
                recall += len(hits) / len(rel)
                hit += 1.0 if hits else 0.0
                ndcg += sum(1 / math.log2(r + 2) for r in hits) / sum(
                    1 / math.log2(n + 2) for n in range(min(k, len(rel)))
                )
                mrr += 1.0 / (ranks[0] + 1)
        n = len(qids)
        return {f"recall@{k}": recall / n, f"hit_rate@{k}": hit / n, f"ndcg@{k}": ndcg / n, "mrr": mrr / n}

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        """Save to a directory (``model.pt`` + human-readable ``meta.json``)."""
        model = self._require_model()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path / "model.pt")
        meta = {
            "format_version": FORMAT_VERSION,
            "config": asdict(self.config),
            "vocab": self.itos,
            "queries": self.queries,
            "items": self.items,
            "seen": {q: sorted(v) for q, v in self.seen.items()},
            "history": self.history,
        }
        (path / "meta.json").write_text(json.dumps(meta))
        return path

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device | None = None) -> "Recommender":
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        rec = cls(RecommenderConfig.from_dict(meta["config"]), device=device)
        rec.itos = meta["vocab"]
        rec.stoi = {t: i for i, t in enumerate(rec.itos)}
        rec.queries = meta["queries"]
        rec.items = meta["items"]
        rec.seen = {q: set(v) for q, v in meta.get("seen", {}).items()}
        rec.history = meta.get("history", [])
        cfg = rec.config
        rec.model = TwoTowerModel(
            len(rec.itos), cfg.embed_dim, cfg.hidden_dim, cfg.out_dim, cfg.temperature, cfg.share_embeddings
        )
        rec.model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        rec.model.to(rec.device).eval()
        rec._reindex()
        return rec

    def export_web(
        self,
        path: str | Path,
        items: Sequence[str] | None = None,
        examples: Mapping[str, Record] | None = None,
        meta: Mapping[str, Any] | None = None,
        query_builder: Mapping[str, Any] | None = None,
        quantize: bool = True,
        max_queries: int = 50,
    ) -> Path:
        """Export a compact JSON bundle the browser demo (``web/``) can run.

        The bundle holds the vocabulary, the *query tower* weights and
        precomputed item embeddings: enough to embed brand-new queries in the
        browser and rank items with no server.

        Args:
            path: Output ``.json`` path.
            items: Subset of item ids to ship (default: all), e.g. the most
                popular few thousand of a large catalog.
            examples: Example queries to offer in the UI (default: the first
                ``max_queries`` stored queries).
            meta: Free-form metadata (titles, metrics...) passed to the page.
            query_builder: How the page builds queries, e.g.
                ``{"type": "history", "fields": [...], "max_len": 50}``. For
                history builders the vocabulary is pruned to the tokens the
                shipped items can produce, which keeps bundles small.
            quantize: Store big matrices as int8 with per-row scales (~4x
                smaller, ranking essentially unchanged). Small weights stay float32.
        """
        from .history import history_record

        model = self._require_model()
        tower = model.candidate_tower
        item_ids = [str(i) for i in items] if items is not None else list(self._item_ids)
        col = {iid: n for n, iid in enumerate(self._item_ids)}
        item_emb = self._item_emb[[col[i] for i in item_ids]]
        if examples is None:
            examples = {q: self.queries[q] for q in list(self.queries)[:max_queries]}

        keep = list(range(len(self.itos)))
        qb = dict(query_builder or {})
        if qb.get("type") == "history":
            fields_ = qb.get("fields", [])
            hf = qb.get("history_field", self.config.history_field or "liked_ids")
            wanted: set[str] = set()
            for i in item_ids:
                wanted.update(self._tokens(history_record([i], self.items, fields_, 1, hf)))
            for r in examples.values():
                wanted.update(self._tokens(r))
            keep = [0, 1] + [n for n, t in enumerate(self.itos) if n > 1 and t in wanted]
        vocab = [self.itos[n] for n in keep]
        emb = tower.embedding.weight.detach().cpu()[keep]

        def enc(t: torch.Tensor, q: bool) -> dict[str, Any]:
            a = t.detach().cpu().float().numpy()
            if q and a.ndim == 2:
                scale = np.abs(a).max(axis=1) / 127.0
                scale[scale == 0] = 1.0
                qa = np.clip(np.round(a / scale[:, None]), -127, 127).astype(np.int8)
                return {"dtype": "i8", "shape": list(a.shape), "scale": [float(f"{x:.6g}") for x in scale],
                        "b64": base64.b64encode(qa.tobytes()).decode()}
            return {"dtype": "f32", "shape": list(a.shape), "b64": base64.b64encode(a.astype("<f4").tobytes()).decode()}

        bundle = {
            "format_version": 2,
            "meta": dict(meta or {}),
            "query_builder": qb or {"type": "record"},
            "history_field": self.config.history_field,
            "bigrams": self.config.bigrams,
            "vocab": vocab,
            "embedding": enc(emb, quantize),
            "w1": enc(tower.mlp[0].weight, False), "b1": enc(tower.mlp[0].bias, False),
            "w2": enc(tower.mlp[2].weight, False), "b2": enc(tower.mlp[2].bias, False),
            "items": [{"id": i, "record": self.items[i]} for i in item_ids],
            "item_embeddings": enc(item_emb, quantize),
            "examples": [{"id": q, "record": r} for q, r in examples.items()],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(bundle, separators=(",", ":")))
        return path
