"""Next-movie recommendations from REAL tweets, evaluated on the FUTURE.

Dataset: MovieTweetings (https://github.com/sidooms/MovieTweetings), IMDb
ratings people tweeted, 2013-2021. Downloaded on first run (~30 MB, not committed).

This is a *temporal* evaluation, the honest way to test a recommender:

* pick a cutoff time T (default: the 90th percentile of rating times);
* train ONLY on ratings before T: nothing from the future leaks in;
* for users active on both sides of T, give the model their pre-T history and
  ask it to rank the movies they actually loved (7+/10) in the 90 days after T.

Training uses ordered history: for each user, the query is the movies they
loved *before* a point in time and the target is the next one they loved,
so the model learns "what comes next", not just "what is similar".

Run from the repo root::

    python examples/movies/run.py              # ~1-3 min on a laptop CPU
"""

from __future__ import annotations

import argparse
import html
import re
import sys
import time
import urllib.request

import numpy as np
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from two_tower import Recommender, RecommenderConfig  # noqa: E402
from two_tower.benchmark import ItemKNN, TfidfScorer, compare, format_table, popularity_scorer, random_scorer  # noqa: E402
from two_tower.history import history_record, sequence_examples  # noqa: E402

DATA = HERE / "data"
BASE = "https://raw.githubusercontent.com/sidooms/MovieTweetings/master/latest/"
FIELDS = ["genres", "decade"]
K = 10
DAY = 86400


def download() -> None:
    DATA.mkdir(exist_ok=True)
    for f in ("movies.dat", "ratings.dat"):
        if not (DATA / f).exists():
            print(f"downloading {f} ...")
            urllib.request.urlretrieve(BASE + f, DATA / f)


def load_movies() -> dict[str, dict]:
    movies = {}
    for line in open(DATA / "movies.dat", encoding="utf-8"):
        mid, raw_title, genres = (line.rstrip("\n").split("::") + ["", ""])[:3]
        title = html.unescape(raw_title.replace("&x27;", "'").replace("&x26;", "&"))
        m = re.match(r"^(.*) \((\d{4})\)$", title)
        name, year = (m.group(1), int(m.group(2))) if m else (title, None)
        movies[mid] = {
            "movie_id": mid,
            "title": name,
            "genres": [g for g in genres.split("|") if g],
            "decade": f"{year // 10 * 10}s" if year else "",
            "_year": year,
            "_imdb": f"https://www.imdb.com/title/tt{mid}/",
        }
    return movies


def load_positive_events(min_rating: int) -> list[tuple[int, str, str]]:
    events = []
    for line in open(DATA / "ratings.dat", encoding="utf-8"):
        user, movie, rating, ts = line.rstrip("\n").split("::")
        if int(rating) >= min_rating:
            events.append((int(ts), user, movie))
    events.sort()
    return events


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff-quantile", type=float, default=0.9)
    ap.add_argument("--test-days", type=int, default=90)
    ap.add_argument("--min-item-count", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--web-items", type=int, default=3000)
    args = ap.parse_args()

    t0 = time.time()
    download()
    movies = load_movies()
    events = load_positive_events(7)
    cutoff = events[int(len(events) * args.cutoff_quantile)][0]
    horizon = cutoff + args.test_days * DAY
    past = [e for e in events if e[0] < cutoff]
    future = [e for e in events if cutoff <= e[0] < horizon]
    fmt = lambda ts: datetime.fromtimestamp(ts, timezone.utc).date().isoformat()  # noqa: E731
    print(f"{len(events)} 7+/10 ratings; train on {fmt(events[0][0])}..{fmt(cutoff)} ({len(past)}), "
          f"test on {fmt(cutoff)}..{fmt(horizon)} ({len(future)})")

    # Catalog = movies loved at least N times BEFORE the cutoff (a real system can't know the future).
    counts = Counter(m for _, _, m in past)
    catalog = {m: movies[m] for m, c in counts.items() if c >= args.min_item_count and m in movies}
    seqs: dict[str, list[str]] = defaultdict(list)
    for _, u, m in past:
        if m in catalog:
            seqs[u].append(m)

    # Test: users with >= 2 pre-cutoff favourites who loved catalog movies after it.
    relevant: dict[str, set[str]] = defaultdict(set)
    for _, u, m in future:
        if m in catalog and len(seqs.get(u, ())) >= 2 and m not in seqs[u]:
            relevant[u].add(m)
    test_q = {u: history_record(seqs[u], catalog, FIELDS, max_len=50) for u in relevant}
    test_hist = {u: seqs[u] for u in relevant}

    # Validation is ALSO temporal and stays in the past: hold out the 14 days
    # before the cutoff for up to 1,500 users, and never train on that window.
    val_start = cutoff - 14 * DAY
    before_val: dict[str, list[str]] = defaultdict(list)
    in_val: dict[str, list[str]] = defaultdict(list)
    for t, u, m in past:
        if m in catalog:
            (in_val if t >= val_start else before_val)[u].append(m)
    train_seqs = dict(seqs)
    val_q, val_pairs = {}, []
    for u, ms in in_val.items():
        hist = before_val.get(u, [])
        targets = set(ms) - set(hist)
        if len(hist) >= 2 and targets and len(val_q) < 1500:
            train_seqs[u] = hist
            val_q[f"val:{u}"] = history_record(hist, catalog, FIELDS, max_len=50)
            val_pairs += [(f"val:{u}", m) for m in targets]

    train_q, train_pairs = sequence_examples(train_seqs, catalog, FIELDS, max_len=50, min_history=1,
                                             per_user=6, ordered=True, seed=0)
    print(f"{len(catalog)} movies in catalog | train: {len(train_pairs)} next-movie examples | "
          f"val: {len(val_q)} users | test: {len(test_q)} users (loaded in {time.time() - t0:.0f}s)")

    cfg = RecommenderConfig(epochs=args.epochs, batch_size=512, lr=2e-3, patience=2, min_freq=2,
                            history_field="liked_ids", eval_k=K)
    rec = Recommender(cfg, device="cpu").fit({**train_q, **val_q}, catalog, train_pairs, val_pairs,
                                             store_queries=False)

    item_ids = rec._item_ids
    col = {m: n for n, m in enumerate(item_ids)}
    recent = [("", m) for t, _, m in past if t >= cutoff - 30 * DAY]

    def trend(at: int) -> np.ndarray:
        """log(1 + loves in the 30 days before `at`), scaled to [0, 1]. Uses only the past."""
        v = np.zeros(len(item_ids), dtype=np.float32)
        for t, _, m in past:
            if at - 30 * DAY <= t < at and m in col:
                v[col[m]] += 1
        v = np.log1p(v)
        return v / (v.max() or 1.0)

    def tower(queries):
        return lambda qids: (rec._encode([queries[q] for q in qids], "query") @ rec._item_emb.T).numpy()

    # Tune the blend weight on the (past-only) validation window, then freeze it.
    val_rel: dict[str, set[str]] = defaultdict(set)
    for q, m in val_pairs:
        val_rel[q].add(m)
    val_ex = {q: set(r[cfg.history_field]) for q, r in val_q.items()}
    trend_val, trend_test = trend(val_start), trend(cutoff)
    best_w, best = 0.0, -1.0
    for w in (0.0, 0.3, 1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 30.0):
        base = tower(val_q)
        score = compare({"x": lambda qids, b=base, w=w: b(qids) + w * trend_val}, val_rel, item_ids, K, val_ex)["x"][f"recall@{K}"]
        print(f"  blend w={w:<4} val recall@{K}={score:.3f}")
        if score > best:
            best_w, best = w, score
    print(f"chosen trend weight w={best_w} (validation only)")
    two_tower = tower(test_q)
    scorers = {
        "random": random_scorer(len(item_ids)),
        "popularity (all time)": popularity_scorer(train_pairs, item_ids),
        "popularity (last 30d)": popularity_scorer(recent, item_ids),
        "tf-idf (genres)": TfidfScorer(catalog, item_ids, test_q),
        "item-kNN": ItemKNN(seqs.values(), item_ids, test_hist),
        "two-tower": two_tower,
        f"two-tower + trend (w={best_w})": lambda qids: two_tower(qids) + best_w * trend_test,
    }
    rows = compare(scorers, relevant, item_ids, K, {u: set(h) for u, h in test_hist.items()})
    print(f"\n{len(relevant)} users: rank the movies they loved in the {args.test_days} days AFTER the "
          f"cutoff, among {len(item_ids)} movies, from pre-cutoff history only:")
    print(format_table(rows, highlight=f"two-tower + trend (w={best_w})"))

    by_title = {}
    for i, m in catalog.items():
        by_title.setdefault(m["title"].lower(), i)
    tastes = {
        "Marvel marathon": ["Iron Man", "The Avengers", "Guardians of the Galaxy", "Captain America: The Winter Soldier"],
        "Mind-benders": ["Inception", "Interstellar", "The Prestige", "Shutter Island"],
        "Feel-good comedy": ["The Grand Budapest Hotel", "Little Miss Sunshine", "Superbad", "The Intouchables"],
        "Horror nights": ["The Conjuring", "Insidious", "Sinister", "It Follows"],
    }
    examples = {}
    for name, titles in tastes.items():
        ids = [by_title[t.lower()] for t in titles if t.lower() in by_title]
        if not ids:
            continue
        examples[name] = history_record(ids, catalog, FIELDS)
        print(f"\nLoved {', '.join(catalog[i]['title'] for i in ids)}  ->")
        for m in rec.recommend(examples[name], k=5):
            print(f"  {m.score:.3f}  {m.record['title']} ({m.record['_year']})  {', '.join(m.record['genres'])}")

    meta = {"domain": "movies", "k": K, "n_items": len(item_ids), "n_test_queries": len(relevant),
            "dataset": "MovieTweetings", "cutoff": fmt(cutoff), "test_days": args.test_days, "trend_weight": best_w,
            "baselines": {n: {c: round(v, 4) for c, v in m.items()} for n, m in rows.items()}}
    web_items = sorted(catalog, key=lambda i: -counts[i])[: args.web_items]
    out = rec.export_web(ROOT / "web" / "movies.json", items=web_items, examples=examples, meta=meta,
                         query_builder={"type": "history", "fields": FIELDS, "max_len": 50, "history_field": "liked_ids"})
    rec.save(HERE / "model")
    # The agent's movie tool re-applies the same tuned blend at serving time.
    import json
    (HERE / "model" / "trend.json").write_text(json.dumps(
        {"weight": best_w, "as_of": fmt(cutoff), "trend": {m: round(float(trend_test[col[m]]), 4) for m in item_ids}}))
    print(f"\nexported {out} ({out.stat().st_size / 1e6:.1f} MB); total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
