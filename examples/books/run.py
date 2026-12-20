"""Book recommendations from REAL Goodreads data (goodbooks-10k).

Dataset: https://github.com/zygmuntz/goodbooks-10k (10,000 books, ~6M ratings
from ~53k users; CC BY-SA 4.0). Downloaded on first run into ``data/``
(~90 MB, not committed).

Setup:
* item  = a book: title, authors, top user tags (genres), decade, plus a
  ``book_id`` token so every book gets its own learned embedding;
* query = a reader, represented by the books they rated 4-5 stars
  (``liked_ids``) plus the authors and tags of those books;
* positives = 4-5 star ratings.

Evaluation: 2,000 readers are held out entirely. For each one we hide 20% of
the books they loved, give the model the other 80%, and ask it to find the
hidden ones among all 10,000 books (already-read books excluded).

Run from the repo root::

    python examples/books/run.py            # ~2-4 min on a laptop CPU
    python examples/books/run.py --users 8000 --epochs 6   # quicker
"""

from __future__ import annotations

import argparse
import csv
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from two_tower import Recommender, RecommenderConfig  # noqa: E402
from two_tower.benchmark import ItemKNN, TfidfScorer, compare, format_table, popularity_scorer, random_scorer  # noqa: E402
from two_tower.history import history_record, sequence_examples  # noqa: E402

DATA = HERE / "data"
BASE = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/"
FILES = ["books.csv", "ratings.csv", "book_tags.csv", "tags.csv"]
FIELDS = ["authors", "tags"]  # item content aggregated into a reader's query
K = 10

# User tags that describe the reader, not the book.
_JUNK = re.compile(r"\d|read|own|favo|book|kindle|library|audio|wish|shelf|default|buy|borrow|ebook|tbr|have|series|novels?$|^fiction$|^my-|^i-|^to-|abandon|dnf|finish|e-?reader|nook|maybe|^re-|^stars?")


def download() -> None:
    DATA.mkdir(exist_ok=True)
    for f in FILES:
        if not (DATA / f).exists():
            print(f"downloading {f} ...")
            urllib.request.urlretrieve(BASE + f, DATA / f)


def load_books(n_tags: int = 6) -> dict[str, dict]:
    tags = {r["tag_id"]: r["tag_name"] for r in csv.DictReader(open(DATA / "tags.csv", encoding="utf-8"))}
    by_gr: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for r in csv.DictReader(open(DATA / "book_tags.csv", encoding="utf-8")):
        name = tags.get(r["tag_id"], "")
        if name and not _JUNK.search(name) and len(name) > 2:
            by_gr[r["goodreads_book_id"]].append((int(r["count"]), name))
    books = {}
    for r in csv.DictReader(open(DATA / "books.csv", encoding="utf-8")):
        top = [t for _, t in sorted(by_gr[r["goodreads_book_id"]], reverse=True)[:n_tags]]
        year = r["original_publication_year"]
        decade = f"{int(float(year)) // 10 * 10}s" if year else ""
        title = (r["original_title"] or r["title"]).strip() or r["title"]
        books[r["book_id"]] = {
            "book_id": r["book_id"],
            "title": title,
            "authors": [a.strip() for a in r["authors"].split(",")][:3],
            "tags": top,
            "decade": decade,
            "_rating": float(r["average_rating"]),
            "_count": int(r["ratings_count"]),
            "_series": r["title"],
        }
    return books


def load_likes() -> dict[str, list[str]]:
    likes: dict[str, list[str]] = defaultdict(list)
    for r in csv.DictReader(open(DATA / "ratings.csv", encoding="utf-8")):
        if int(r["rating"]) >= 4:
            likes[r["user_id"]].append(r["book_id"])
    return likes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=20000, help="training readers to sample")
    ap.add_argument("--test-users", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--web-items", type=int, default=3000, help="books shipped to the browser demo")
    args = ap.parse_args()

    t0 = time.time()
    download()
    books = load_books()
    likes = load_likes()
    rng = random.Random(0)
    users = sorted(u for u, s in likes.items() if len(s) >= 5)
    rng.shuffle(users)
    test_users = users[: args.test_users]
    val_users = users[args.test_users : args.test_users + 500]
    train_users = users[args.test_users + 500 : args.test_users + 500 + args.users]
    print(f"{len(books)} books, {len(likes)} readers, {sum(map(len, likes.values()))} 4-5 star ratings "
          f"(loaded in {time.time() - t0:.0f}s)")

    def holdout(us, seed):
        r = random.Random(seed)
        queries, relevant, history = {}, {}, {}
        for u in us:
            s = list(likes[u])
            r.shuffle(s)
            cut = max(1, len(s) // 5)
            hidden, known = s[:cut], s[cut:]
            queries[u] = history_record(known, books, FIELDS, max_len=50)
            history[u] = known
            relevant[u] = set(hidden)
        return queries, relevant, history

    test_q, test_rel, test_hist = holdout(test_users, 1)
    val_q, val_rel, _ = holdout(val_users, 2)
    train_q, train_pairs = sequence_examples({u: likes[u] for u in train_users}, books, FIELDS,
                                             max_len=50, per_user=8, ordered=False, seed=0)
    val_pairs = [(u, i) for u, rel in val_rel.items() for i in rel]
    print(f"train: {len(train_pairs)} (history -> hidden book) examples from {len(train_users)} readers")

    cfg = RecommenderConfig(epochs=args.epochs, batch_size=512, lr=2e-3, patience=3, min_freq=2,
                            history_field="liked_ids", eval_k=K)
    rec = Recommender(cfg, device="cpu").fit({**train_q, **val_q}, books, train_pairs, val_pairs, store_queries=False)

    # ---- held-out comparison ------------------------------------------------
    item_ids = rec._item_ids
    tt_queries = test_q
    two_tower = lambda qids: (rec._encode([tt_queries[q] for q in qids], "query") @ rec._item_emb.T).numpy()  # noqa: E731
    train_hist = [likes[u] for u in train_users]
    scorers = {
        "random": random_scorer(len(item_ids)),
        "popularity": popularity_scorer(train_pairs, item_ids),
        "tf-idf (tags/authors)": TfidfScorer(books, item_ids, test_q),
        "item-kNN": ItemKNN(train_hist, item_ids, test_hist),
        "two-tower": two_tower,
    }
    exclude = {u: set(h) for u, h in test_hist.items()}
    rows = compare(scorers, test_rel, item_ids, K, exclude)
    print(f"\n{len(test_users)} held-out readers, find their hidden 20% among {len(item_ids)} books:")
    print(format_table(rows))

    # ---- show it -------------------------------------------------------------
    title_to_id = {b["title"]: i for i, b in books.items()}
    tastes = {
        "Fantasy epics": ["The Fellowship of the Ring", "A Game of Thrones", "The Name of the Wind", "Mistborn: The Final Empire"],
        "Classic literature": ["Pride and Prejudice", "Jane Eyre", "Wuthering Heights", "Great Expectations"],
        "Thrillers": ["Gone Girl", "The Girl with the Dragon Tattoo", "The Da Vinci Code", "The Silent Patient"],
        "Popular science": ["A Brief History of Time", "Sapiens: A Brief History of Humankind", "The Selfish Gene", "Cosmos"],
    }
    examples = {}
    for name, titles in tastes.items():
        ids = [title_to_id[t] for t in titles if t in title_to_id]
        examples[name] = history_record(ids, books, FIELDS)
        print(f"\nReaders who loved {', '.join(books[i]['title'] for i in ids)}:")
        for m in rec.recommend(examples[name], k=5):
            print(f"  {m.score:.3f}  {m.record['title']}  by {', '.join(m.record['authors'][:2])}")

    meta = {"domain": "books", "k": K, "n_items": len(item_ids), "n_test_queries": len(test_users),
            "dataset": "goodbooks-10k (Goodreads)", "baselines": {n: {c: round(v, 4) for c, v in m.items()} for n, m in rows.items()}}
    web_items = sorted(books, key=lambda i: -books[i]["_count"])[: args.web_items]
    out = rec.export_web(ROOT / "web" / "books.json", items=web_items, examples=examples, meta=meta,
                         query_builder={"type": "history", "fields": FIELDS, "max_len": 50, "history_field": "liked_ids"})
    rec.save(HERE / "model")
    print(f"\nexported {out} ({out.stat().st_size / 1e6:.1f} MB); total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
