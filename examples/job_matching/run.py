"""End-to-end practical example: recommend jobs to candidates (and vice versa).

Steps:
  1. load jobs / candidates / applications from CSV
  2. hold out 20% of *candidates* entirely (simulates brand-new sign-ups)
  3. train a two-tower Recommender
  4. compare against random, popularity and TF-IDF keyword baselines
  5. show free-text search, reverse search, explanations, cold-start jobs
  6. save the model and export the browser-demo bundle

Run from the repo root::

    python examples/job_matching/make_data.py   # only if data/ is missing
    python examples/job_matching/run.py
"""

from __future__ import annotations

import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # run without installing

from two_tower import Recommender, RecommenderConfig, featurize, load_interactions, load_records  # noqa: E402
from two_tower.features import record_to_text  # noqa: E402

DATA = HERE / "data"
K = 10


def split_by_candidate(pairs, frac=0.2, seed=0):
    cands = sorted({q for q, _ in pairs})
    random.Random(seed).shuffle(cands)
    test = set(cands[: int(len(cands) * frac)])
    return [p for p in pairs if p[0] not in test], [p for p in pairs if p[0] in test]


def ranking_metrics(score_fn, test_pairs, item_ids):
    rel: dict[str, set[str]] = {}
    for q, i in test_pairs:
        rel.setdefault(q, set()).add(i)
    recall = ndcg = mrr = 0.0
    for q, r in rel.items():
        s = score_fn(q)
        ranked = [item_ids[n] for n in np.argsort(-s, kind="stable")]
        hits = [n for n, i in enumerate(ranked[:K]) if i in r]
        recall += len(hits) / len(r)
        ndcg += sum(1 / math.log2(n + 2) for n in hits) / sum(1 / math.log2(n + 2) for n in range(min(K, len(r))))
        first = next(n for n, i in enumerate(ranked) if i in r)
        mrr += 1 / (first + 1)
    n = len(rel)
    return {f"recall@{K}": recall / n, f"ndcg@{K}": ndcg / n, "mrr": mrr / n}


def tfidf_scorer(queries, items):
    """Classic keyword baseline: TF-IDF cosine over the same tokens the model sees."""
    item_ids = list(items)
    docs = [Counter(featurize(items[i])) for i in item_ids]
    df = Counter(t for d in docs for t in d)
    idf = {t: math.log((1 + len(docs)) / (1 + c)) + 1 for t, c in df.items()}

    def vec(counter):
        v = {t: c * idf.get(t, 0.0) for t, c in counter.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    item_vecs = [vec(d) for d in docs]

    def score(q):
        qv = vec(Counter(featurize(queries[q])))
        return np.array([sum(w * iv.get(t, 0.0) for t, w in qv.items()) for iv in item_vecs])

    return score


def main() -> None:
    if not (DATA / "applications.csv").exists():
        from make_data import make  # type: ignore

        make(2000, 500, 7, DATA)

    jobs = load_records(DATA / "jobs.csv")
    cands = load_records(DATA / "candidates.csv")
    apps = load_interactions(DATA / "applications.csv")
    train_pairs, test_pairs = split_by_candidate(apps)
    print(f"{len(cands)} candidates, {len(jobs)} jobs, {len(apps)} applications")
    print(f"train: {len(train_pairs)} pairs | test: {len({q for q, _ in test_pairs})} unseen candidates\n")

    # Validation = a slice of the training candidates (test stays untouched).
    fit_pairs, val_pairs = split_by_candidate(train_pairs, frac=0.1, seed=1)
    rec = Recommender(RecommenderConfig(epochs=40, patience=6), device="cpu")
    rec.fit(cands, jobs, fit_pairs, val_interactions=val_pairs, verbose=True)

    # ---- offline evaluation vs. baselines ----------------------------------
    item_ids = rec._item_ids
    rng = np.random.default_rng(0)
    pop = Counter(i for _, i in train_pairs)
    pop_vec = np.array([pop.get(i, 0) for i in item_ids], dtype=float)
    test_q = sorted({q for q, _ in test_pairs})
    emb = dict(zip(test_q, rec.encode_queries([cands[q] for q in test_q])))
    item_emb = rec._item_emb.numpy()

    rows = {
        "random": ranking_metrics(lambda q: rng.random(len(item_ids)), test_pairs, item_ids),
        "popularity": ranking_metrics(lambda q: pop_vec, test_pairs, item_ids),
        "tf-idf keywords": ranking_metrics(tfidf_scorer(cands, jobs), test_pairs, item_ids),
        "two-tower": ranking_metrics(lambda q: item_emb @ emb[q], test_pairs, item_ids),
    }
    print(f"\nHeld-out candidates (never seen in training), k={K}:")
    print(f"  {'method':<18}" + "".join(f"{m:>11}" for m in next(iter(rows.values()))))
    for name, m in rows.items():
        print(f"  {name:<18}" + "".join(f"{v:>11.3f}" for v in m.values()))

    # ---- what it looks like in practice ------------------------------------
    query = {"headline": "Site Reliability Engineer", "seniority": "senior", "location": "Berlin",
             "open_to_remote": "yes", "skills": ["golang", "k8s", "iac", "prometheus"],
             "summary": "7 years running golang services on k8s"}
    print(f"\nNew candidate profile (not in training data): {record_to_text(query)}")
    for m in rec.recommend(query, k=5, explain=True):
        print(f"  {m.score:.3f}  {record_to_text(m.record)[:110]}  <- {', '.join(m.reasons)}")

    job_id = item_ids[0]
    print(f"\nBest candidates for {job_id}: {record_to_text(jobs[job_id])[:100]}")
    for m in rec.recommend_queries(job_id, k=3, explain=True):
        print(f"  {m.score:.3f}  [{m.id}] {record_to_text(m.record)[:100]}")

    new_job = {"title": "Senior Site Reliability Engineer", "company": "NewCo", "location": "Remote",
               "seniority": "senior", "skills": ["kubernetes", "go", "terraform", "prometheus"],
               "description": "Brand-new posting, zero applications so far."}
    rec.add_items({"NEW-1": new_job})
    rank = [m.id for m in rec.recommend(query, k=len(rec.items))].index("NEW-1") + 1
    print(f"\nCold start: a brand-new job (no applications yet) ranks #{rank} of {len(rec.items)} "
          f"(top {100 * rank / len(rec.items):.0f}%) for that candidate -- no retraining needed")

    text = "senior python ml engineer, pytorch and llms"
    print(f"\nPlain free-text search: {text!r}")
    for m in rec.recommend(text, k=3, explain=True):
        print(f"  {m.score:.3f}  {record_to_text(m.record)[:100]}  <- {', '.join(m.reasons)}")
    rec.remove_items(["NEW-1"])

    out = rec.save(HERE / "model")
    meta = {"k": K, "n_items": len(jobs), "n_queries": len(cands), "n_interactions": len(apps),
            "n_test_queries": len(test_q), "baselines": {n: {k: round(v, 4) for k, v in m.items()} for n, m in rows.items()}}
    web = rec.export_web(HERE.parents[1] / "web" / "model.json", max_queries=60, meta=meta)
    print(f"\nSaved model -> {out}\nExported browser demo bundle -> {web} ({web.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
