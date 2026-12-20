# two-tower-recommender

A practical **two-tower (dual-encoder) recommender** in PyTorch. Give it two
kinds of things that get matched, plus a log of which ones matched, and it
learns to rank one against the other. Ranking is fast and works for
**brand-new** queries and items without retraining.

Typical pairs it handles:

- candidates and jobs
- users and products
- questions and answers
- buyers and listings

**Live demo:** an interactive job matcher that runs the trained model in your
browser ([`web/`](web/)). It is served from GitHub Pages once this repo is on
`main` with Pages enabled (see [Deploy](#deploy)).

```
pip install -e ".[serve]"
two-tower fit --queries candidates.csv --items jobs.csv --interactions applications.csv --out models/jobs
two-tower recommend --model models/jobs --query "staff data engineer, spark, remote"
two-tower serve --model models/jobs        # REST API + docs at http://localhost:8000/docs
```

---

## What you need

You need three files, in CSV, JSON or JSONL:

| File | Required columns | Example |
|---|---|---|
| **queries**: the side you search *from* | `id` + any feature columns | `C0001, "Data Engineer", senior, "spark;airflow;dbt", "4 years building pipelines"` |
| **items**: the side you search *over* | `id` + any feature columns | `J0042, "Staff Data Engineer", Remote, "spark;kafka;aws"` |
| **interactions**: positive matches (applied, hired, clicked, bought) | `query_id, item_id` | `C0001, J0042` |

- Features can be free text, categories or tag lists. In CSV, write a tag list
  with semicolons: `python;sql;docker`.
- Columns are featurized automatically: words, word pairs and `field=value`
  tags.
- You don't need labels for non-matches. Other items in the same training
  batch act as negatives (in-batch negatives).

## Python API

```python
from two_tower import Recommender, RecommenderConfig, load_records, load_interactions

jobs  = load_records("jobs.csv")              # {id: {field: value}}; dicts or plain strings both work
cands = load_records("candidates.csv")
apps  = load_interactions("applications.csv") # [(query_id, item_id), ...]

rec = Recommender(RecommenderConfig(epochs=30)).fit(cands, jobs, apps, val_interactions=None)

rec.recommend("C0001", k=10)                                     # known query (hides jobs they already applied to)
rec.recommend({"headline": "SRE", "skills": ["k8s", "go"]}, k=5)  # brand-new profile, no retraining
rec.recommend("python ml engineer", k=5, explain=True)           # free text; m.reasons lists shared words
rec.recommend("C0001", filter_fn=lambda id, job: job["location"] == "Remote")  # business rules
rec.recommend_queries("J0042", k=20)   # reverse direction: best candidates for a job
rec.similar_items("J0042", k=5)        # more-like-this
rec.add_items({"J9999": {...}})        # cold start: new posting is searchable immediately
rec.remove_items(["J0001"])
rec.evaluate(held_out_pairs, k=10)     # recall@k, hit_rate@k, ndcg@k, mrr
rec.save("models/jobs"); rec = Recommender.load("models/jobs")
rec.encode_items([...])                # raw embeddings, e.g. for FAISS, pgvector or Pinecone
```

`RecommenderConfig` exposes:

- `embed_dim`, `hidden_dim`, `out_dim`
- `temperature`
- `share_embeddings`
- `epochs`, `batch_size`, `lr`, `weight_decay`
- `min_freq`, `bigrams`
- `patience` (early stopping when you pass `val_interactions`)

The defaults were tuned on the example below. Training runs on CPU, CUDA or
Apple MPS.

---

## Practical example: job matching

[`examples/job_matching/`](examples/job_matching/) uses a realistic-looking
job board with:

- 500 postings
- 2,000 candidates
- 7,000 applications

The companies and people are fictional. The applications come from a hidden
preference model that weighs role fit, skill overlap, seniority, location and
remote preference, plus noise. Candidates often write skills as slang ("k8s",
"golang", "ML") where the postings use canonical names.

```bash
python examples/job_matching/run.py   # about 10 s on a laptop CPU
```

The script trains, evaluates, runs a few searches, saves the model and exports
the browser demo. To measure generalisation, 20% of the candidates are held out
of training entirely and ranked against all 500 jobs:

| Method | Recall@10 | NDCG@10 | MRR |
|---|---:|---:|---:|
| Random | 0.021 | 0.014 | 0.037 |
| Popularity | 0.075 | 0.052 | 0.101 |
| TF-IDF keyword match | 0.418 | 0.330 | 0.459 |
| **Two-tower** | **0.546** | **0.431** | **0.543** |

It also shows:

- **Search from a new profile or plain text.**
  `"senior python ml engineer, pytorch and llms"` returns Senior AI Engineer,
  AI Engineer and Applied Scientist roles.
- **Reverse search:** the best candidates for a given job.
- **Cold start:** a newly added job with zero applications ranks in the top 4%
  for a matching candidate, with no retraining.

To try it on a bigger dataset, run
`python examples/job_matching/make_data.py --candidates 20000 --jobs 5000`.

---

## A Claude agent over the recommenders, run on Temporal

`two_tower/agent/` wraps the trained models as tools for a Claude agent and runs it as a
[Temporal](https://temporal.io) workflow. Each Claude call and each tool call is a durable
activity: if the worker crashes mid-conversation, the chat resumes where it left off, and
failed API calls retry with backoff.

| Tool | Backed by |
|---|---|
| `search_jobs`, `find_candidates_for_job` | `examples/job_matching` model |
| `recommend_movies` (fuzzy title match + trending blend) | `examples/movies` model |
| `recommend_books` | `examples/books` model, if trained |
| `search_help_center` (TF-IDF + two-tower hybrid) | `examples/helpdesk` model |

```bash
pip install -e ".[agent]"
python examples/job_matching/run.py && python examples/helpdesk/run.py   # train models you want as tools
ant auth login   # or set ANTHROPIC_API_KEY
python -m two_tower.agent dev          # local Temporal server + worker + chat REPL in one process
```

Against a real Temporal cluster, run `python -m two_tower.agent worker` (reads `TEMPORAL_ADDRESS`,
`TEMPORAL_NAMESPACE`) and chat with `python -m two_tower.agent chat --id my-session`; the same id
reattaches to the same conversation. Workflow design:

- **`chat` update**: one user turn in, the agent's reply out. A validator rejects empty messages
  and turns are serialised with a lock.
- **Agent loop** (`_turn`): call Claude, run every `tool_use` block as a parallel activity, send all
  results back in one message, stop on `end_turn` (max 12 steps per turn).
- **Queries** `transcript` and `usage`; **signal** `close`; continue-as-new once history grows.
- Workflow code never imports torch or anthropic: activities are referenced by name.
- Claude calls use `claude-opus-5-5` (override with `TT_AGENT_MODEL`, effort with `TT_AGENT_EFFORT`),
  prompt caching, and server-side refusal fallback (`fallbacks="default"`). 4xx errors are non-retryable.

---

## Deploy

| Target | How | What you get |
|---|---|---|
| **Browser (static)** | `two-tower export-web --model models/jobs --out web/model.json`, then host `web/` anywhere. [`.github/workflows/pages.yml`](.github/workflows/pages.yml) publishes it to GitHub Pages on every push to `main`. Enable it under Settings → Pages → Source: *GitHub Actions*. | The query tower runs in JavaScript ([`web/twotower.js`](web/twotower.js)) over precomputed item vectors, with no server. A test checks it matches PyTorch to 1e-4. |
| **Docker** | `docker build -t two-tower . && docker run -p 8000:8000 two-tower` | A REST API with the example model baked in. For your own model: `-v $PWD/models/mine:/model -e MODEL_DIR=/model`. |
| **Render / Fly / Cloud Run / any container host** | [`render.yaml`](render.yaml) is a one-click Render blueprint. Other hosts just need the Dockerfile and the `PORT` env var. | A public HTTPS API. |
| **Local** | `two-tower serve --model models/jobs` | Interactive docs at `/docs`. |

### REST API

| Method & path | Body / params | Returns |
|---|---|---|
| `GET /health` | | item, query and vocab counts |
| `POST /recommend` | `{"query": "text or {fields}", "k": 10, "exclude": [], "explain": true}` or `{"query_id": "C0001"}` | ranked items with score and reasons |
| `POST /recommend_queries` | `{"item": ...}` or `{"item_id": "J0042"}` | best queries for an item |
| `GET /items/{id}/similar?k=10` | | similar items |
| `POST /items` | `{"items": {"J9999": {...}}}` | adds or replaces items live (cold start) |
| `DELETE /items/{id}` | | removes an item |

```bash
curl -X POST localhost:8000/recommend -H 'content-type: application/json' \
  -d '{"query": {"headline": "Data Engineer", "skills": ["spark", "airflow"], "seniority": "senior"}, "k": 3}'
```

### Scaling notes

- Item vectors are precomputed. One query costs one small MLP pass plus a
  matrix-vector product: about 1 ms end to end for 10k items on one CPU core,
  most of it encoding and sorting.
- Past about 1M items, export `rec.encode_items(...)` into an ANN index (FAISS,
  ScaNN, pgvector) and keep only the query tower online.
- Retrain on a schedule as new interactions arrive. Between retrains, new
  items are covered by `add_items` / `POST /items`.

---

## Architecture

```
   candidate text                              job text
        |                                          |
        v                                          v
  +--------------+                          +--------------+
  |  CANDIDATE   |                          |     JOB      |
  |    TOWER     |                          |    TOWER     |
  |              |                          |              |
  | EmbeddingBag |                          | EmbeddingBag |
  |   (mean)     |                          |   (mean)     |
  |     |        |                          |     |        |
  |    MLP       |                          |    MLP       |
  | (->hidden    |                          | (->hidden    |
  |  ->ReLU      |                          |  ->ReLU      |
  |  ->out_dim)  |                          |  ->out_dim)  |
  |     |        |                          |     |        |
  | L2-normalize |                          | L2-normalize |
  +--------------+                          +--------------+
        |                                          |
        v                                          v
   cand_emb [B,d]  ----\               /----  job_emb [B,d]
                        \             /
                         v           v
                   +-----------------------+
                   |   shared embedding    |
                   |        space          |
                   +-----------------------+
                              |
                              v
                cosine similarity  =  cand_emb @ job_emb.T
                (logits scaled by 1 / temperature)
```

The two towers are separate `TextTower` modules (optionally sharing the
`EmbeddingBag` table). Each tower maps text -> `EmbeddingBag(mode="mean")` ->
`MLP(embed_dim -> hidden -> ReLU -> out_dim)` -> **L2-normalize**, so every
embedding lives on the unit hypersphere and dot product == cosine similarity.

---

## Why two-tower (vs a cross-encoder)?

A **cross-encoder** jointly encodes `(candidate, job)` together and scores the
pair. It is accurate but requires a full forward pass for *every* pair, so
scoring `N` candidates against `M` jobs is `O(N*M)` model calls — infeasible at
retrieval scale.

A **two-tower** encoder pays off because the towers are independent:

- **Precompute once.** Encode all jobs (and/or candidates) ahead of time into
  fixed vectors.
- **Fast retrieval.** A query embedding is matched against the precomputed set
  with a single matrix multiply, or with a sub-linear ANN index (e.g. FAISS).
- **Cheap updates.** New jobs only need to be encoded once and added to the
  index; existing embeddings stay valid.

The trade-off is that the candidate and job never "see" each other during
encoding, so two-tower models are typically used as a fast **retrieval** stage,
optionally followed by a cross-encoder **re-ranking** stage.

---

## Training math

We train with a **symmetric, CLIP-style in-batch sampled-softmax** objective.

For a batch of `B` matched `(candidate_i, job_i)` pairs, encode both sides and
L2-normalize to get `C, J` in `R^{B x d}`. The similarity **logits** are

```
logits = (C @ J.T) / temperature        # shape [B, B]
```

Within the batch, the diagonal entries are the true positives and every
off-diagonal entry is an in-batch **negative** (job_j is a negative for
candidate_i when i != j). With targets `t = [0, 1, ..., B-1]`:

```
loss = 0.5 * ( CE(logits,   t)     # candidate -> job direction
             + CE(logits.T, t) )   # job -> candidate direction
```

Key ingredients:

- **L2 normalization** makes dot product == cosine, so all logits share a scale.
- **Temperature** (`temperature > 0`, default `0.07`) sharpens the softmax;
  dividing logits by a small temperature increases the penalty for confusing a
  positive with a hard negative.
- **Symmetry** averages both retrieval directions, which stabilizes training and
  matches the bidirectional JOB &harr; CANDIDATE use case.

Optimizer: `AdamW`. Training is fully seeded (`random`, `numpy`, `torch`) and
deterministic. Loss decreases across epochs and final `Recall@K` clearly beats
the random baseline of `k / n_jobs`.

---

The generic `Recommender` trains with a **masked** variant of this loss
(`losses.masked_in_batch_softmax_loss`). When the same item or query appears
twice in a batch, the duplicate is not counted as a negative. That matters on
real data, where popular items show up constantly.

---

## Project layout

```
two_tower/
  recommender.py   high-level Recommender: fit / recommend / evaluate / save / export_web
  features.py      record -> tokens (mirrored in web/twotower.js)
  io.py            CSV / JSON / JSONL loaders
  server.py        FastAPI app (two-tower serve, Docker)
  model.py         TextTower + TwoTowerModel
  losses.py        in-batch softmax (plain + masked)
  cli.py           two-tower {fit,recommend,serve,export-web,train,evaluate,match}
  data.py, train.py, eval.py, retrieval.py   original synthetic-data pipeline (still supported)
  history.py       liked-items query builder (YouTube-DNN style) + sequence examples
  benchmark.py     baselines (random, popularity, TF-IDF, item-kNN) and metrics
  agent/           Claude agent on Temporal: tools.py, activities.py, workflow.py, __main__.py
examples/job_matching/   realistic dataset generator + end-to-end script
examples/movies/         MovieTweetings, time-based split, trending blend
examples/books/          goodbooks-10k reader histories
examples/helpdesk/       help-center article search, unseen-phrasing eval
web/                     static browser demo (index.html, twotower.js, model.json)
tests/                   pytest suite, including the JS/PyTorch parity test
```

The original synthetic quick-start commands still work:
`python -m two_tower train`, `evaluate` and `match`.

## Develop

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA/MPS wheel
pip install -e ".[dev]"
python -m pytest -q
```

## Ideas for extending

- **Richer towers.** Swap the `EmbeddingBag` for a small transformer, or a
  frozen sentence encoder plus an MLP. Keep the L2-normalized output and the
  loss unchanged.
- **Hard negatives.** Mine near-misses from the current index and add them to
  each batch.
- **Re-ranking.** Feed the top 100 from the two-tower model into a
  cross-encoder or a GBDT built on pair features.

## License

For demonstration and educational use.
