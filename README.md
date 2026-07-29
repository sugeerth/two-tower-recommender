# two-tower-recommender

A **two-tower (dual-encoder)** JOB &harr; CANDIDATE matcher in PyTorch.

Each candidate and each job is encoded **independently** into a shared
embedding space. Matching is then a simple **cosine similarity** between the
two embeddings, which makes large-scale retrieval cheap: candidate (or job)
embeddings can be precomputed once and served with fast approximate
nearest-neighbor (ANN) search.

Everything runs **offline and deterministically** (seeded synthetic data, no
network, no pretrained downloads). Apple Silicon uses the MPS backend; CUDA and
CPU are supported automatically.

---

## Use case: JOB &harr; CANDIDATE matching

Given a pool of candidate profiles (skills, role, seniority) and a pool of job
postings, we want to retrieve, for any candidate, the jobs they are most likely
a good match for (and symmetrically, the best candidates for a job).

Ground-truth relevance is defined by skill overlap: a `(candidate, job)` pair is
**relevant** when the Jaccard similarity of their skill sets meets a threshold.
The model never sees this label directly during training — it only learns from
sampled positive `(candidate, job)` match pairs via in-batch negatives.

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

## Install

```bash
# Python 3.12 recommended
python3 -m venv .venv
source .venv/bin/activate

# CPU-only PyTorch (matches CI); omit the index URL for GPU/MPS wheels
pip install torch --index-url https://download.pytorch.org/whl/cpu

# install this package (with dev extras for tests)
pip install -e ".[dev]"
```

## Usage

The package is runnable as a module via its CLI:

```bash
# Train a model and save a checkpoint
python -m two_tower train --epochs 5 --batch-size 128 --lr 1e-3 --seed 0 --out model.pt

# Evaluate a saved checkpoint
python -m two_tower evaluate --checkpoint model.pt --k 10

# Retrieve top-k jobs for a candidate (trains a quick model if no checkpoint given)
python -m two_tower match --candidate 0 --k 5 --checkpoint model.pt
```

`match` prints the candidate's text followed by the top-k job texts and their
cosine scores.

### Library usage

```python
from two_tower import train, TrainConfig, get_device

device = get_device()                 # MPS > CUDA > CPU
result = train(TrainConfig(epochs=5, seed=0), device=device)
print(result.history[-1])             # {'epoch': ..., 'loss': ..., 'recall_at_k': ..., 'mrr': ...}
```

---

## Sample results

Trained for 5 epochs on the seeded synthetic dataset (`seed=0`, `n_jobs=200`,
`n_candidates=400`, `k=10`) — reproducible with `python -m two_tower train --epochs 5 --seed 0`:

| Metric      | Random baseline   | Two-tower model |
|-------------|-------------------|-----------------|
| Recall@10   | 0.05 (`k/n_jobs`) | **0.32**        |
| MRR         | low               | **1.00**        |
| NDCG@10     | low               | **0.98**        |

The model beats the random `Recall@10` baseline (`k/n_jobs = 0.05`) by ~6.5x.
Note the Recall@10 *ceiling*: each candidate has ~32 relevant jobs, so the most
relevant jobs that can fit in the top 10 is `10/32 ≈ 0.31` — the model is
essentially at that cap, and `MRR ≈ 1.0` means the very top result is almost
always a true match.

---

## Extensions

- **Swap the tower architecture.** Replace the `EmbeddingBag` tower with a
  transformer encoder (or any sequence model) for richer text understanding,
  keeping the same L2-normalized output and in-batch softmax loss.
- **Add FAISS for ANN retrieval.** The `retrieval.Index` falls back to a
  brute-force matmul but is structured to drop in a FAISS index (guarded
  `try/except import`) for sub-linear search over millions of jobs.
- **Plug in a real jobs dataset.** Swap the synthetic `generate_dataset` for
  real candidate profiles and job postings; supply real positive match pairs
  (applications, hires) and a relevance signal for evaluation.

---

## License

For demonstration and educational use.
