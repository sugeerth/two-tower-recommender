# two-tower-recommender

A **two-tower (dual-encoder)** neural retrieval model — a **job ↔ candidate matcher** in PyTorch.

Candidate text and job text are encoded **independently** into a shared embedding space; relevance is
a simple **cosine similarity**. Because the towers are independent, job embeddings can be precomputed
once and served with fast top-K (ANN) retrieval — the core industrial advantage over a cross-encoder.

> 🚧 **Implementation lands via the first pull request.** See the open PR for the model, training loop
> (symmetric in-batch negatives), retrieval, CLI, tests, and full docs.
