"""Tests for the generic Recommender API, file loaders, REST server and web export."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from two_tower import Recommender, RecommenderConfig, featurize, load_interactions, load_records
from two_tower.losses import in_batch_softmax_loss, masked_in_batch_softmax_loss

ROOT = Path(__file__).resolve().parent.parent

# A tiny, clearly-learnable "users <-> products" world: each user likes items of
# their own category, so any working model must rank same-category items first.
CATS = {
    "coffee": ["espresso beans", "pour over kettle", "milk frother", "burr grinder"],
    "running": ["trail shoes", "running socks", "hydration vest", "gps watch"],
    "baking": ["stand mixer", "sourdough starter", "bread tin", "pastry flour"],
}


def _world():
    items, queries, pairs = {}, {}, []
    for c, names in CATS.items():
        for n, name in enumerate(names):
            items[f"{c}-{n}"] = {"name": name, "category": c}
    for c in CATS:
        for u in range(12):
            qid = f"u-{c}-{u}"
            queries[qid] = {"bio": f"loves {c} every day", "interest": c}
            for n in range(len(CATS[c])):
                if (u + n) % 2 == 0:
                    pairs.append((qid, f"{c}-{n}"))
    return queries, items, pairs


@pytest.fixture(scope="module")
def fitted():
    queries, items, pairs = _world()
    cfg = RecommenderConfig(epochs=25, batch_size=16, lr=1e-2, embed_dim=16, hidden_dim=32, out_dim=16)
    return Recommender(cfg, device="cpu").fit(queries, items, pairs, verbose=False)


def test_featurize_text_and_fields():
    assert featurize("Senior C++ dev, Node.js!") == ["senior", "c++", "dev", "node.js", "senior_c++", "c++_dev", "dev_node.js"]
    toks = featurize({"id": "x", "seniority": "Senior", "skills": ["go", "k8s"]}, bigrams=False)
    assert toks == ["senior", "seniority=senior", "go", "skills=go", "k8s", "skills=k8s"]


def test_recommend_ranks_same_category_first(fitted):
    for cat in CATS:
        top = fitted.recommend({"bio": f"loves {cat}", "interest": cat}, k=4)
        assert all(m.id.startswith(cat) for m in top), (cat, [m.id for m in top])
        assert top[0].score >= top[-1].score


def test_free_text_query_and_reverse_and_similar(fitted):
    assert fitted.recommend("running", k=1)[0].id.startswith("running")
    users = fitted.recommend_queries("baking-0", k=3)
    assert all(m.id.startswith("u-baking") for m in users)
    sim = fitted.similar_items("coffee-0", k=3)
    assert "coffee-0" not in [m.id for m in sim]


def test_exclude_seen_filter_and_explain(fitted):
    seen = fitted.seen["u-coffee-0"]
    recs = fitted.recommend("u-coffee-0", k=12)
    assert not seen & {m.id for m in recs}
    recs = fitted.recommend("u-coffee-0", k=12, exclude_seen=False, filter_fn=lambda i, r: r["category"] != "coffee")
    assert all(not m.id.startswith("coffee") for m in recs)
    m = fitted.recommend({"interest": "baking", "bio": "bread"}, k=1, explain=True)[0]
    assert "baking" in m.reasons


def test_cold_start_add_and_remove_items(fitted):
    fitted.add_items({"new-1": {"name": "moka pot", "category": "coffee"}})
    top = [m.id for m in fitted.recommend({"interest": "coffee"}, k=5)]
    assert "new-1" in top
    fitted.remove_items(["new-1"])
    assert "new-1" not in fitted.items


def test_evaluate_beats_random(fitted):
    _, _, pairs = _world()
    metrics = fitted.evaluate(pairs, k=4, exclude_seen=False)
    assert metrics["recall@4"] > 0.9
    assert set(metrics) == {"recall@4", "hit_rate@4", "ndcg@4", "mrr"}


def test_save_load_roundtrip(fitted, tmp_path):
    fitted.save(tmp_path / "m")
    loaded = Recommender.load(tmp_path / "m", device="cpu")
    q = {"interest": "running", "bio": "trail"}
    a = [(m.id, round(m.score, 5)) for m in fitted.recommend(q, k=5)]
    b = [(m.id, round(m.score, 5)) for m in loaded.recommend(q, k=5)]
    assert a == b


def test_unfitted_raises_and_bad_input():
    with pytest.raises(RuntimeError):
        Recommender().recommend("x")
    with pytest.raises(ValueError):
        Recommender(device="cpu").fit({"q": "a"}, {"i": "b"}, [("q", "i")], verbose=False)


def test_masked_loss_ignores_duplicate_items():
    logits = torch.tensor([[5.0, 5.0], [5.0, 5.0]])
    same = torch.tensor([0, 0])
    # Both rows are the same (query, item): the "negative" is really a positive.
    assert float(in_batch_softmax_loss(logits)) == pytest.approx(0.6931, abs=1e-3)  # unmasked: log(2)
    assert float(masked_in_batch_softmax_loss(logits, same, same)) == pytest.approx(0.0, abs=1e-5)


def test_loaders(tmp_path):
    (tmp_path / "items.csv").write_text("id,title,skills\nj1,Data Engineer,spark;sql\nj2,Designer; remote ok,figma\n")
    (tmp_path / "q.jsonl").write_text('{"id": "c1", "text": "spark"}\n{"id": "c2", "text": "figma"}\n')
    (tmp_path / "pairs.csv").write_text("query_id,item_id\nc1,j1\nc2,j2\n")
    items = load_records(tmp_path / "items.csv")
    assert items["j1"]["skills"] == ["spark", "sql"] and items["j2"]["skills"] == "figma"
    assert items["j2"]["title"] == "Designer; remote ok"
    assert load_records(tmp_path / "q.jsonl")["c2"] == {"text": "figma"}
    assert load_interactions(tmp_path / "pairs.csv") == [("c1", "j1"), ("c2", "j2")]
    with pytest.raises(KeyError):
        load_interactions(tmp_path / "pairs.csv", query_col="user")


def test_cli_fit_and_recommend(tmp_path, capsys):
    from two_tower.cli import main

    queries, items, pairs = _world()
    (tmp_path / "q.json").write_text(json.dumps(queries))
    (tmp_path / "i.json").write_text(json.dumps(items))
    (tmp_path / "p.jsonl").write_text("\n".join(json.dumps({"query_id": q, "item_id": i}) for q, i in pairs))
    main(["fit", "--queries", str(tmp_path / "q.json"), "--items", str(tmp_path / "i.json"),
          "--interactions", str(tmp_path / "p.jsonl"), "--epochs", "3", "--device", "cpu", "--out", str(tmp_path / "m")])
    main(["recommend", "--model", str(tmp_path / "m"), "--query", "coffee", "--k", "2", "--json"])
    out = capsys.readouterr().out
    assert json.loads(out[out.index("["):])[0]["id"]


def test_server(fitted):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from two_tower.server import create_app

    client = TestClient(create_app(fitted))
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/recommend", json={"query": {"interest": "running"}, "k": 3}).json()["results"]
    assert len(r) == 3 and r[0]["id"].startswith("running")
    assert client.post("/recommend", json={"query_id": "u-baking-1", "k": 2}).status_code == 200
    assert client.post("/recommend", json={"query_id": "nope"}).status_code == 404
    assert client.post("/recommend", json={}).status_code == 422
    assert client.post("/items", json={"items": {"z": {"name": "chemex", "category": "coffee"}}}).json()["added"] == 1
    assert client.get("/items/z/similar?k=2").status_code == 200
    assert client.delete("/items/z").status_code == 200
    assert client.post("/recommend_queries", json={"item_id": "coffee-1", "k": 2}).json()["results"][0]["id"].startswith("u-coffee")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_web_port_matches_python(fitted, tmp_path):
    """The JavaScript query tower in web/ must reproduce PyTorch's ranking."""
    bundle = fitted.export_web(tmp_path / "model.json", quantize=False)
    queries = ["coffee lover", {"interest": "running", "bio": "Trail runs, GPS-watch!"}, "zzz unknown words"]
    script = f"""
      const T = require({json.dumps(str(ROOT / 'web' / 'twotower.js'))});
      const b = JSON.parse(require('fs').readFileSync({json.dumps(str(bundle))}, 'utf8'));
      const t = new T.QueryTower(b);
      const qs = {json.dumps(queries)};
      console.log(JSON.stringify(qs.map(q => ({{tok: T.featurize(q), emb: t.embed(q)}}))));
    """
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    for q, js in zip(queries, out):
        assert js["tok"] == featurize(q)
        np.testing.assert_allclose(js["emb"], fitted.encode_queries([q])[0], atol=1e-4)
