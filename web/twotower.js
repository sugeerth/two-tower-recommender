// Browser port of the two-tower *query tower* + retrieval.
// Mirrors two_tower/features.py (featurize) and model.TextTower exactly;
// tests/test_web_parity.py checks the two agree. Works in browsers and Node.
(function (root) {
  const WORD = /[a-z0-9][a-z0-9+#.\-]*/g;

  function tokenizeText(text) {
    return (String(text).toLowerCase().match(WORD) || [])
      .map((w) => w.replace(/[.\-]+$/, ""))
      .filter(Boolean);
  }

  function values(v) {
    if (v === null || v === undefined) return [];
    if (Array.isArray(v)) return v.filter((x) => x !== null && x !== undefined && String(x).trim()).map(String);
    const s = String(v).trim();
    return s ? [s] : [];
  }

  function featurize(record, bigrams = true, maxCat = 3) {
    const fields = typeof record === "string"
      ? [[null, [record]]]
      : Object.entries(record).filter(([k]) => k.toLowerCase() !== "id").map(([k, v]) => [k.toLowerCase(), values(v)]);
    const out = [];
    for (const [name, vals] of fields) {
      for (const val of vals) {
        const w = tokenizeText(val);
        if (!w.length) continue;
        out.push(...w);
        if (bigrams && w.length > 1) for (let i = 0; i < w.length - 1; i++) out.push(w[i] + "_" + w[i + 1]);
        if (name !== null && w.length <= maxCat) out.push(name + "=" + w.join("_"));
      }
    }
    return out;
  }

  class QueryTower {
    constructor(bundle) {
      this.b = bundle;
      this.stoi = new Map(bundle.vocab.map((t, i) => [t, i]));
      this.dim = bundle.b2.length;
    }
    ids(record) {
      const ids = [];
      for (const t of featurize(record, this.b.bigrams)) if (this.stoi.has(t)) ids.push(this.stoi.get(t));
      return ids.length ? ids : [1]; // <unk>
    }
    embed(record) {
      const { embedding: E, w1, b1, w2, b2 } = this.b;
      const ids = this.ids(record);
      const d = E[0].length;
      const x = new Float64Array(d);
      for (const id of ids) for (let j = 0; j < d; j++) x[j] += E[id][j];
      for (let j = 0; j < d; j++) x[j] /= ids.length; // EmbeddingBag(mode="mean")
      const h = b1.map((b, i) => { let s = b; const r = w1[i]; for (let j = 0; j < d; j++) s += r[j] * x[j]; return s > 0 ? s : 0; });
      const y = b2.map((b, i) => { let s = b; const r = w2[i]; for (let j = 0; j < h.length; j++) s += r[j] * h[j]; return s; });
      const n = Math.hypot(...y) || 1;
      return y.map((v) => v / n);
    }
    rank(record) {
      const q = this.embed(record);
      return this.b.item_embeddings.map((e, n) => {
        let s = 0;
        for (let j = 0; j < q.length; j++) s += e[j] * q[j];
        return { n, score: s };
      }).sort((a, b) => b.score - a.score);
    }
  }

  const api = { tokenizeText, featurize, QueryTower };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.TwoTower = api;
})(typeof self !== "undefined" ? self : this);
