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
      : Object.entries(record).filter(([k]) => k.toLowerCase() !== "id" && !k.startsWith("_")).map(([k, v]) => [k.toLowerCase(), values(v)]);
    const out = [];
    for (const [name, vals] of fields) {
      if (name !== null && (name.endsWith("_id") || name.endsWith("_ids"))) {
        for (const v of vals) out.push(name + "=" + String(v).trim().toLowerCase());
        continue;
      }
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

  function b64bytes(b64) {
    const bin = atob(b64);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return u8;
  }

  // Bundle matrices: {dtype: "f32"|"i8", shape, b64, scale?} -> {data: Float32Array, rows, cols}
  function decode(m) {
    const rows = m.shape.length === 2 ? m.shape[0] : 1;
    const cols = m.shape[m.shape.length - 1];
    const u8 = b64bytes(m.b64);
    if (m.dtype === "f32") return { data: new Float32Array(u8.buffer), rows, cols };
    const q = new Int8Array(u8.buffer);
    const data = new Float32Array(q.length);
    for (let r = 0; r < rows; r++) {
      const s = m.scale[r];
      for (let c = 0; c < cols; c++) data[r * cols + c] = q[r * cols + c] * s;
    }
    return { data, rows, cols };
  }

  class QueryTower {
    constructor(bundle) {
      this.b = bundle;
      this.stoi = new Map(bundle.vocab.map((t, i) => [t, i]));
      this.E = decode(bundle.embedding);
      this.W1 = decode(bundle.w1); this.B1 = decode(bundle.b1).data;
      this.W2 = decode(bundle.w2); this.B2 = decode(bundle.b2).data;
      this.I = decode(bundle.item_embeddings);
      this.byId = new Map(bundle.items.map((it, n) => [String(it.id), n]));
      this.dim = this.W2.rows;
    }
    ids(record) {
      const ids = [];
      for (const t of featurize(record, this.b.bigrams)) if (this.stoi.has(t)) ids.push(this.stoi.get(t));
      return ids.length ? ids : [1]; // <unk>
    }
    // Mirror of two_tower.history.history_record for a list of item ids.
    historyRecord(itemIds) {
      const qb = this.b.query_builder || {};
      const field = qb.history_field || this.b.history_field || "liked_ids";
      const ids = itemIds.map(String).slice(-(qb.max_len || 50));
      const rec = { [field]: ids };
      for (const f of qb.fields || []) {
        const vals = [];
        for (const id of ids) {
          const n = this.byId.get(id);
          if (n === undefined) continue;
          const v = this.b.items[n].record[f];
          vals.push(...values(v));
        }
        if (vals.length) rec[f] = vals;
      }
      return rec;
    }
    embed(record) {
      const { E, W1, B1, W2, B2 } = this;
      const ids = this.ids(record);
      const d = E.cols, h = W1.rows, o = W2.rows;
      const x = new Float64Array(d);
      for (const id of ids) for (let j = 0; j < d; j++) x[j] += E.data[id * d + j];
      for (let j = 0; j < d; j++) x[j] /= ids.length; // EmbeddingBag(mode="mean")
      const hid = new Float64Array(h);
      for (let i = 0; i < h; i++) {
        let s = B1[i];
        for (let j = 0; j < d; j++) s += W1.data[i * d + j] * x[j];
        hid[i] = s > 0 ? s : 0;
      }
      const y = new Float64Array(o);
      let norm = 0;
      for (let i = 0; i < o; i++) {
        let s = B2[i];
        for (let j = 0; j < h; j++) s += W2.data[i * h + j] * hid[j];
        y[i] = s; norm += s * s;
      }
      norm = Math.sqrt(norm) || 1;
      return Array.from(y, (v) => v / norm);
    }
    // Returns [{n, score}] best first; items in the query's history are dropped.
    rank(record) {
      const q = this.embed(record);
      const { data, rows, cols } = this.I;
      const hf = this.b.history_field;
      const ban = new Set(hf && typeof record === "object" && record[hf] ? [].concat(record[hf]).map(String) : []);
      const out = [];
      for (let n = 0; n < rows; n++) {
        if (ban.size && ban.has(String(this.b.items[n].id))) continue;
        let s = 0;
        for (let j = 0; j < cols; j++) s += data[n * cols + j] * q[j];
        out.push({ n, score: s });
      }
      return out.sort((a, b) => b.score - a.score);
    }
  }

  const api = { tokenizeText, featurize, decode, QueryTower };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.TwoTower = api;
})(typeof self !== "undefined" ? self : this);
