// The hybrid recommender in the browser: a line-by-line port of src/fold_in.py and streamlit/recommender.py.
// EASE picks a shortlist of likely watches from the films rated 3.5 or more; the UV fold-in ranks it by taste.
// All sums run in 64-bit floats like NumPy's, so the lists match Python's (tests/web_parity.mjs checks this on every push).

const halfToFloat = (h) => {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
};

export function decodeHalf(buffer) {
  const src = new Uint16Array(buffer), out = new Float32Array(src.length), table = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) table[i] = halfToFloat(i);
  for (let i = 0; i < src.length; i++) out[i] = table[src[i]];
  return out;
}

// Solve A x = b for a symmetric positive definite A (k x k, row by row) by Cholesky
function solve(A, b, k) {
  const L = new Float64Array(k * k);
  for (let i = 0; i < k; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i * k + j];
      for (let p = 0; p < j; p++) sum -= L[i * k + p] * L[j * k + p];
      L[i * k + j] = i === j ? Math.sqrt(sum) : sum / L[j * k + j];
    }
  }
  const y = new Float64Array(k), x = new Float64Array(k);
  for (let i = 0; i < k; i++) {
    let sum = b[i];
    for (let p = 0; p < i; p++) sum -= L[i * k + p] * y[p];
    y[i] = sum / L[i * k + i];
  }
  for (let i = k - 1; i >= 0; i--) {
    let sum = y[i];
    for (let p = i + 1; p < k; p++) sum -= L[p * k + i] * x[p];
    x[i] = sum / L[i * k + i];
  }
  return x;
}

export class Recommender {
  constructor(meta, Q, b, E) {
    Object.assign(this, { meta, Q, b, E, k: meta.k, mu: meta.global_mean });
    this.n = b.length;
    this.cand = meta.candidates;
    this.pos = new Map(meta.films.map((f, i) => [f[0], i]));
    this.slot = new Int32Array(this.n).fill(-1);
    this.cand.forEach((c, s) => { this.slot[c] = s; });
  }

  // (Q'Q + reg I) p = Q'(r - baseline), over the rated films
  ridge(items, residuals) {
    const { k, Q } = this, A = new Float64Array(k * k), rhs = new Float64Array(k);
    items.forEach((it, n) => {
      const o = it * k;
      for (let i = 0; i < k; i++) {
        rhs[i] += Q[o + i] * residuals[n];
        for (let j = 0; j < k; j++) A[i * k + j] += Q[o + i] * Q[o + j];
      }
    });
    for (let i = 0; i < k; i++) A[i * k + i] += this.meta.reg;
    return solve(A, rhs, k);
  }

  dot(item, v) {
    let s = 0;
    for (let i = 0, o = item * this.k; i < this.k; i++) s += this.Q[o + i] * v[i];
    return s;
  }

  // rank_new_user: taste with no user offset; only candidates can be picked, rated films never
  rankNewUser(items, ratings) {
    const taste = this.ridge(items, ratings.map((r, n) => r - this.mu - this.b[items[n]]));
    const scores = new Float64Array(this.n).fill(-Infinity);
    for (const c of this.cand) scores[c] = this.b[c] + this.dot(c, taste);
    for (const it of items) scores[it] = -Infinity;
    return scores;
  }

  // ease_shortlist: the candidates most likely watched next, from the films liked (rated 3.5 or more). Films in
  // `exclude` (skipped picks) give up their place to the next likely film, so the list never runs short.
  shortlist(items, ratings, exclude = new Set()) {
    const m = this.cand.length, liked = [];
    items.forEach((it, n) => { if (ratings[n] >= this.meta.liked_rating && this.slot[it] >= 0) liked.push(this.slot[it]); });
    if (!liked.length) return null;
    const scores = new Float64Array(m);
    for (const s of liked) for (let j = 0, o = s * m; j < m; j++) scores[j] += this.E[o + j];
    for (const it of items) if (this.slot[it] >= 0) scores[this.slot[it]] = -Infinity;
    for (const id of exclude) { const it = this.pos.get(id); if (it != null && this.slot[it] >= 0) scores[this.slot[it]] = -Infinity; }
    const order = [...scores.keys()].sort((a, c) => scores[c] - scores[a] || a - c);
    return order.slice(0, this.meta.shortlist_size).filter((j) => Number.isFinite(scores[j])).map((j) => this.cand[j]);
  }

  // fold_in_user + score_new_user: the predicted rating shown beside each pick
  foldIn(items, ratings) {
    const expected = items.map((it) => this.mu + this.b[it]);
    const bu = ratings.reduce((s, r, n) => s + r - expected[n], 0) / (ratings.length + this.meta.bias_damping);
    const p = this.ridge(items, ratings.map((r, n) => r - expected[n] - bu));
    return { bu, p };
  }

  /** ratings: Map(movieId -> 0.5..5). Returns [{ movieId, index, predicted, because }], best first. */
  recommend(ratings, size = 10, exclude = new Set()) {
    const rated = [...ratings].filter(([id]) => this.pos.has(id));
    const items = rated.map(([id]) => this.pos.get(id)), values = rated.map(([, r]) => r);
    let ranking = this.rankNewUser(items, values);
    const short = this.shortlist(items, values, exclude);
    if (short) {
      const s = new Float64Array(this.n).fill(-Infinity);
      for (const it of short) s[it] = ranking[it];
      ranking = s;
    }
    for (const id of exclude) if (this.pos.has(id)) ranking[this.pos.get(id)] = -Infinity;
    const top = [];
    for (let i = 0; i < this.n; i++) if (Number.isFinite(ranking[i])) top.push(i);
    top.sort((a, c) => ranking[c] - ranking[a] || a - c);
    const { bu, p } = this.foldIn(items, values);
    return top.slice(0, size).map((i) => ({
      movieId: this.meta.films[i][0], index: i,
      predicted: Math.round(Math.min(5, Math.max(0.5, this.mu + bu + this.b[i] + this.dot(i, p))) * 100) / 100,
      because: this.closest(rated, i),
    }));
  }

  // closest_rated: the liked film (or any rated film, if none is liked) whose profile points the same way
  closest(rated, item) {
    const liked = rated.filter(([, r]) => r >= this.meta.liked_rating);
    const pool = (liked.length ? liked : rated).map(([id]) => id);
    const norm = (it) => Math.sqrt(this.dot(it, this.Q.subarray(it * this.k, it * this.k + this.k)));
    const target = this.Q.subarray(item * this.k, item * this.k + this.k), tn = norm(item);
    let best = pool[0], bestSim = -Infinity;
    for (const id of pool) {
      const it = this.pos.get(id), d = norm(it) * tn;
      const sim = this.dot(it, target) / (d === 0 ? 1 : d);
      if (sim > bestSim) { bestSim = sim; best = id; }
    }
    return best;
  }

  /** Quick rate: the films most often watched together with every film rated (low ratings too, since it is about
   * having seen a film, not liking it), most likely first, rated films left out. Display only; not used for picks. */
  likelySeen(ratedIds) {
    const m = this.cand.length, rows = [];
    for (const id of ratedIds) { const it = this.pos.get(id); if (it != null && this.slot[it] >= 0) rows.push(this.slot[it]); }
    if (!rows.length) return [];
    const scores = new Float64Array(m);
    for (const s of rows) for (let j = 0, o = s * m; j < m; j++) scores[j] += this.E[o + j];
    for (const s of rows) scores[s] = -Infinity;
    return [...scores.keys()].filter((j) => scores[j] > 0).sort((a, c) => scores[c] - scores[a] || a - c).map((j) => this.meta.films[this.cand[j]][0]);
  }

  /** Why this pick: the rated films whose profiles point most the same way as the pick (liked films first, as in
   * closest), best first, with the cosine similarity. Display only; it does not change the ranking. */
  explain(ratings, movieId, n = 3) {
    const rated = [...ratings].filter(([id]) => this.pos.has(id));
    const liked = rated.filter(([, r]) => r >= this.meta.liked_rating);
    const pool = liked.length ? liked : rated, item = this.pos.get(movieId);
    const vec = (it) => this.Q.subarray(it * this.k, it * this.k + this.k);
    const norm = (it) => Math.sqrt(this.dot(it, vec(it))), tn = norm(item);
    return pool.map(([id, r]) => {
      const it = this.pos.get(id), d = norm(it) * tn;
      return { movieId: id, rating: r, sim: this.dot(it, vec(item)) / (d === 0 ? 1 : d) };
    }).sort((a, c) => c.sim - a.sim).slice(0, n);
  }

  /** The user's 50-number taste profile, for the profile strip. */
  profile(ratings) {
    const rated = [...ratings].filter(([id]) => this.pos.has(id));
    return this.foldIn(rated.map(([id]) => this.pos.get(id)), rated.map(([, r]) => r)).p;
  }
}

/** Download a file. Fails if nothing arrives for `stall` ms, so a dead connection is reported instead of hanging. */
export async function download(url, { onBytes = () => {}, stall = 20000, cache = "default" } = {}) {
  const stop = new AbortController();
  let timer;
  const alive = () => { clearTimeout(timer); timer = setTimeout(() => stop.abort(), stall); };
  alive();
  try {
    const res = await fetch(url, { signal: stop.signal, cache });
    if (!res.ok || !res.body) throw new Error(`${url}: ${res.status}`);
    const reader = res.body.getReader(), parts = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      alive();
      parts.push(value);
      onBytes(value.length);
    }
    return await new Blob(parts).arrayBuffer();
  } finally { clearTimeout(timer); }
}

/** Load the model files. onProgress(bytesLoaded, bytesTotal) reports the download. A file that arrives with the wrong
 * size (cut off, or a login page in its place) is fetched once more past the browser's cache, then counts as failed. */
export async function loadRecommender(meta, onProgress = () => {}) {
  const files = ["q.f32", "bi.f32", "ease.f16"], n = meta.films.length, c = meta.candidates.length, sizes = [n * meta.k * 4, n * 4, c * c * 2];
  const total = sizes.reduce((a, c) => a + c), got = [0, 0, 0];
  const buffers = await Promise.all(files.map(async (f, i) => {
    for (const cache of ["default", "reload"]) {
      got[i] = 0;
      const buffer = await download(`/model/${f}`, { cache, onBytes: (b) => {
        got[i] += b;
        onProgress(Math.min(total, got.reduce((a, x) => a + x)), total);
      } });
      if (buffer.byteLength === sizes[i]) return buffer;
    }
    throw new Error(`model file ${f}: wrong size`);
  }));
  return new Recommender(meta, new Float32Array(buffers[0]), new Float32Array(buffers[1]), decodeHalf(buffers[2]));
}
