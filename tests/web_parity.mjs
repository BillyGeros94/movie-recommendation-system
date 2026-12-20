// Browser parity, JavaScript half: runs the web app's engine (web/assets/js/engine.js) on the model files the site
// serves (web/model) for the users in the fixtures file, and fails unless every user gets the same ten films as
// Python, in the same order, with the same predicted ratings and the same "closest to" film.
//
// Usage: node tests/web_parity.mjs FIXTURES.json   (FIXTURES.json comes from tests/web_parity_fixtures.py)
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Recommender, decodeHalf, loadRecommender } from "../web/assets/js/engine.js";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const model = join(root, "web", "model");
const bytes = (f) => { const b = readFileSync(join(model, f)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };

const meta = JSON.parse(readFileSync(join(model, "meta.json"), "utf8"));
const rec = new Recommender(meta, new Float32Array(bytes("q.f32")), new Float32Array(bytes("bi.f32")), decodeHalf(bytes("ease.f16")));
const { users, expected } = JSON.parse(readFileSync(process.argv[2], "utf8"));

let failed = 0, worst = 0;
const t0 = performance.now();
users.forEach((pairs, u) => {
  const got = rec.recommend(new Map(pairs)).map((x) => [x.movieId, x.predicted, x.because]);
  const want = expected[u];
  const ids = (l) => l.map((x) => x[0]).join(",");
  const diff = Math.max(0, ...got.map((g, i) => Math.abs(g[1] - (want[i]?.[1] ?? Infinity))));
  worst = Math.max(worst, diff);
  const problems = [];
  if (ids(got) !== ids(want)) problems.push(`films or order differ\n    python ${ids(want)}\n    js     ${ids(got)}`);
  else if (diff > 0.011) problems.push(`predicted rating differs by ${diff.toFixed(4)}`);  // both round to 2 decimals
  else if (got.some((g, i) => g[2] !== want[i][2])) problems.push("'closest to' differs");
  if (problems.length) { failed++; if (failed <= 3) console.error(`user ${u}: ${problems.join("; ")}`); }
});
const ms = (performance.now() - t0) / users.length;
console.log(`${users.length - failed}/${users.length} users match Python | largest predicted-rating gap ${worst.toFixed(4)} | ${ms.toFixed(1)} ms a list`);
if (failed) { console.error(`${failed} users differ from Python`); process.exit(1); }

// "Not for me" must never run the list dry: skip the top pick 60 times and there are still ten, none of them skipped
const taste = new Map(users[1]), skipped = new Set();
for (let n = 0; n < 60; n++) skipped.add(rec.recommend(taste, 10, skipped)[0].movieId);
const left = rec.recommend(taste, 10, skipped);
if (left.length !== 10 || left.some((x) => skipped.has(x.movieId))) { console.error(`after 60 skips: ${left.length} picks`); process.exit(1); }

// A model file that arrives cut off must fail, not give wrong predictions
globalThis.fetch = async (url) => new Response(bytes(String(url).split("/").pop()).slice(0, 40000));
if (await loadRecommender(meta).then(() => true, () => false)) { console.error("a cut-off model file was accepted"); process.exit(1); }
console.log("skips and cut-off files handled");
