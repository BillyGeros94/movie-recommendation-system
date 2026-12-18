"""Browser parity, Python half: simulated users and the ten films the Python recommender gives each of them.

The web app ships the EASE weights as float16, so they are rounded the same way here first. tests/web_parity.mjs
runs the browser engine (web/assets/js/engine.js) on the same users and checks it gives the same ten films, in the
same order, with the same predicted ratings and the same "closest to" film.

Usage: python tests/web_parity_fixtures.py OUT.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "streamlit"), str(ROOT / "src")]
from recommender import closest_rated, recommend_uv  # noqa: E402

USERS = 300


def simulated_users(model, rng):
    """Users who rate 5 to 20 films, mostly popular ones; every third also rates rare films, and every 25th likes
    nothing (no film rated 3.5 or more), so the UV-only path without the EASE shortlist is covered too."""
    ids, cand = np.asarray(model["movie_ids"]), np.asarray(model["candidates"])
    pop = 1 / np.sqrt(np.arange(1, len(cand) + 1))
    pop /= pop.sum()
    users = []
    for u in range(USERS):
        n = int(rng.integers(5, 21))
        pool = cand if u % 3 else rng.choice(len(ids), size=4000, replace=False)
        items = rng.choice(pool, size=n, replace=False, p=pop if u % 3 else None)
        vals = rng.choice([0.5, 1, 2, 2.5, 3, 3.5, 4, 4.5, 5], size=n, p=[.02, .03, .05, .05, .1, .15, .25, .15, .2])
        if u % 25 == 0:
            vals = np.minimum(vals, 3.0)
        users.append({int(ids[i]): float(v) for i, v in zip(items, vals)})
    return users


def main():
    model = joblib.load(ROOT / "streamlit" / "uv_model_deploy.joblib")
    model["ease_weights"] = np.asarray(model["ease_weights"]).astype(np.float16).astype(np.float32)
    users = simulated_users(model, np.random.default_rng(11))
    expected = []
    for ratings in users:
        recs = recommend_uv(model, ratings, n=10)
        expected.append([[int(m), float(p), int(closest_rated(model, ratings, m))]
                         for m, p in zip(recs["movieId"], recs["predicted_rating"])])
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"users": [[[k, v] for k, v in r.items()] for r in users], "expected": expected}),
                   encoding="utf-8")
    print(f"{len(users)} users written to {out}")


if __name__ == "__main__":
    main()
