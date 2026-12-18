"""Look up every film's TMDB poster path once, for the browser app: web/data/posters.json, {movieId: "/path.jpg"}.

The browser then loads posters straight from image.tmdb.org, so the TMDB key is never sent to a visitor. Runs in the
"posters" GitHub Actions workflow with the key as the TMDB_API_KEY secret; the key is never printed.
A film whose lookup fails keeps the path it had before, so a bad run cannot blank the posters.
Run from the project folder:  TMDB_API_KEY=... python src/fetch_posters.py
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "web" / "model" / "meta.json"
OUT = ROOT / "web" / "data" / "posters.json"
URL = "https://api.themoviedb.org/3/movie/{}"


def poster_path(session: requests.Session, key: str, tmdb_id: int):
    """The poster path for one TMDB film, None if it has none, or the string "error" if the lookup failed."""
    for attempt in range(4):
        try:
            r = session.get(URL.format(tmdb_id), params={"api_key": key}, timeout=10)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429:
            time.sleep(float(r.headers.get("Retry-After", 2 ** attempt)))
            continue
        if r.status_code == 404:
            return None
        if r.ok:
            return r.json().get("poster_path")
        time.sleep(2 ** attempt)
    return "error"


def merge(old: dict, found: dict) -> dict:
    """New paths win; a failed lookup keeps the old path; a film TMDB has no poster for is dropped."""
    out = {}
    for movie_id, path in found.items():
        if path == "error":
            if movie_id in old:
                out[movie_id] = old[movie_id]
        elif path:
            out[movie_id] = path
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def main():
    key = os.environ.get("TMDB_API_KEY")
    if not key:
        sys.exit("TMDB_API_KEY is not set")
    films = [(str(f[0]), f[3]) for f in json.loads(META.read_text(encoding="utf-8"))["films"] if f[3]]
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    session = requests.Session()
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(lambda f: poster_path(session, key, f[1]), films))
    found = {movie_id: p for (movie_id, _), p in zip(films, paths)}
    posters = merge(old, found)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(posters, separators=(",", ":")), encoding="utf-8", newline="\n")
    failed = sum(p == "error" for p in paths)
    print(f"{len(posters)} posters for {len(films)} films; {failed} lookups failed")
    if failed > len(films) // 10:
        sys.exit("more than 10% of lookups failed")


if __name__ == "__main__":
    main()
