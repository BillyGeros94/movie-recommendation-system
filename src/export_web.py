"""Export the trained hybrid (models/hybrid.joblib) for the browser app in web/.

The app runs the same maths as src/fold_in.py in JavaScript (web/assets/js/engine.js), so nothing runs on a server.
Writes to web/model/:
  meta.json  settings, the 2,000 candidates (most rated first) and every film: MovieLens id, title, year, TMDB id
  q.f32      film profiles Q, 11,943 x 50, float32, row by row
  bi.f32     film biases b_i, float32
  ease.f16   EASE weights over the candidates, 2,000 x 2,000, float16. Measured on 600 simulated new users: the same
             ten films in the same order as float32 for all of them; dropping small weights changed most lists.
Run from the project folder:  python src/export_web.py
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "model"


# The 35 films whose MovieLens title has no year, by MovieLens id (years from their TMDB pages; the six series TMDB no
# longer lists as films have their first broadcast year)
YEARS = {183837: 2018, 140956: 2018, 156605: 2016, 149334: 2016, 244178: 2022, 244172: 2022, 162414: 2016, 198151: 2022,
         171495: 1980, 267456: 2022, 220380: 2021, 197651: 2019, 221576: 2020, 198157: 2019, 198145: 2019, 165699: 2019,
         212373: 2020, 171749: 2006, 176601: 2011, 204692: 2019, 147250: 1980, 167570: 2016, 169656: 2017, 233953: 2021,
         182723: 2014, 170745: 2017, 218867: 2020, 183855: 2018, 225776: 2021, 261809: 2022, 221548: 2020, 204690: 2019,
         189577: 2018, 195209: 2019, 190017: 2018}
ARTICLES = "The|A|An|Das|Der|Die|La|Le|Les|L'|El|Los|Las|Il|I"


def nice(title: str) -> tuple[str, str]:
    """MovieLens titles as people write them: "Matrix, The (1999)" -> ("The Matrix", "1999"), "Boot, Das" -> "Das Boot"."""
    m = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", title)
    name, year = m.groups() if m else (title, "")
    name = re.sub(r"\s*\([^)]*\)", "", name).strip()
    if "(" not in name:
        name = name.rstrip(") ")  # one title has a stray bracket: "Babies (Bébé(s)) (2010)"
    article = re.match(rf"^(.*), ({ARTICLES})$", name)
    if article:
        name = f"{article[2]}{'' if article[2].endswith(chr(39)) else ' '}{article[1]}"
    return name, year


def build_meta(model: dict, links: pd.DataFrame) -> dict:
    tmdb = dict(zip(links["movieId"].astype(int), links["tmdbId"]))
    films = []
    for movie_id, title in zip(np.asarray(model["movie_ids"]).tolist(), np.asarray(model["titles"]).tolist()):
        name, year = nice(title)
        year = year or str(YEARS.get(int(movie_id), ""))
        t = tmdb.get(int(movie_id))
        films.append([int(movie_id), name, year, int(t) if t is not None and not pd.isna(t) else 0])
    return {
        "k": int(np.asarray(model["Q"]).shape[1]),
        "global_mean": float(model["global_mean"]),
        "reg": float(model["fold_in_reg"]),
        "bias_damping": 5.0,
        "shortlist_size": int(model["shortlist_size"]),
        "liked_rating": float(model["liked_rating"]),
        "candidates": np.asarray(model["candidates"]).astype(int).tolist(),
        "films": films,
    }


def main():
    model = joblib.load(ROOT / "models" / "hybrid.joblib")
    links = pd.read_csv(ROOT / "models" / "links.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meta.json").write_text(json.dumps(build_meta(model, links), ensure_ascii=False, separators=(",", ":")),
                                   encoding="utf-8", newline="\n")
    np.ascontiguousarray(model["Q"], dtype="<f4").tofile(OUT / "q.f32")
    np.ascontiguousarray(model["b_i"], dtype="<f4").tofile(OUT / "bi.f32")
    np.ascontiguousarray(model["ease_weights"], dtype="<f2").tofile(OUT / "ease.f16")
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:10s} {f.stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
