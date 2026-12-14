from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from fold_in import fold_in_user, rank_hybrid, score_new_user

MIN_RATINGS = 5

def search_movies(movies_df: pd.DataFrame, query: str) -> pd.DataFrame:

    # Plain-text match, so brackets and other symbols in a query are safe
    return movies_df[movies_df['title'].str.contains(query, case=False, na=False, regex=False)]

def recommend_uv(model: dict, ratings: dict, n: int = 10) -> pd.DataFrame:

    # Ratings are keyed by movieId. Every searchable movie is in the model
    movie_ids = np.asarray(model['movie_ids'])
    positions = {int(m): i for i, m in enumerate(movie_ids)}
    rated = {int(m): r for m, r in ratings.items() if int(m) in positions}

    if len(rated) < MIN_RATINGS:
        return pd.DataFrame(columns=['movieId', 'title', 'predicted_rating'])

    # One calculation chooses the movies, the other estimates the rating shown with them
    item_indices = np.array([positions[m] for m in rated])
    values = np.array(list(rated.values()))
    ranking = rank_hybrid(model['Q'], model['b_i'], model['global_mean'], item_indices, values, model['candidates'],
                          model['ease_weights'], reg=model['fold_in_reg'], shortlist_size=max(model['shortlist_size'], n),
                          liked_rating=model['liked_rating'])
    top = np.argsort(-ranking, kind='stable')[:n]
    top = top[np.isfinite(ranking[top])]

    b_u, p_u = fold_in_user(model['Q'], model['b_i'], model['global_mean'], item_indices, values, reg=model['fold_in_reg'])
    scores = score_new_user(model['Q'], model['b_i'], model['global_mean'], b_u, p_u)

    return pd.DataFrame({
        'movieId': movie_ids[top],
        'title': np.asarray(model['titles'])[top],
        'predicted_rating': np.clip(scores[top], 0.5, 5.0).round(2)
    })

def closest_rated(model: dict, ratings: dict, movie_id) -> int:

    # The rated film whose 50-number profile points the same way as the recommended film's (cosine similarity).
    # Only films rated 3.5 or more count, unless none are, then all rated films do
    positions = {int(m): i for i, m in enumerate(np.asarray(model['movie_ids']))}
    rated = [int(m) for m in ratings if int(m) in positions]
    liked = [m for m in rated if ratings[m] >= model['liked_rating']] or rated
    Q = np.asarray(model['Q'])
    target = Q[positions[int(movie_id)]]
    others = Q[[positions[m] for m in liked]]
    norms = np.linalg.norm(others, axis=1) * np.linalg.norm(target)
    similarity = others @ target / np.where(norms == 0, 1, norms)
    return liked[int(np.argmax(similarity))]

def next_rating(current, star: int):

    # Tapping a star gives that many stars; tapping it again takes off half; a third tap clears the rating
    if current == star:
        return star - 0.5
    if current == star - 0.5:
        return None
    return float(star)

def nice(title: str) -> tuple[str, str]:

    # MovieLens titles as people write them: "Matrix, The (1999)" -> ("The Matrix", "1999"),
    # without the alternative titles in brackets
    m = re.match(r'^(.*?)\s*\((\d{4})\)\s*$', title)
    if not m:
        return title.strip(), ''
    name, year = m.groups()
    name = re.sub(r'\s*\([^)]*\)', '', name).strip()
    article = re.match(r'^(.*), (The|A|An)$', name)
    if article:
        name = f'{article[2]} {article[1]}'
    return name, year
