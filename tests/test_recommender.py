import numpy as np
import pytest

from recommender import MIN_RATINGS, closest_rated, recommend_uv
from uv_model import UVDecomposition

@pytest.fixture(scope='module')
def hybrid(ratings, movies):
  uv = UVDecomposition(n_factors=4, std=0.1)
  uv.fit(ratings, movies, n_epochs=150, lr=0.02, batch_size=500)
  uv.fit_ease(ratings)
  return {
    'Q': uv.Q, 'b_i': uv.b_i, 'global_mean': uv.global_mean, 'fold_in_reg': uv.fold_in_reg, 'candidates': uv.candidates,
    'ease_weights': uv.ease_weights, 'shortlist_size': uv.shortlist_size, 'liked_rating': uv.liked_rating,
    'movie_ids': uv.movie_ids, 'titles': np.array([uv.titles[int(m)] for m in uv.movie_ids], dtype=object)
  }

def test_likes_and_dislikes_give_different_recommendations(hybrid):
  even_movies = [2, 4, 6, 8, 10]
  liked = recommend_uv(hybrid, {m: 5.0 for m in even_movies})
  disliked = recommend_uv(hybrid, {m: 0.5 for m in even_movies})
  assert not set(liked['movieId']) & set(disliked['movieId'])

def test_rated_movies_are_not_recommended(hybrid):
  ratings = {1: 4.0, 2: 3.0, 3: 5.0, 4: 2.0, 5: 4.5}
  assert not set(ratings) & set(recommend_uv(hybrid, ratings)['movieId'])

def test_too_few_ratings_give_nothing(hybrid):
  assert recommend_uv(hybrid, {m: 4.0 for m in range(1, MIN_RATINGS)}).empty

def test_only_candidates_are_recommended(hybrid):
  allowed = hybrid['candidates'][:20]
  model = {**hybrid, 'candidates': allowed, 'ease_weights': None}
  result = recommend_uv(model, {m: 4.0 for m in range(1, 6)})
  assert set(result['movieId']) <= set(hybrid['movie_ids'][allowed].tolist())

def test_recommendations_come_from_the_shortlist(hybrid):
  model = {**hybrid, 'shortlist_size': 12}
  ratings = {m: 5.0 for m in [2, 4, 6, 8, 10]}
  result = recommend_uv(model, ratings, n=10)
  assert len(result) == 10
  assert not set(ratings) & set(result['movieId'])

def test_all_low_ratings_still_get_recommendations(hybrid):
  assert len(recommend_uv(hybrid, {m: 0.5 for m in [2, 4, 6, 8, 10]})) == 10

def test_numpy_movie_ids_are_accepted(hybrid):
  ratings = {np.int64(m): 4.0 for m in range(1, 6)}
  assert len(recommend_uv(hybrid, ratings)) == 10

def _toy_model():
  # Four films with two-number profiles: 1 and 3 point the same way, 2 and 4 the opposite way
  Q = np.array([[1.0, 0.1], [-1.0, 0.0], [0.9, 0.2], [-0.8, 0.1]])
  return {'Q': Q, 'movie_ids': np.array([1, 2, 3, 4]), 'liked_rating': 3.5}

def test_closest_rated_picks_the_film_with_the_nearest_profile():
  assert closest_rated(_toy_model(), {1: 4.0, 2: 4.0}, 3) == 1
  assert closest_rated(_toy_model(), {1: 4.0, 2: 4.0}, 4) == 2

def test_closest_rated_ignores_disliked_films():
  assert closest_rated(_toy_model(), {1: 1.0, 2: 4.0}, 3) == 2

def test_closest_rated_falls_back_to_all_films_when_none_are_liked():
  assert closest_rated(_toy_model(), {1: 1.0, 2: 2.0}, 3) == 1

def test_closest_rated_is_always_a_rated_film(hybrid):
  ratings = {1: 4.0, 2: 3.0, 3: 5.0, 4: 2.0, 5: 4.5}
  for movie_id in recommend_uv(hybrid, ratings)['movieId']:
    assert closest_rated(hybrid, ratings, movie_id) in ratings
