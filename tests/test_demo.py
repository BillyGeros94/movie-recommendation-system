import numpy as np
import pandas as pd
import pytest

from recommender import MIN_RATINGS, closest_rated, next_rating, nice, recommend_uv, search_movies
from uv_model import UVDecomposition

@pytest.fixture(scope='module')
def demo_model(ratings, movies):
  uv = UVDecomposition(n_factors=4, std=0.1)
  uv.fit(ratings, movies, n_epochs=150, lr=0.02, batch_size=500)
  uv.fit_ease(ratings)
  return {
    'Q': uv.Q, 'b_i': uv.b_i, 'global_mean': uv.global_mean, 'fold_in_reg': uv.fold_in_reg, 'candidates': uv.candidates,
    'ease_weights': uv.ease_weights, 'shortlist_size': uv.shortlist_size, 'liked_rating': uv.liked_rating,
    'movie_ids': uv.movie_ids, 'titles': np.array([uv.titles[int(m)] for m in uv.movie_ids], dtype=object)
  }

@pytest.mark.parametrize('query', ['(', '(1995', '*batteries', '[', 'Toy Story ('])
def test_search_treats_symbols_as_text(query):
  movies = pd.DataFrame({'movieId': [1], 'title': ['Toy Story (1995)']})
  search_movies(movies, query)

def test_search_matches_brackets_literally():
  movies = pd.DataFrame({'movieId': [1, 2], 'title': ['Toy Story (1995)', 'Heat (1995']})
  assert search_movies(movies, 'story (1995').movieId.tolist() == [1]

def test_likes_and_dislikes_give_different_recommendations(demo_model):
  even_movies = [2, 4, 6, 8, 10]
  liked = recommend_uv(demo_model, {m: 5.0 for m in even_movies})
  disliked = recommend_uv(demo_model, {m: 0.5 for m in even_movies})
  assert not set(liked['movieId']) & set(disliked['movieId'])

def test_rated_movies_are_not_recommended(demo_model):
  ratings = {1: 4.0, 2: 3.0, 3: 5.0, 4: 2.0, 5: 4.5}
  assert not set(ratings) & set(recommend_uv(demo_model, ratings)['movieId'])

def test_too_few_ratings_give_nothing(demo_model):
  assert recommend_uv(demo_model, {m: 4.0 for m in range(1, MIN_RATINGS)}).empty

def test_only_candidates_are_recommended(demo_model):
  allowed = demo_model['candidates'][:20]
  model = {**demo_model, 'candidates': allowed, 'ease_weights': None}
  result = recommend_uv(model, {m: 4.0 for m in range(1, 6)})
  assert set(result['movieId']) <= set(demo_model['movie_ids'][allowed].tolist())

def test_recommendations_come_from_the_shortlist(demo_model):
  model = {**demo_model, 'shortlist_size': 12}
  ratings = {m: 5.0 for m in [2, 4, 6, 8, 10]}
  result = recommend_uv(model, ratings, n=10)
  assert len(result) == 10
  assert not set(ratings) & set(result['movieId'])

def test_all_low_ratings_still_get_recommendations(demo_model):
  assert len(recommend_uv(demo_model, {m: 0.5 for m in [2, 4, 6, 8, 10]})) == 10

def test_numpy_movie_ids_are_accepted(demo_model):
  ratings = {np.int64(m): 4.0 for m in range(1, 6)}
  assert len(recommend_uv(demo_model, ratings)) == 10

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

def test_closest_rated_is_always_a_rated_film(demo_model):
  ratings = {1: 4.0, 2: 3.0, 3: 5.0, 4: 2.0, 5: 4.5}
  for movie_id in recommend_uv(demo_model, ratings)['movieId']:
    assert closest_rated(demo_model, ratings, movie_id) in ratings

@pytest.mark.parametrize('current, star, expected', [
  (None, 4, 4.0), (2.0, 4, 4.0), (4.0, 4, 3.5), (3.5, 4, None), (4.5, 4, 4.0), (1.0, 1, 0.5), (0.5, 1, None), (5.0, 3, 3.0)
])
def test_star_taps_cycle_full_half_clear(current, star, expected):
  assert next_rating(current, star) == expected

@pytest.mark.parametrize('title, expected', [
  ('Matrix, The (1999)', ('The Matrix', '1999')),
  ('Raiders of the Lost Ark (Indiana Jones and the Raiders of the Lost Ark) (1981)', ('Raiders of the Lost Ark', '1981')),
  ('Amelie (Fabuleux destin d\'Amélie Poulain, Le) (2001)', ('Amelie', '2001')),
  ('Heat (1995)', ('Heat', '1995')),
  ('No year here', ('No year here', ''))
])
def test_nice_titles(title, expected):
  assert nice(title) == expected
