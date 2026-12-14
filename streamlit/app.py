"""Movie Recommender: rate five films and get ten recommendations from a matrix factorisation model.

Three pages: Rate (the most rated films, or search), For you (the ten picks) and Method (how they are picked).
Run locally from the project folder:  streamlit run streamlit/app.py
"""
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

import ui
from recommender import MIN_RATINGS, closest_rated, next_rating, nice, recommend_uv, search_movies

HERE = Path(__file__).parent
st.set_page_config(page_title="Movie Recommender", page_icon=str(HERE / "assets" / "favicon.png"), layout="wide")

# -------------------------
# Configuration
# -------------------------

TMDB_BASE_URL = "https://api.themoviedb.org/3/movie/"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w342"
WALL_SIZE = 32      # the most rated films, offered to rate first
WALL_STEP = 10      # how many of them show at a time
SEARCH_LIMIT = 8

# Posters are optional, so the app also runs without a TMDB key
try:
    TMDB_API_KEY = st.secrets.get("TMDB_API_KEY")
except Exception:
    TMDB_API_KEY = None

# -------------------------
# Load model and data
# -------------------------

@st.cache_resource
def load_model():
    return joblib.load(HERE / "uv_model_deploy.joblib")

@st.cache_resource
def load_links():
    return pd.read_csv(HERE / "links.csv")

model = load_model()
links_df = load_links()

# Only movies the model knows can be searched and rated
movies_df = pd.DataFrame({"movieId": model["movie_ids"], "title": model["titles"]})
titles_by_id = dict(zip(movies_df["movieId"].astype(int).tolist(), movies_df["title"].tolist()))
# The candidates are the films the picker draws from, most rated first
popular = [int(model["movie_ids"][i]) for i in model["candidates"]]
popularity = {m: rank for rank, m in enumerate(popular)}

# -------------------------
# Poster fetching
# -------------------------

@st.cache_data
def get_poster(movie_id):
    if not TMDB_API_KEY:
        return None
    row = links_df[links_df["movieId"] == movie_id]
    if row.empty or pd.isna(row["tmdbId"].iloc[0]):
        return None
    tmdb_id = int(row["tmdbId"].iloc[0])
    try:
        response = requests.get(f"{TMDB_BASE_URL}{tmdb_id}", params={"api_key": TMDB_API_KEY}, timeout=5)
        path = response.json().get("poster_path")
        return f"{TMDB_IMG_BASE}{path}" if path else None
    except Exception:
        return None

# -------------------------
# State
# -------------------------

st.session_state.setdefault("ratings", {})      # movieId -> rating, 0.5 to 5
st.session_state.setdefault("shown", WALL_STEP)  # how many of the most rated films the list shows
ratings = st.session_state.ratings


def rate(movie_id, star):
    value = next_rating(ratings.get(movie_id), star)
    if value is None:
        ratings.pop(movie_id, None)
    else:
        ratings[movie_id] = value


def remove(movie_id):
    ratings.pop(movie_id, None)


def clear_query():
    st.session_state.query = ""


def show_more():
    st.session_state.shown = min(WALL_SIZE, st.session_state.shown + WALL_STEP)


def start_over():
    ratings.clear()


def title_of(movie_id):
    return nice(titles_by_id[int(movie_id)])


def poster(movie_id):
    url = get_poster(movie_id)
    return (f'<img src="{url}" alt="">', "") if url else ("", " blank")


def stars(movie_id, where):
    """Five star buttons. Their keys carry each star's state (on, half, off), which the styles colour."""
    value = ratings.get(movie_id, 0)
    with st.container(key=f"stars-{where}-{movie_id}", horizontal=True, gap=None):
        for star in range(1, 6):
            state = "on" if value >= star else "half" if value >= star - 0.5 else "off"
            st.button("★", key=f"star-{state}-{where}-{movie_id}-{star}", on_click=rate, args=(movie_id, star))


def film_rows(where, ids):
    """One row per film: number, poster, title, year and stars. The poster is grey and the title an outline until the
    film is rated; hovering a row (on a computer) raises the poster behind the title."""
    for i, movie_id in enumerate(ids):
        name, year = title_of(movie_id)
        img, blank = poster(movie_id)
        on = " on" if movie_id in ratings else ""
        with st.container(key=f"row-{where}-{movie_id}", horizontal=True, gap=None):
            ui.html(f'<div class="film{on}"><span class="no">{i + 1:02d}</span><div class="thumb">{img}</div>'
                    f'<div class="tt">{escape(name)}</div><span class="yr">{year}</span>'
                    f'<div class="pv{blank}" aria-hidden="true">{img}</div></div>')
            stars(movie_id, where)

# -------------------------
# Pages
# -------------------------

def rate_page():
    st.set_page_config(page_title="Movie Recommender · Rate five films")
    count = len(ratings)
    ui.top_bar(PAGES, "Rate", count)
    ui.html('<section class="hero"><h1 class="big">Rate five.</h1><div class="hero-row">'
            '<p class="lead">Rate films you know and the model finds ten more. Posters stay grey until you rate them. '
            'Tap the same star again for a half, a third time to clear.</p>'
            f'<div class="counter{" done" if count >= MIN_RATINGS else ""}"><b>{min(count, MIN_RATINGS):02d}</b>'
            '<span class="mono">/ 05 rated</span></div></div></section>')

    if ratings:
        with st.container(key="rated", horizontal=True, gap=None):
            ui.html('<p class="mono">Rated</p>')
            for movie_id, value in ratings.items():
                with st.container(key=f"chip-{movie_id}", horizontal=True, gap=None, width="content"):
                    ui.html(f'<span class="chip">{escape(title_of(movie_id)[0])}<b>{value:.1f}</b></span>')
                    st.button("×", key=f"rm-{movie_id}", on_click=remove, args=(movie_id,),
                              help=f"Remove {title_of(movie_id)[0]}")
            if count >= MIN_RATINGS:
                with st.container(key="go", width="content"):
                    st.page_link(PAGES["For you"], label="See your ten →")

    with st.container(key="search", horizontal=True, gap=None):
        ui.html('<p class="mono search-label"><span class="acc">//</span> Search</p>')
        with st.container(key="searchbox"):
            query = st.text_input("Search films", placeholder="Title or year, e.g. Heat", key="query",
                                  label_visibility="collapsed").strip()
        ui.html(f'<p class="mono search-hint">{SEARCH_LIMIT} most rated matches</p>')

    if query:
        hits = search_movies(movies_df, query)
        ids = sorted(hits["movieId"].astype(int), key=lambda m: popularity.get(m, len(popular)))
        more = f" · showing the {SEARCH_LIMIT} most rated" if len(ids) > SEARCH_LIMIT else ""
        with st.container(key="listhead", horizontal=True):
            ui.html(f'<p class="mono">(01) {len(ids)} match{"" if len(ids) == 1 else "es"} for “{escape(query)}”{more}</p>')
            st.button("Clear search ×", key="clearq", on_click=clear_query)
        if not ids:
            ui.html('<p class="empty">No film matches. Try a word from the title or the year.</p>')
        film_rows("s", ids[:SEARCH_LIMIT])
    else:
        shown = st.session_state.shown
        ui.html(f'<div class="list-head"><p class="mono">(01) Most rated · {shown} of {WALL_SIZE}</p>'
                '<p class="mono">Most rated first</p></div>')
        film_rows("w", popular[:shown])
        if shown < WALL_SIZE:
            st.button(f"Show {min(WALL_STEP, WALL_SIZE - shown)} more ↓", key="more", on_click=show_more)
    ui.foot()


def for_you():
    st.set_page_config(page_title="Movie Recommender · Your ten")
    count = len(ratings)
    ui.top_bar(PAGES, "For you", count)
    left = MIN_RATINGS - count
    if left > 0:
        ui.html('<section class="hero"><h1 class="big">Your ten.</h1><div class="hero-row">'
                f'<p class="lead">Rate {"one more film" if left == 1 else f"{left} more films"} first. The model needs '
                'five ratings to place you among its users.</p></div></section>')
        with st.container(key="actions", horizontal=True):
            st.page_link(PAGES["Rate"], label="Rate films →")
        ui.foot()
        return

    key = tuple(sorted(ratings.items()))
    if st.session_state.get("recs_for") != key:
        recs = recommend_uv(model, ratings, n=10)
        recs["because"] = [closest_rated(model, ratings, m) for m in recs["movieId"]]
        st.session_state.recs, st.session_state.recs_for = recs, key
    recs = st.session_state.recs

    mine = " · ".join(f"{escape(title_of(m)[0])} {v:g}" for m, v in ratings.items())
    rows = []
    for i, row in enumerate(recs.itertuples()):
        name, year = title_of(row.movieId)
        because, _ = title_of(row.because)
        img, blank = poster(row.movieId)
        rows.append(f'<div class="rec"><div class="pv{blank}" aria-hidden="true">{img}</div><span class="no">{i + 1:02d}</span>'
                    f'<div class="thumb">{img}</div><div class="body"><div class="tt">{escape(name)}</div>'
                    f'<p class="mono meta"><span class="yr2">{year} </span>↳ <span>closest to {escape(because)}</span></p></div>'
                    f'<div class="score"><b>{row.predicted_rating:.2f}</b><p class="mono">Predicted</p></div></div>')
    ui.html('<section class="hero"><h1 class="big">Your ten.</h1><div class="hero-row">'
            '<p class="lead">Best match first. The number is the rating the model expects you to give; each pick names '
            'the film you rated that sits closest to it.</p>'
            f'<p class="mono mine">From your ratings<br><span>{mine}</span></p></div></section>'
            f'<section aria-label="Your ten films">{"".join(rows)}</section>')
    with st.container(key="actions", horizontal=True):
        st.page_link(PAGES["Rate"], label="Rate more →")
        st.button("Start over", key="restart", on_click=start_over)
    ui.foot()


def method():
    st.set_page_config(page_title="Movie Recommender · Method")
    ui.top_bar(PAGES, "Method", len(ratings))
    ui.html('<section class="hero"><h1 class="big">Method.</h1><div class="hero-row">'
            '<p class="lead">The model learned taste from 81,612 MovieLens users. You are not one of them, so it places '
            'you among them from your ratings, then picks.</p></div></section>'
            '<div class="list-head"><p class="mono">(01) Three steps</p></div>'
            '<section class="steps" aria-label="Three steps">'
            '<div><p class="mono acc">01 · Fold you in</p><h3>Your ratings become 50 numbers</h3>'
            '<p>Every film already has a 50-number taste profile from matrix factorisation. Your ratings are solved '
            'against those profiles to give you one too, without retraining.</p></div>'
            f'<div><p class="mono acc">02 · Shortlist</p><h3>{len(popular):,} films narrowed to {model["shortlist_size"]}</h3>'
            '<p>An item-to-item model (EASE) looks at the films you rated 3.5 or more and scores the '
            f'{len(popular):,} most rated films by how often they go together.</p></div>'
            '<div><p class="mono acc">03 · Rank</p><h3>Ten picks, each with a rating</h3>'
            '<p>The shortlist is ranked and the top ten shown. The predicted rating beside each comes from your '
            '50-number profile; "closest to" names your rated film with the most similar profile.</p></div></section>'
            '<div class="list-head"><p class="mono">(02) The numbers</p></div>'
            '<div class="nums">'
            '<div><b>0.770</b><span>rating error (RMSE), against 0.850 for the baseline</span></div>'
            '<div><b>25.9M</b><span>ratings kept of 33.8M, after dropping rarely rated films and rare raters</span></div>'
            f'<div><b>{len(movies_df):,}</b><span>films, rated by 81,612 users</span></div>'
            '<div><b>97.34%</b><span>of the user-by-film grid is empty</span></div></div>'
            '<section class="two">'
            '<div><p class="mono" style="margin-bottom:10px">The honest part</p><p>For a user\'s top ten, none of the four '
            'models beat simply showing the most popular films. The EASE hybrid did beat it for new users, which is who '
            'this app serves, so it is the one used here.</p></div>'
            '<div><p class="mono" style="margin-bottom:10px">How it was tested</p><p>Each user\'s ratings were split by '
            'date: the first 80% to learn from (20,721,823 ratings), the last 20% to test on (5,220,954). The model '
            'never saw the future.</p></div></section>')
    ui.foot()


PAGES = {
    "Rate": st.Page(rate_page, title="Rate", default=True),
    "For you": st.Page(for_you, title="For you", url_path="for-you"),
    "Method": st.Page(method, title="Method", url_path="method"),
}
ui.apply()
st.navigation(list(PAGES.values()), position="hidden").run()
