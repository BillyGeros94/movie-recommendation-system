# Movie Recommender

Rate five films and get ten picks, each with the rating you are predicted to give it. The model was trained on 25.9 million MovieLens ratings and runs entirely in your browser.

**[Open the app → movies.vasilisgerontatis.com](https://movies.vasilisgerontatis.com)**

![Ten recommendations for a visitor who has rated six films](docs/your-ten.png)

Four recommenders are built from scratch here and compared with four simple baselines on the same held-out ratings. The comparison shaped the app:

- **The most accurate model was not a good recommender on its own.** Matrix factorisation predicts ratings best (RMSE 0.770, against 0.850 for user and movie averages), but when it picks ten films from the whole catalogue, a plain most-popular list finds more films people went on to rate highly.
- **Predicting what someone will watch is a different problem from predicting how they will rate it.** The app's hybrid solves both: one model shortlists likely watches, the other ranks them by taste. For new users it beats the most-popular list, with about 50% more hits from five ratings and 80% more from twenty.

## How the app picks

1. **Fold in.** Your ratings place you among the 81,612 users the model learned from, through a small ridge regression. Nothing is retrained.
2. **Shortlist.** EASE, a model of which films are watched together, picks the 30 films you are most likely to watch. Only films you rated 3.5 or more count as evidence.
3. **Rank.** Matrix factorisation orders those 30 by your taste.

All three steps run in JavaScript on your device in under a tenth of a second, after a 10.5 MB model download. Your ratings stay in your browser: there is no account and no server.

The browser engine is a port of the Python model, and every push checks it: 300 simulated users must get the same ten films, in the same order, with the same predicted ratings, from both.

## Results

Every model is scored on the same 5,000 test users (318,303 held-out ratings). Each user's earlier ratings train the models and their later ones test them.

**Predicting ratings, and ordering films the user did watch**

| Model | RMSE | MAE | Precision@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| Random order | – | – | 0.643 | 0.772 |
| Popularity | – | – | 0.705 | 0.814 |
| Item mean | 0.942 | 0.724 | 0.781 | 0.855 |
| User and item averages | 0.850 | 0.643 | 0.781 | 0.855 |
| Content-based | 0.910 | 0.680 | 0.796 | 0.866 |
| User-based collaborative filtering | 0.790 | 0.591 | 0.824 | 0.885 |
| Item-based collaborative filtering | 0.779 | 0.581 | 0.827 | 0.887 |
| **Matrix factorisation** | **0.770** | **0.579** | **0.835** | **0.892** |

Most films people choose to watch are ones they like, so even a random order reaches 0.643 here. Read these columns against the baselines.

**Picking ten films from the whole catalogue** (1,000 of those users)

| Model | Precision@10 | Catalogue covered | Average popularity percentile |
|---|---:|---:|---:|
| Random | 0.004 | 56.6% | 48.7 |
| **Popularity** | **0.116** | 1.2% | 99.9 |
| Item mean | 0.019 | 0.2% | 59.3 |
| User and item averages | 0.029 | 0.2% | 79.9 |
| Content-based | 0.056 | 15.3% | 80.2 |
| User-based collaborative filtering | 0.052 | 4.7% | 69.4 |
| Item-based collaborative filtering | 0.039 | 10.0% | 77.9 |
| Matrix factorisation | 0.041 | 9.1% | 53.8 |

A pick counts only if the user later rated that film 3.5 or more, so a good pick the user never saw counts as a miss. Popularity wins by recommending the same few films to nearly everyone.

**New users, as in the app.** Each of the 1,000 users is rebuilt from only their last few training ratings:

| Ratings given | Precision@10, popularity | Matrix factorisation alone | **Hybrid** | RMSE, hybrid | RMSE, item averages |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.044 | 0.040 | **0.066** | 0.857 | 0.942 |
| 20 | 0.045 | 0.044 | **0.082** | 0.829 | 0.942 |

Two hybrid settings were compared on these same users, so the fairer figures come from 1,000 others: 0.073 and 0.091 for the hybrid, against 0.047 and 0.049 for popularity. These columns cannot be compared with the catalogue table above, because films a user had already rated stay among the candidates here.

Every figure is in [`results/metrics.json`](results/metrics.json).

## The four models

- **Content-based.** A TF-IDF profile of each film's genres and tags, and a profile of each user from what they liked and disliked.
- **User-based collaborative filtering.** What the 50 most similar users thought of a film, after removing how generously each person rates.
- **Item-based collaborative filtering.** What the user thought of similar films, with the 200 strongest neighbours kept for each film.
- **Matrix factorisation.** 50 learned numbers for each user and film, trained with mini-batch gradient descent.

**Choices that mattered**

- **Split by time, per user.** Nobody's future ratings predict their past.
- **Settings chosen on a validation split**, the last eighth of each user's training ratings. The test ratings were kept out, apart from the two hybrid settings above.
- **Filtering until it settles.** Films and users with fewer than 100 ratings are removed in turn until none are left, which keeps 77% of the ratings.
- **Careful with memory.** Similarities are computed in blocks and matrices stay sparse, so 26 million ratings fit on a free Google Colab instance, where the models were trained.

## Limits

- The app recommends from the 2,000 most-rated films. You can rate any of 11,943.
- The data describes active raters and established films, and ends in July 2023.
- The split is per user, not one calendar date, so training can include ratings other people made later.
- The figures come from one run on a sample of users, so small gaps between models should not be over-read.
- The tests reward films people went on to rate. Only a live test could show which list they prefer.

## Run it

Python 3.12 or later.

```bash
pip install -r requirements.txt
pytest tests                          # no dataset needed
python -m http.server 8000 -d web     # the app, at http://localhost:8000
```

To train everything again:

```bash
python tune.py                # optional: repeat the search for the settings
python train.py               # downloads MovieLens, trains, evaluates and saves the models
python src/export_web.py      # turns the hybrid into the files the browser loads
```

The models can also be served over HTTP with FastAPI:

```bash
pip install -r api/requirements.txt
cd api && uvicorn api:app     # documentation at http://localhost:8000/docs
```

## What is where

| Folder | Contents |
|---|---|
| `src/` | The models, the evaluation, the hybrid and the export to the browser |
| `web/` | The app: plain HTML, CSS and JavaScript, hosted on Cloudflare Pages |
| `api/` | The FastAPI service and its models, which hold no user data |
| `models/` | The trained hybrid and the film links the app is built from |
| `results/` | Every evaluation figure and the search for the settings |
| `tests/` | The Python tests and the browser against Python check |
| `notebooks/`, `presentation/` | Data exploration, a walk through the models, and slides |

## Licence and data

The code is under the [MIT License](LICENSE). The ratings are from [MovieLens](https://grouplens.org/datasets/movielens/) (`ml-latest`, July 2023) by GroupLens Research. The data and everything derived from it, including the model files, stay under the MovieLens terms, which do not allow commercial use without permission: see [data/ReadMe.md](data/ReadMe.md).

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872

Posters come from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.
