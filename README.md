# Anime Content-Based Recommender System

A content-based anime recommendation system built on the MyAnimeList 2020 dataset. The system recommends anime similar to the titles a guest selects, using weighted content features and cosine similarity.

## Overview

The recommender uses **Content-Based Filtering (CBF)** only:

- Anime metadata (synopsis, genres, age rating, and type) is vectorized with TF-IDF and One-Hot Encoding.
- Each feature group is multiplied by a manual weight, then the groups are concatenated into a single matrix.
- Recommendations are ranked by cosine similarity against the selected favorites.

Collaborative Filtering and the SVD model were removed from the project because they were not part of the shipped recommendation flow. The legacy rating files may still exist in `data/`, but nothing in the application reads them.

## Architecture

```
Guest input
└── Select one or more favorite anime
    │
    ├── CBF: precomputed cosine similarity matrix
    │   └── top candidates per favorite
    │
    └── Aggregate raw similarity (mean)
        └── exclude selected favorites → top-N results
```

## Dataset

MyAnimeList 2020: <https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020>

The content-based pipeline uses two tables:

- `anime.csv` — metadata such as genres, studios, source, rating, and type (the pipeline uses genres, rating, and type; studios and source are display-only)
- `anime_with_synopsis.csv` — synopsis per anime

## Model

### Features and weights

| Feature | Weight |
| --- | --- |
| Synopsis | 0.5556 |
| Genres | 0.3333 |
| Rating (age) | 0.0556 |
| Type | 0.0556 |

The weights are not all equal because not every field carries the same amount of relevant signal. Synopsis and genres describe what an anime is about, while age rating and type are supporting signals. The values are the original `0.50 / 0.30 / 0.05 / 0.05` rescaled to sum to 1.0; cosine similarity is scale-invariant, so only the ratios matter.

### Preprocessing

1. Select `MAL_ID`, `Name`, `Genres`, `Type`, `Studios`, `Source`, and `Rating` from `anime.csv`. `Studios` and `Source` are kept raw for UI display and are never vectorized.
2. Merge `Synopsis` from `anime_with_synopsis.csv` on `MAL_ID`.
3. Drop pseudo-values in `Genres`, `Type`, and `Rating`, then drop rows without a synopsis.
4. Normalize text: lowercase, remove punctuation and stopwords, then lemmatize.

`Studios` and `Source` are intentionally excluded from the vector: 37.6% of studio values and 20.3% of source values are placeholders, and at weight 0.05 they changed the top-1 recommendation for only 0.5% of titles. See `notebooks/00_EDA.ipynb`.

These steps run in `notebooks/01_Preprocessing.ipynb`, which writes `data/processed/anime_cleaned.csv`.

### Vectorization and similarity

- TF-IDF for synopsis (up to 5,000 features, unigrams and bigrams) and genres (100 features).
- One-Hot Encoding for age rating and type.
- Weighted concatenation of every feature group.
- Cosine similarity over the combined matrix, stored as `float32` (~0.96 GB) to halve the artifact size.

These steps run in `notebooks/02_ContentBased.ipynb`, which writes `model/CBFmodel.pkl`.

The resulting matrix and anime metadata are stored in `model/CBFmodel.pkl`, which is what the application loads at runtime.

### Recommendation logic

`CBFmodel.recommend(fav_ids, top_n=20, candidate_pool=30, exclude_favorites=True)`:

1. Takes the top `candidate_pool` neighbors for each selected favorite.
2. Aggregates candidates by the **mean of their raw cosine similarity**. Scores are not normalized or re-weighted, so the feature weights stay exactly as built and strong matches are not inflated into weak ones.
3. Removes the selected favorites from the result when `exclude_favorites` is `True`.
4. Returns the top `top_n` rows with `MAL_ID`, `Name`, `Genres`, `Type`, `Studios`, `Source`, `Synopsis`, and `score`.

Empty or invalid input returns an empty DataFrame with the same columns, so callers always get a consistent shape.

## How to Run

```bash
# 1. Install dependencies
uv sync

# 2. Make sure model/CBFmodel.pkl exists
#    (it is not tracked by Git because *.pkl is ignored)

# 3. Run the Streamlit app
uv run streamlit run src/app.py
```

To rebuild the artifact from scratch, download the dataset into `data/raw/`, then run:

1. `notebooks/01_Preprocessing.ipynb` → produces `data/processed/anime_cleaned.csv`
2. `notebooks/02_ContentBased.ipynb` → produces `model/CBFmodel.pkl`

## Project Structure

```
.
├── data/
│   ├── raw/                 # Kaggle CSVs (ignored by Git)
│   └── processed/           # Cleaned anime metadata (ignored by Git)
├── model/
│   ├── CBFmodel.py          # Loads the artifact and ranks recommendations
│   └── CBFmodel.pkl         # Cosine matrix + anime metadata (ignored by Git)
├── notebooks/
│   ├── 00_EDA.ipynb
│   ├── 01_Preprocessing.ipynb
│   └── 02_ContentBased.ipynb
├── src/
│   └── app.py               # Streamlit UI
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.12 (see `.python-version`)
- Around 1 GB of free RAM to load `model/CBFmodel.pkl` (the artifact itself is ~0.96 GB, stored as `float32`)

## Limitations

- **No personalization**: recommendations are based only on the selected favorites, not on user history.
- **Cold start**: the guest must choose at least one anime.
- **Content similarity only**: scores reflect metadata and synopsis similarity, not popularity or community ratings.
- **Display-only metadata**: `Studios` and `Source` are shown in the UI but do not contribute to the similarity score, because their placeholder values outweighed their signal.
- **Fixed weights**: feature weights are manual and applied when the artifact is built; changing them requires rebuilding the matrix.
