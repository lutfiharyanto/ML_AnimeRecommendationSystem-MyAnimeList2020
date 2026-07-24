# Anime Hybrid Recommender System

A **Hybrid** anime recommendation system (combining Content-Based Filtering and Collaborative Filtering) utilizing the MyAnimeList 2020 dataset.

## Overview

This project was developed for educational purposes regarding recommendation systems. The system integrates two approaches:
- **Content-Based Filtering (CBF)**: Utilizes anime content features (synopsis, genres, studios, source, rating, type) via TF-IDF, vectorization, feature grouping, and One-Hot Encoding; it assigns weights to each feature, combines them, and calculates cosine similarity.
- **Collaborative Filtering (CF)**: An SVD model trained using the Surprise library on a subsample of user rating data.

## Architecture
```
User Input (Guest Mode)
├── Select favorite anime from dropdown
│
├── CBF: Find similar anime based on content
│
├── CF: Fans-based approach
│   └── Find other users who like the same anime → see what other anime they like
│
└── Hybrid: Weighted average (alpha) of CBF and CF scores
```


## Dataset
MyAnimeList 2020 - <https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020>

Subsampling was performed by taking a maximum of ~652 ratings per anime to maintain representation for each title. ## Model

### CBF
- **Features**: Synopsis, Genres, Studios, Source, Rating (age), Type
- **Manual weights**: Synopsis (0.50), Genres (0.30), Studios (0.05), Source (0.05), Rating (0.05), Type (0.05)
- **Similarity**: Cosine Similarity on the combined weighted matrix

### CF
- **Algorithm**: SVD (Singular Value Decomposition) from the Surprise library
- **Training**: On a subsample of 5 million ratings (scale 1–10)
- **Reader**: Rating scale (1, 10)

## How to Run

```bash
# 1. Install dependencies
uv sync

# 2. Ensure the model and data are present in the model/ and data/processed/ folders

# 3. Run Streamlit
uv run streamlit run src/app.py
```
