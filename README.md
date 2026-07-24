# Anime Hybrid Recommender System

Sistem rekomendasi anime berbasis **Hybrid** (Content-Based Filtering + Collaborative Filtering) menggunakan dataset MyAnimeList 2020.

## Overview

Project ini dibuat untuk tujuan pembelajaran sistem rekomendasi. Sistem menggabungkan dua pendekatan:
- **Content-Based Filtering (CBF)**: Menggunakan fitur konten anime (synopsis, genres, studios, source, rating, type) dengan TF-IDF, Vectorize, Feature Group dan One-Hot Encoding, lalu mengatur bobot setiap fitur kemudian menggabungkannya lalu menghitung cosine similarity-nya.
- **Collaborative Filtering (CF)**: Model SVD dilatih dengan library Surprise menggunakan subsample data user rating.

## Arsitektur
```
User Input (Guest Mode)
├── Pilih anime favorit dari dropdown
│
├── CBF: Cari anime mirip berdasarkan konten
│
├── CF: Fans-based approach
│   └── Cari user lain yang suka anime sama → lihat anime apa yang mereka juga suka
│
└── Hybrid: Weighted average (alpha) dari skor CBF dan CF
```


## Dataset
MyAnimeList 2020 - <https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020>

Subsample dilakukan dengan mengambil maksimal ~652 rating per anime untuk menjaga representasi setiap anime.

## Model

### CBF
- **Features**: Synopsis, Genres, Studios, Source, Rating (usia), Type
- **Weight manual**: Synopsis (0.50), Genres (0.30), Studios (0.05), Source (0.05), Rating (0.05), Type (0.05)
- **Similarity**: Cosine Similarity pada combined weighted matrix

### CF
- **Algorithm**: SVD (Singular Value Decomposition) dari library Surprise
- **Training**: Pada subsample 5 juta rating dengan skala 1-10
- **Reader**: Rating scale (1, 10)

## Cara Menjalankan

```bash
# 1. Install dependencies
uv sync

# 2. Pastikan model dan data sudah ada di folder model/ dan data/processed/

# 3. Jalankan Streamlit
uv run streamlit run src/app.py
```
