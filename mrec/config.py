"""Project-wide paths and constants.

All other modules import from here so the project root is resolved once.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
ML25M_DIR = DATA_DIR / "ml-25m"
ML_SMALL_DIR = ROOT / "ml-latest-small"
CACHE_DIR = ROOT / "cache"
TMDB_CACHE_DIR = CACHE_DIR / "tmdb"
ARTIFACTS_DIR = ROOT / "artifacts"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"

PARQUET_DIR = DATA_DIR / "processed"
EMBEDDINGS_FILE = PARQUET_DIR / "movie_embeddings.npy"
USER_EMBEDDINGS_FILE = PARQUET_DIR / "user_embeddings.npy"
MOVIE_INDEX_FILE = PARQUET_DIR / "movie_index.parquet"
USER_INDEX_FILE = PARQUET_DIR / "user_index.parquet"
RATINGS_PARQUET = PARQUET_DIR / "ratings.parquet"
GENRE_MATRIX_FILE = PARQUET_DIR / "genre_matrix.npy"
TMDB_PARQUET = PARQUET_DIR / "tmdb_metadata.parquet"

ML25M_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"

DEFAULT_EMBED_DIM = 64
# Set DEFAULT_TOP_N_DEEP to 60000 (effectively no cap) and DEFAULT_MIN_RATINGS to 5
# to use the full ml-25m catalog. With min_ratings=5 you keep ~28K real movies and
# drop the noisy long tail (~33K movies with <5 ratings each). Use min_ratings=1
# to keep all 62K including the noisy tail.
DEFAULT_TOP_N_DEEP = 60000
DEFAULT_TOP_N_TABULAR = 200
DEFAULT_MIN_RATINGS = 5

EXPECTED_GENRES = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def ensure_dirs() -> None:
    for d in [
        DATA_DIR, ML25M_DIR, CACHE_DIR, TMDB_CACHE_DIR, ARTIFACTS_DIR,
        MODELS_DIR, REPORTS_DIR, PARQUET_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def tmdb_api_key() -> str:
    key = os.environ.get("TMDB_API_KEY", "")
    if not key:
        env_path = ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                line = line.strip()
                if line.startswith("TMDB_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    return key
