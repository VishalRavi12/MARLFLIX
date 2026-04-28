"""Step 4: enrich the deep movie pool with TMDb metadata (cached)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd

from mrec.config import ML25M_DIR
from mrec.data.ingest import load_processed
from mrec.data.tmdb import enrich, export_parquet


if __name__ == "__main__":
    proc = load_processed()
    movies = proc["movies"]
    links = pd.read_csv(ML25M_DIR / "links.csv")
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce")
    merged = movies.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
    merged = merged.dropna(subset=["tmdbId"])
    tmdb_ids = merged["tmdbId"].astype(int).tolist()
    print(f"enriching {len(tmdb_ids)} movies (deep pool)")
    fetched = enrich(tmdb_ids, max_workers=12)
    print(f"new fetches: {fetched}")
    export_parquet()
