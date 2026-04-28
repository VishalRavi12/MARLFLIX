"""Step 2: train movie + user embeddings via SVD on the residual matrix."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from mrec.config import DEFAULT_EMBED_DIM
from mrec.data.ingest import load_processed
from mrec.data.embeddings import train_and_save

if __name__ == "__main__":
    proc = load_processed()
    print(f"loaded {proc['n_movies']:,} movies, {len(proc['ratings']):,} ratings")
    out = train_and_save(proc, dim=DEFAULT_EMBED_DIM)
    print("done — Q:", out["Q"].shape, " P:", out["P"].shape)
