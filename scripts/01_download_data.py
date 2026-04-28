"""Step 1: download ml-25m + run the parquet ingest."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from mrec.config import ML25M_DIR
from mrec.data.download import download_ml25m
from mrec.data.ingest import ingest_ml25m

if __name__ == "__main__":
    path = download_ml25m()
    summary = ingest_ml25m(path)
    print("ingest summary:", summary)
