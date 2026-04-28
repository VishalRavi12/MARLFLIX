"""Top-level package — also patches Windows OpenMP duplication issue."""
import os

# scipy (MKL) + torch both ship libiomp5md.dll on Windows; we tolerate the
# duplicate to let Q-Learning code and PyTorch coexist in the same process.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
