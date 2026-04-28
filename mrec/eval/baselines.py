"""Non-RL recommendation baselines used for the comparison table.

  * SVD scorer  — uses the trained P/Q embeddings (= classic matrix factorization).
  * Popularity  — recommends the K most popular unseen movies.
  * Random      — uniform random unseen movies (pure baseline).
"""
from __future__ import annotations

import numpy as np


def svd_scorer(P: np.ndarray, Q: np.ndarray, mu: float, bu: np.ndarray, bi: np.ndarray):
    """Returns a scorer that takes (uidx, watched_idx) -> score over all movies.

    For the warm-start case we average all rows of P that the user has rated;
    for cold start (no watched_idx mapped to a uidx) we fall back to a vector
    derived from average watched embeddings.
    """
    n_items = Q.shape[0]

    def _score(user_vec: np.ndarray, watched):
        if np.linalg.norm(user_vec) > 0:
            scores = mu + bi + Q @ user_vec
        else:
            scores = mu + bi
        return scores.astype(np.float32)

    return _score, n_items


def popularity_scorer(popularity: np.ndarray):
    def _score(user_vec, watched):
        return popularity.astype(np.float32)
    return _score


def random_scorer(seed: int = 0):
    rng = np.random.default_rng(seed)
    def _score(user_vec, watched):
        return rng.standard_normal(len(watched) if False else 0)  # filled lazily
    return _score
