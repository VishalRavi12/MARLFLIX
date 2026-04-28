"""Recommendation metrics: HitRate@K, NDCG@K, MAP@K, catalog coverage, ILD."""
from __future__ import annotations

import math

import numpy as np


def hit_rate(recommended: list[int], relevant: set[int]) -> float:
    return float(any(int(r) in relevant for r in recommended))


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(1 for r in recommended[:k] if int(r) in relevant)
    return hits / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for r in recommended[:k] if int(r) in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for i, r in enumerate(recommended[:k]):
        if int(r) in relevant:
            dcg += 1.0 / math.log2(i + 2)
    n_rel = min(len(relevant), k)
    if n_rel == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel))
    return dcg / idcg


def map_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for i, r in enumerate(recommended[:k]):
        if int(r) in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(relevant), k)


def catalog_coverage(all_recs: list[list[int]], n_items: int) -> float:
    seen = set()
    for recs in all_recs:
        seen.update(int(x) for x in recs)
    return len(seen) / max(n_items, 1)


def intra_list_diversity(recs: list[int], embeds: np.ndarray) -> float:
    """1 - mean pairwise cosine similarity within a recommended list."""
    if len(recs) < 2:
        return 0.0
    V = embeds[np.asarray(recs, dtype=np.int64)]
    norms = np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
    Vn = V / norms
    sim = Vn @ Vn.T
    np.fill_diagonal(sim, 0.0)
    n = len(recs)
    mean_sim = sim.sum() / (n * (n - 1))
    return float(1.0 - mean_sim)


def serendipity(recs: list[int], relevant: set[int], popularity: np.ndarray, k: int = 10) -> float:
    """Fraction of top-K recs that are both *relevant* and *unpopular*."""
    if not relevant:
        return 0.0
    pop = popularity
    median_pop = float(np.median(pop))
    s = 0
    for r in recs[:k]:
        if int(r) in relevant and pop[int(r)] < median_pop:
            s += 1
    return s / k


def evaluate_user(rec_list: list[int], relevant: set[int], embeds: np.ndarray, popularity: np.ndarray, k: int = 10) -> dict:
    return {
        "hit": hit_rate(rec_list[:k], relevant),
        f"precision@{k}": precision_at_k(rec_list, relevant, k),
        f"recall@{k}": recall_at_k(rec_list, relevant, k),
        f"ndcg@{k}": ndcg_at_k(rec_list, relevant, k),
        f"map@{k}": map_at_k(rec_list, relevant, k),
        "ild": intra_list_diversity(rec_list[:k], embeds),
        "serendipity": serendipity(rec_list, relevant, popularity, k=k),
    }
