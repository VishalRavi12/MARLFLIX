"""User-level chronological train/test split for evaluation.

For each user: sort by timestamp, keep TRAIN_FRAC at the start as 'history',
and treat the remaining ratings >= RELEVANCE_CUTOFF as the relevance set.
Users without enough relevant items are dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_eval_users(
    ratings: pd.DataFrame,
    train_frac: float = 0.7,
    relevance_cutoff: float = 4.0,
    min_history: int = 20,
    min_relevant: int = 5,
    max_users: int | None = None,
    seed: int = 0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    grouped = ratings.sort_values(["userId", "timestamp"]).groupby("userId", sort=False)
    user_ids = list(grouped.groups.keys())
    if max_users is not None and max_users < len(user_ids):
        user_ids = list(rng.choice(user_ids, size=max_users, replace=False))

    for uid in user_ids:
        group = grouped.get_group(uid)
        if len(group) < min_history:
            continue
        split = int(len(group) * train_frac)
        train_part = group.iloc[:split]
        test_part = group.iloc[split:]
        history = set(int(x) for x in train_part["idx"].values)
        relevant = set(int(x) for x in test_part[test_part["rating"] >= relevance_cutoff]["idx"].values)
        if len(relevant) < min_relevant:
            continue
        out.append({
            "user_id": int(uid),
            "uidx": int(group.iloc[0]["uidx"]),
            "watched": history,
            "relevant": relevant,
        })
    return out
