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
    cold_start: bool = False,
    cold_history_max: int = 4,
) -> list[dict]:
    """Build per-user (history, relevant) splits.

    cold_start=True overrides min_history/train_frac to simulate a brand-new user:
      * keep at most ``cold_history_max`` items as history (random from earliest ratings)
      * the rest of the user's ratings >= relevance_cutoff form the relevance set
    This is the regime where MARL methods are *expected* to win, since SVD has
    almost no user history to factorize on.
    """
    rng = np.random.default_rng(seed)
    out = []
    grouped = ratings.sort_values(["userId", "timestamp"]).groupby("userId", sort=False)
    user_ids = list(grouped.groups.keys())
    if max_users is not None and max_users < len(user_ids):
        user_ids = list(rng.choice(user_ids, size=max_users, replace=False))

    for uid in user_ids:
        group = grouped.get_group(uid)

        if cold_start:
            # need at least cold_history_max + min_relevant ratings to form a split
            if len(group) < cold_history_max + min_relevant:
                continue
            train_part = group.iloc[:cold_history_max]
            test_part = group.iloc[cold_history_max:]
        else:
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
