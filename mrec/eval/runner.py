"""Run the full evaluation grid:

  models    = [random, popularity, svd, dqn, indep_marl, mappo, qmix]
  K-values  = [5, 10, 20]
  metrics   = HitRate, Precision, Recall, NDCG, MAP, ILD, Serendipity, Coverage

Per-user metrics + mean/std + paired bootstrap p-values vs. svd baseline.
Saves a long-form parquet for downstream plots.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.eval.metrics import (
    catalog_coverage, evaluate_user
)
from mrec.eval.split import build_eval_users


def _user_vec(embeds: np.ndarray, watched: list[int]) -> np.ndarray:
    if not watched:
        return np.zeros(embeds.shape[1], dtype=np.float32)
    v = embeds[np.asarray(watched)].mean(axis=0)
    n = float(np.linalg.norm(v))
    return (v / n) if n > 0 else v


def _user_genre_pref(genre_mat: np.ndarray, watched: list[int]) -> np.ndarray:
    """Aggregate the user's watched-movie genres into a normalized preference
    vector. Mirrors how MovieRecEnv._blend_pref evolves the agent's prefs at
    training time, so synthetic eval-time states match the training distribution."""
    n_genres = genre_mat.shape[1]
    if not watched:
        return np.zeros(n_genres, dtype=np.float32)
    v = genre_mat[np.asarray(watched)].mean(axis=0).astype(np.float32)
    mx = float(v.max())
    return (v / mx) if mx > 0 else v


def random_recs(rng: np.random.Generator, n_items: int, exclude: set[int], k: int) -> list[int]:
    pool = [i for i in range(n_items) if i not in exclude]
    rng.shuffle(pool)
    return pool[:k]


def popularity_recs(popularity: np.ndarray, exclude: set[int], k: int) -> list[int]:
    order = np.argsort(-popularity)
    out = [int(i) for i in order if int(i) not in exclude]
    return out[:k]


def svd_recs(P, Q, mu, bu, bi, uidx: int, exclude: set[int], k: int) -> list[int]:
    if uidx < P.shape[0]:
        scores = mu + bu[uidx] + bi + Q @ P[uidx]
    else:
        scores = mu + bi
    scores = scores.copy()
    if exclude:
        scores[list(exclude)] = -1e9
    return np.argsort(-scores)[:k].tolist()


def dqn_recs(env, agent, embeds, watched: list[int], exclude: set[int], k: int) -> list[int]:
    """Score every movie via Q(WATCH) using a synthetic obs whose history-embed
    encodes the user's watched movies."""
    import torch
    user_vec = _user_vec(embeds, watched)
    user_gpref = _user_genre_pref(env.genre_mat, watched)
    n = env.n_movies
    pool = env.pool_idx
    genre_mat = env.genre_mat[pool]
    genre_pref = np.tile(user_gpref, (n, 1)).astype(np.float32)
    history = np.tile(user_vec.astype(np.float32), (n, 1)) if env.embed_dim else np.zeros((n, 0), dtype=np.float32)
    scalars = np.zeros((n, 6), dtype=np.float32)
    scalars[:, 3] = env.avg_ratings[pool] / 5.0
    scalars[:, 4] = env.popularity[pool]
    scalars[:, 5] = 1.0 if watched else 0.0           # rewatch_avail
    obs = np.concatenate([genre_pref, genre_mat, history, scalars], axis=1).astype(np.float32)
    with torch.no_grad():
        q = agent.online(torch.as_tensor(obs, device=agent.device)).cpu().numpy()
    score = q[:, 0] + 0.5 * q[:, 2]
    if exclude:
        # exclude indices are global movie idx (== pool idx since pool is contiguous when mask=all)
        # for DQN we score over pool_idx so map exclude into pool positions
        idx_to_pos = {int(p): i for i, p in enumerate(pool)}
        for e in exclude:
            pos = idx_to_pos.get(int(e))
            if pos is not None:
                score[pos] = -1e9
    top_pos = np.argsort(-score)[:k]
    return [int(pool[p]) for p in top_pos]


def mappo_recs(env, mappo, embeds, watched: list[int], persona: str, exclude: set[int], k: int) -> list[int]:
    """Use the *actor's* WATCH-action probability under each candidate state as the score."""
    import torch
    user_vec = _user_vec(embeds, watched)
    user_gpref = _user_genre_pref(env.genre_mat, watched)
    n = env.n_movies
    pool = env.pool_idx
    genre_mat = env.genre_mat[pool]
    genre_pref = np.tile(user_gpref, (n, 1)).astype(np.float32)
    history = np.tile(user_vec.astype(np.float32), (n, 1)) if env.embed_dim else np.zeros((n, 0), dtype=np.float32)
    scalars = np.zeros((n, 6), dtype=np.float32)
    scalars[:, 3] = env.avg_ratings[pool] / 5.0
    scalars[:, 4] = env.popularity[pool]
    scalars[:, 5] = 1.0 if watched else 0.0
    social = np.zeros((n, 4), dtype=np.float32)
    obs = np.concatenate([genre_pref, genre_mat, history, scalars, social], axis=1).astype(np.float32)
    pid = mappo.persona_to_idx[persona]
    oh = torch.zeros(n, len(mappo.agent_names), device=mappo.device)
    oh[:, pid] = 1.0
    with torch.no_grad():
        logits = mappo.actor(torch.as_tensor(obs, device=mappo.device), oh).cpu().numpy()
    # score = softmax probability of WATCH (action 0) + 0.5 * RATE_HIGH (action 2)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = probs / probs.sum(axis=1, keepdims=True)
    score = probs[:, 0] + 0.5 * probs[:, 2]
    if exclude:
        idx_to_pos = {int(p): i for i, p in enumerate(pool)}
        for e in exclude:
            pos = idx_to_pos.get(int(e))
            if pos is not None:
                score[pos] = -1e9
    top_pos = np.argsort(-score)[:k]
    return [int(pool[p]) for p in top_pos]


def qmix_recs(env, qmix_agent, embeds, watched: list[int], persona: str, exclude: set[int], k: int) -> list[int]:
    import torch
    user_vec = _user_vec(embeds, watched)
    user_gpref = _user_genre_pref(env.genre_mat, watched)
    n = env.n_movies
    pool = env.pool_idx
    genre_mat = env.genre_mat[pool]
    genre_pref = np.tile(user_gpref, (n, 1)).astype(np.float32)
    history = np.tile(user_vec.astype(np.float32), (n, 1)) if env.embed_dim else np.zeros((n, 0), dtype=np.float32)
    scalars = np.zeros((n, 6), dtype=np.float32)
    scalars[:, 3] = env.avg_ratings[pool] / 5.0
    scalars[:, 4] = env.popularity[pool]
    scalars[:, 5] = 1.0 if watched else 0.0
    social = np.zeros((n, 4), dtype=np.float32)
    obs = np.concatenate([genre_pref, genre_mat, history, scalars, social], axis=1).astype(np.float32)
    pid = qmix_agent.persona_to_idx[persona]
    oh = torch.zeros(n, qmix_agent.n_agents, device=qmix_agent.device)
    oh[:, pid] = 1.0
    with torch.no_grad():
        q = qmix_agent.q(torch.as_tensor(obs, device=qmix_agent.device), oh).cpu().numpy()
    score = q[:, 0] + 0.5 * q[:, 2]   # Q(WATCH) + 0.5*Q(RATE_HIGH)
    if exclude:
        idx_to_pos = {int(p): i for i, p in enumerate(pool)}
        for e in exclude:
            pos = idx_to_pos.get(int(e))
            if pos is not None:
                score[pos] = -1e9
    top_pos = np.argsort(-score)[:k]
    return [int(pool[p]) for p in top_pos]


# ------------------------------------------------------------------ sequential RL rec functions

def dqn_seq_recs(seq_env, agent, watched: list[int], exclude: set[int], k: int,
                 seed: int | None = None):
    """Run a greedy DQN sequential episode. Returns (recs, episode_reward, components)."""
    obs, _ = seq_env.reset(seed=seed, options={"watched": watched, "exclude": list(exclude)})
    recs: list[int] = []
    info: dict = {}
    done = False
    while not done and len(recs) < k:
        action = agent.act_greedy(obs)
        obs, _, done, _, info = seq_env.step(action)
        recs = info["recommended"]
    return recs[:k], info.get("episode_reward", 0.0), info.get("reward_components", {})


def qmix_seq_recs(seq_env, qmix_agent, watched: list[int], persona: str,
                  exclude: set[int], k: int, seed: int | None = None):
    """Run QMIX greedy policy in the sequential env for one persona. Returns (recs, episode_reward, components)."""
    import torch
    pid = qmix_agent.persona_to_idx[persona]
    obs, _ = seq_env.reset(seed=seed, options={"watched": watched, "exclude": list(exclude)})
    recs: list[int] = []
    info: dict = {}
    done = False
    while not done and len(recs) < k:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=qmix_agent.device).unsqueeze(0)
        oh = torch.zeros(1, qmix_agent.n_agents, device=qmix_agent.device)
        oh[0, pid] = 1.0
        with torch.no_grad():
            q_vals = qmix_agent.q(obs_t, oh).squeeze(0).cpu().numpy()
        action = int(np.argmax(q_vals))
        obs, _, done, _, info = seq_env.step(action)
        recs = info["recommended"]
    return recs[:k], info.get("episode_reward", 0.0), info.get("reward_components", {})


def mappo_seq_recs(seq_env, mappo, watched: list[int], persona: str,
                   exclude: set[int], k: int, seed: int | None = None):
    """Run MAPPO greedy actor in the sequential env for one persona. Returns (recs, episode_reward, components)."""
    obs, _ = seq_env.reset(seed=seed, options={"watched": watched, "exclude": list(exclude)})
    recs: list[int] = []
    info: dict = {}
    done = False
    while not done and len(recs) < k:
        action, _ = mappo.act(obs, persona, sample=False)
        obs, _, done, _, info = seq_env.step(action)
        recs = info["recommended"]
    return recs[:k], info.get("episode_reward", 0.0), info.get("reward_components", {})


def role_qmix_seq_recs(seq_env, role_qmix, watched: list[int],
                       exclude: set[int], k: int, seed: int | None = None):
    """Run RoleQMIX joint Q_tot policy in the sequential env. Returns (recs, episode_reward, components)."""
    obs, _ = seq_env.reset(seed=seed, options={"watched": watched, "exclude": list(exclude)})
    recs: list[int] = []
    info: dict = {}
    done = False
    while not done and len(recs) < k:
        action = role_qmix.select_action(obs)
        obs, _, done, _, info = seq_env.step(action)
        recs = info["recommended"]
    return recs[:k], info.get("episode_reward", 0.0), info.get("reward_components", {})


def candidate_hit_diag(
    seq_env,
    action_fn,
    watched: list[int],
    exclude: set[int],
    relevant: set[int],
    k: int,
    seed: int | None = None,
) -> dict:
    """Run one sequential episode and track whether relevant items appear in
    the candidate slate at each step, before the agent acts.

    action_fn: callable(obs) -> int

    Returns dict with:
        candidate_hit_rate   -- fraction of steps where >=1 relevant item was in the slate
        candidate_recall     -- fraction of relevant items that appeared in any slate
        steps_with_hit       -- raw count of steps with >=1 relevant candidate
        total_steps          -- K steps taken
        relevant_seen        -- number of distinct relevant items that appeared in any slate
        n_relevant           -- total relevant items for this user
    """
    obs, _ = seq_env.reset(seed=seed, options={"watched": watched, "exclude": list(exclude)})
    recs: list[int] = []
    done = False
    steps_with_hit = 0
    total_steps = 0
    relevant_seen: set[int] = set()

    while not done and len(recs) < k:
        candidates = set(int(c) for c in seq_env._candidates)
        hits = candidates & relevant
        if hits:
            steps_with_hit += 1
            relevant_seen |= hits
        total_steps += 1

        action = action_fn(obs)
        obs, _, done, _, info = seq_env.step(action)
        recs = info.get("recommended", recs)

    n_relevant = max(len(relevant), 1)
    return {
        "candidate_hit_rate": steps_with_hit / max(total_steps, 1),
        "candidate_recall":   len(relevant_seen) / n_relevant,
        "steps_with_hit":     steps_with_hit,
        "total_steps":        total_steps,
        "relevant_seen":      len(relevant_seen),
        "n_relevant":         len(relevant),
    }


def static_episode_reward(recs: list[int], user_genre_pref: np.ndarray,
                          genre_mat: np.ndarray, avg_ratings: np.ndarray,
                          popularity: np.ndarray, embeds: np.ndarray):
    """Compute mixed-reward episode stats for static models (SVD, popularity, random).
    Returns (episode_reward, mean_components)."""
    from mrec.env.reward import compute_list_reward
    return compute_list_reward(recs, user_genre_pref, genre_mat, avg_ratings, popularity, embeds)


# ------------------------------------------------------------------ MARL ensemble (Borda over personas)
def borda_combine(score_lists: list[list[int]], k: int, n_items: int, exclude: set[int]) -> list[int]:
    rank = np.full(n_items, n_items, dtype=np.float32)
    for sl in score_lists:
        for r, m in enumerate(sl):
            rank[int(m)] = min(rank[int(m)], r)
    rank[list(exclude)] = n_items + 1
    order = np.argsort(rank)
    return [int(x) for x in order[:k]]


def evaluate_grid(
    eval_users: list[dict],
    n_items: int,
    embeds: np.ndarray,
    popularity: np.ndarray,
    rec_funcs: dict[str, callable],
    ks: list[int] = (5, 10, 20),
    seed: int = 0,
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(seed)
    for u in tqdm(eval_users, desc="eval"):
        for model_name, fn in rec_funcs.items():
            recs = fn(u, max(ks))
            for k in ks:
                m = evaluate_user(recs, u["relevant"], embeds, popularity, k=k)
                m["model"] = model_name
                m["k"] = k
                m["user_id"] = u["user_id"]
                rows.append(m)
    df = pd.DataFrame(rows)
    return df


def paired_bootstrap_pvalue(a: np.ndarray, b: np.ndarray, n_resamples: int = 5000, seed: int = 0) -> float:
    """Two-sided paired bootstrap p-value testing mean(a) > mean(b)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = a - b
    obs = float(diffs.mean())
    if obs == 0:
        return 1.0
    samples = rng.choice(diffs, size=(n_resamples, n), replace=True).mean(axis=1)
    if obs > 0:
        p = float(np.mean(samples <= 0))
    else:
        p = float(np.mean(samples >= 0))
    return min(2 * p, 1.0)
