"""Turn trained policies into top-K movie recommendations.

Three modes are supported:

  rank_voting:    each agent ranks movies by a score (Q-value, logits, or
                  embedding similarity), we average the *ranks* (Borda) and
                  return the top-K.
  persona_route:  match an incoming user to the closest persona via cosine
                  similarity on their warm-start vector, then return *that*
                  agent's top-K. Cleanest persona-routing.
  mixture:        soft-mix of rank_voting and persona_route via a temperature
                  controlled by the user's affinity gap.

All modes work for DQN, MAPPO, QMIX, or pure-embedding (SVD) baselines —
they all reduce to "score every movie for this state" + a slate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _borda_ranks(scores: dict[str, np.ndarray]) -> np.ndarray:
    """Average rank across agents — small rank = good."""
    ranks = []
    for v in scores.values():
        order = np.argsort(-v)            # descending
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        ranks.append(rank)
    return np.mean(np.stack(ranks, axis=0), axis=0)


@dataclass
class RecResult:
    movie_indices: np.ndarray
    scores: np.ndarray
    explanation: dict      # which agent contributed how much


class Recommender:
    def __init__(
        self,
        movie_embeddings: np.ndarray,
        movie_meta,                              # pandas.DataFrame
        agent_scorers: dict[str, callable] | None = None,
        persona_vectors: dict[str, np.ndarray] | None = None,
        mode: str = "mixture",
    ):
        self.embeds = movie_embeddings
        self.meta = movie_meta
        self.agent_scorers = agent_scorers or {}
        self.persona_vectors = persona_vectors or {}
        self.mode = mode

    # ------------------------------------------------------------------ utils
    def _candidate_mask(self, watched: set[int]) -> np.ndarray:
        mask = np.ones(len(self.embeds), dtype=bool)
        if watched:
            mask[list(watched)] = False
        return mask

    def _user_vec(self, watched_idx: list[int]) -> np.ndarray:
        if not watched_idx:
            return np.zeros(self.embeds.shape[1], dtype=np.float32)
        v = self.embeds[np.asarray(watched_idx)].mean(axis=0)
        n = float(np.linalg.norm(v))
        return (v / n) if n > 0 else v

    def _closest_persona(self, user_vec: np.ndarray) -> tuple[str, float]:
        if not self.persona_vectors:
            return ("", 0.0)
        best_name, best_sim = "", -1.0
        for name, pv in self.persona_vectors.items():
            n = float(np.linalg.norm(pv))
            if n == 0:
                continue
            sim = float(np.dot(user_vec, pv) / (np.linalg.norm(user_vec) * n + 1e-8))
            if sim > best_sim:
                best_name, best_sim = name, sim
        return best_name, best_sim

    # -------------------------------------------------------------- inference
    def recommend(self, watched_idx: list[int], k: int = 10, exclude: set[int] | None = None) -> RecResult:
        exclude = (exclude or set()) | set(int(x) for x in watched_idx)
        cand_mask = self._candidate_mask(exclude)
        user_vec = self._user_vec(watched_idx)

        # 1. compute per-agent scores over all movies
        scores: dict[str, np.ndarray] = {}
        for name, scorer in self.agent_scorers.items():
            s = scorer(user_vec, watched_idx)            # (n_movies,)
            scores[name] = s
        if not scores:
            scores["embed"] = self.embeds @ user_vec     # SVD fallback

        for s in scores.values():
            s[~cand_mask] = -1e9

        # 2. combine
        if self.mode == "rank_voting":
            agg = -_borda_ranks(scores)
            best_persona = ""
        elif self.mode == "persona_route":
            best_persona, _ = self._closest_persona(user_vec)
            agg = scores.get(best_persona, next(iter(scores.values())))
        elif self.mode == "mixture":
            best_persona, sim = self._closest_persona(user_vec)
            mix = -_borda_ranks(scores)
            if best_persona and best_persona in scores:
                routed = scores[best_persona]
                # softmax mixing weight from similarity
                w = float(np.clip((sim + 1) / 2, 0.0, 1.0))
                # normalize the two signals to comparable scales
                z_routed = (routed - routed[cand_mask].mean()) / (routed[cand_mask].std() + 1e-6)
                z_mix    = (mix - mix[cand_mask].mean()) / (mix[cand_mask].std() + 1e-6)
                agg = w * z_routed + (1 - w) * z_mix
            else:
                agg = mix
        else:
            raise ValueError(f"unknown mode {self.mode!r}")

        agg[~cand_mask] = -1e9
        topk = np.argsort(-agg)[:k]
        return RecResult(
            movie_indices=topk,
            scores=agg[topk].astype(np.float32),
            explanation={
                "mode": self.mode,
                "matched_persona": best_persona,
                "n_watched": len(watched_idx),
                "per_agent_top": {n: int(np.argmax(s)) for n, s in scores.items()},
            },
        )


# ---------------------------------------------------------------- scorer factories
def make_embed_scorer(embeds: np.ndarray) -> callable:
    """Cosine-similarity-style scorer baseline (SVD)."""
    def _score(user_vec: np.ndarray, _watched):
        if np.linalg.norm(user_vec) == 0:
            return np.zeros(len(embeds), dtype=np.float32)
        return embeds @ user_vec
    return _score


def make_dqn_scorer(env, agent, embed_dim: int):
    """Score every movie by the Q-value of WATCH from a state where that movie
    is the current candidate. Run a single batched forward pass."""
    import torch
    device = agent.device

    def _score(user_vec: np.ndarray, watched):
        # build a synthetic obs per movie: genre prefs (zeros), movie genres,
        # history embed = user_vec, scalars (zeros).
        n = env.n_movies
        genre_mat = env.genre_mat[env.pool_idx]
        genre_pref = np.tile(np.zeros(env.n_genres, dtype=np.float32), (n, 1))
        history = np.tile(user_vec.astype(np.float32), (n, 1)) if embed_dim else np.zeros((n, 0), dtype=np.float32)
        scalars = np.tile(np.array([0.0, 0.0, 0.5,
                                     0.0, 0.5, 0.0], dtype=np.float32), (n, 1))
        # fill avg_rating + popularity scalars with real values per candidate
        scalars[:, 3] = env.avg_ratings[env.pool_idx] / 5.0
        scalars[:, 4] = env.popularity[env.pool_idx]
        obs = np.concatenate([genre_pref, genre_mat, history, scalars], axis=1).astype(np.float32)
        with torch.no_grad():
            t = torch.as_tensor(obs, device=device)
            q = agent.online(t).cpu().numpy()
        # score = Q(WATCH) + 0.5 * Q(RATE_HIGH) so high-quality picks bubble up
        return q[:, 0] + 0.5 * q[:, 2]

    return _score
