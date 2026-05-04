"""FastAPI backend for the Netflix-style movie recommender UI.

Endpoints:
  GET  /api/health
  GET  /api/movies/popular?limit=24
  GET  /api/movies/search?q=...&limit=20
  GET  /api/movies/{idx}
  GET  /api/personas
  POST /api/onboarding         -> match a list of liked movieIds to closest persona
  POST /api/recommend          -> top-K recs via SVD/DQN/MAPPO/QMIX/ensemble
  POST /api/explain            -> per-agent contributions for a specific movie

Run:
  uvicorn backend.app:app --reload --port 8000
"""
from __future__ import annotations

import os, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from mrec.config import MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.data.tmdb import load_tmdb
from mrec.env.rec_env import SequentialRecEnv
from mrec.env.multi_rec_env import MultiAgentSeqRecEnv
from mrec.env.personas import PERSONAS, make_seq_persona_set
from mrec.eval.runner import dqn_seq_recs, mappo_seq_recs, qmix_seq_recs, svd_recs, borda_combine

app = FastAPI(title="MARL Movie Recommender", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ STATE
class State:
    proc = None
    embeds = None
    tmdb = None
    movies_meta: pd.DataFrame | None = None
    env = None
    marl_env = None
    dqn = None
    mappo = None
    qmix = None
    persona_vectors: dict[str, np.ndarray] = {}


def _movie_payload(idx: int) -> dict:
    row = State.movies_meta.iloc[idx]
    rec = {
        "idx": int(idx),
        "movieId": int(row["movieId"]),
        "title": row["title"],
        "year": int(row.get("year", 0)) if not pd.isna(row.get("year", 0)) else 0,
        "genres": (row.get("genres") or "").split("|"),
        "avg_rating": float(row.get("avg_rating", 0.0)),
        "n_ratings": int(row.get("n_ratings", 0)),
    }
    # TMDb extras
    if "poster_path" in row.index and isinstance(row["poster_path"], str) and row["poster_path"]:
        rec["poster_url"] = f"https://image.tmdb.org/t/p/w500{row['poster_path']}"
    if "backdrop_path" in row.index and isinstance(row["backdrop_path"], str) and row["backdrop_path"]:
        rec["backdrop_url"] = f"https://image.tmdb.org/t/p/w1280{row['backdrop_path']}"
    if "overview" in row.index:
        rec["overview"] = row.get("overview") or ""
    if "cast" in row.index:
        rec["cast"] = (row.get("cast") or "").split("|") if isinstance(row.get("cast"), str) else []
    if "directors" in row.index:
        rec["directors"] = (row.get("directors") or "").split("|") if isinstance(row.get("directors"), str) else []
    if "tmdb_rating" in row.index:
        rec["tmdb_rating"] = float(row.get("tmdb_rating") or 0.0)
    return rec


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def _onboarding_scores(liked_idx: list[int]) -> list[dict[str, float]]:
    """Heuristic persona routing from the selected warm-start movies.

    This deliberately separates "loyalist" from "follower":
      loyalist  -> concentrated taste / low diversity / decent quality
      follower  -> mainstream popularity + high ratings
    """
    rows = State.movies_meta.iloc[np.asarray(liked_idx)]
    embeds = State.embeds[np.asarray(liked_idx)]

    # Genre concentration: high when the same few tags dominate the selected set.
    genre_counts: dict[str, int] = {}
    total_genre_tags = 0
    for raw in rows["genres"].fillna(""):
        for g in str(raw).split("|"):
            if not g or g == "(no genres listed)":
                continue
            genre_counts[g] = genre_counts.get(g, 0) + 1
            total_genre_tags += 1
    genre_concentration = (
        max(genre_counts.values()) / max(total_genre_tags, 1)
        if genre_counts else 0.0
    )

    # Mainstream popularity: log-normalized ratings count against the full catalog.
    all_nr = np.log1p(State.movies_meta["n_ratings"].fillna(0).to_numpy(dtype=np.float32))
    liked_nr = np.log1p(rows["n_ratings"].fillna(0).to_numpy(dtype=np.float32))
    pop_lo = float(all_nr.min())
    pop_hi = float(all_nr.max())
    popularity = float((liked_nr.mean() - pop_lo) / (pop_hi - pop_lo + 1e-8))
    popularity = _clip01(popularity)

    # Quality uses the existing MovieLens avg_rating signal.
    ratings = rows["avg_rating"].fillna(State.movies_meta["avg_rating"].mean()).to_numpy(dtype=np.float32)
    quality = _clip01(float((ratings.mean() - 2.5) / 2.0))

    # Diversity from average pairwise cosine distance in embedding space.
    diversity = 0.0
    if len(embeds) > 1:
        norms = np.linalg.norm(embeds, axis=1, keepdims=True)
        normed = embeds / np.maximum(norms, 1e-8)
        sims = normed @ normed.T
        iu = np.triu_indices(len(normed), k=1)
        diversity = float(np.mean(1.0 - sims[iu]))
    diversity = _clip01(diversity)

    scores = {
        "explorer": 0.50 * diversity + 0.30 * (1.0 - genre_concentration) + 0.20 * (1.0 - popularity),
        "loyalist": 0.55 * genre_concentration + 0.30 * quality + 0.15 * (1.0 - diversity),
        "follower": 0.50 * popularity + 0.35 * quality + 0.15 * (1.0 - genre_concentration),
        "niche_hunter": 0.60 * (1.0 - popularity) + 0.25 * quality + 0.15 * diversity,
        "mood_switcher": 0.60 * diversity + 0.25 * (1.0 - genre_concentration) + 0.15 * quality,
    }
    out = [{"persona": name, "similarity": round(_clip01(score), 4)} for name, score in scores.items()]
    out.sort(key=lambda s: -s["similarity"])
    return out


@app.on_event("startup")
def boot():
    print("[backend] loading processed data + embeddings…")
    State.proc = load_processed()
    State.embeds = load_embeddings()["Q"]

    movies = State.proc["movies"].copy()
    tmdb = load_tmdb()
    if not tmdb.empty:
        # tmdb is keyed on tmdb_id, ml movies don't carry it directly — use links.csv
        from mrec.config import ML25M_DIR
        links = pd.read_csv(ML25M_DIR / "links.csv")
        links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce")
        movies = movies.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
        movies = movies.merge(
            tmdb[["tmdb_id", "title", "overview", "poster_path", "backdrop_path",
                  "cast", "directors", "tmdb_rating", "tmdb_votes"]].rename(columns={"title": "tmdb_title"}),
            left_on="tmdbId", right_on="tmdb_id", how="left",
        )
    State.movies_meta = movies

    # Build env scaffolds for scoring
    persona_names = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    State.env = SequentialRecEnv(State.proc, movie_embeddings=State.embeds, pool="deep")
    State.marl_env = MultiAgentSeqRecEnv(
        State.proc, State.embeds,
        make_seq_persona_set(persona_names),
        pool="deep",
    )

    # Lazy-load models if present
    import torch
    from mrec.agents.dqn import DQNAgent
    from mrec.agents.mappo import MAPPO
    from mrec.agents.qmix import QMIX

    dqn_path = MODELS_DIR / "dqn.pt"
    if dqn_path.exists():
        State.dqn = DQNAgent(obs_dim=State.env.observation_space.shape[0], n_actions=State.env.action_space.n)
        State.dqn.load(dqn_path)
        State.dqn.eps = 0.0
        print(f"[backend] loaded DQN")

    mappo_path = MODELS_DIR / "mappo.pt"
    if mappo_path.exists():
        State.mappo = MAPPO(
            obs_dim=State.marl_env.obs_dim, state_dim=State.marl_env.state_dim,
            n_actions=State.marl_env.n_actions,
            agent_names=["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"],
        )
        State.mappo.load(str(mappo_path))
        print(f"[backend] loaded MAPPO")

    qmix_path = MODELS_DIR / "qmix.pt"
    if qmix_path.exists():
        State.qmix = QMIX(
            obs_dim=State.marl_env.obs_dim, state_dim=State.marl_env.state_dim,
            n_actions=State.marl_env.n_actions,
            agent_names=["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"],
        )
        State.qmix.load(str(qmix_path))
        print(f"[backend] loaded QMIX")

    # persona vectors from MAPPO actor-output averages (if available)
    State.persona_vectors = _build_persona_vectors()


def _build_persona_vectors() -> dict[str, np.ndarray]:
    """Per-persona taste vectors used for onboarding routing."""
    out: dict[str, np.ndarray] = {}
    embeds = State.embeds
    meta = State.movies_meta
    for name in ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]:
        if name == "explorer":
            idx = meta.index[:100]
        elif name in ("loyalist", "follower"):
            idx = meta.sort_values("avg_rating", ascending=False).index[:100]
        elif name == "niche_hunter":
            idx = meta.sort_values("n_ratings").index[:100]
        else:
            idx = meta.sample(100, random_state=42).index
        v = embeds[np.asarray(idx)].mean(axis=0)
        n = float(np.linalg.norm(v))
        out[name] = (v / n) if n > 0 else v
    return out


# ------------------------------------------------------------------ API
class OnboardingReq(BaseModel):
    liked_idx: list[int]


class RecommendReq(BaseModel):
    watched_idx: list[int]
    model: str = "ensemble"            # 'svd' | 'dqn' | 'mappo' | 'qmix' | 'indep' | 'ensemble'
    persona: str | None = None
    k: int = 24


class ExplainReq(BaseModel):
    watched_idx: list[int]
    target_idx: int


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "n_movies": int(State.proc["n_movies"]) if State.proc else 0,
        "models": {
            "dqn": State.dqn is not None,
            "mappo": State.mappo is not None,
            "qmix": State.qmix is not None,
        },
    }


@app.get("/api/personas")
def personas():
    return [
        {"name": p.name, "color": p.color, "description": p.description}
        for p in PERSONAS.values()
    ]


@app.get("/api/movies/popular")
def popular(
    limit: int = Query(24, ge=1, le=100),
    sample_from: int = Query(400, ge=1, le=5000),
):
    """Return a rotating sample from the popular catalog.

    The onboarding screen should not pin users to the exact same top-N movies
    on every refresh, so we sample from a larger popularity-ranked window.
    """
    ranked = State.movies_meta.sort_values("n_ratings", ascending=False).head(max(limit, sample_from))
    if len(ranked) <= limit:
        df = ranked
    else:
        df = ranked.sample(n=limit)
    return [_movie_payload(i) for i in df["idx"].astype(int)]


@app.get("/api/movies/search")
def search(q: str, limit: int = Query(20, ge=1, le=50)):
    if not q:
        return []
    mask = State.movies_meta["title"].str.contains(q, case=False, na=False, regex=False)
    df = State.movies_meta[mask].sort_values("n_ratings", ascending=False).head(limit)
    return [_movie_payload(i) for i in df["idx"].astype(int)]


@app.get("/api/movies/{idx}")
def movie(idx: int):
    if idx < 0 or idx >= len(State.movies_meta):
        raise HTTPException(404, "movie not found")
    return _movie_payload(idx)


@app.post("/api/onboarding")
def onboarding(req: OnboardingReq):
    if not req.liked_idx:
        raise HTTPException(400, "liked_idx empty")
    sims = _onboarding_scores(req.liked_idx)
    return {"matches": sims, "primary": sims[0]["persona"]}


def _ensemble_scores(watched_idx: list[int], k: int):
    """Run all available scorers and combine via Borda."""
    import numpy as np
    exclude = set(int(x) for x in watched_idx)
    rec_lists: list[list[int]] = []
    contributions: dict[str, list[int]] = {}

    State.env.K = k  # generate k recommendations per episode
    if State.dqn is not None:
        recs, _, _ = dqn_seq_recs(State.env, State.dqn, watched_idx, exclude, k)
        rec_lists.append(recs); contributions["dqn"] = recs
    if State.mappo is not None:
        for name in State.mappo.agent_names:
            recs, _, _ = mappo_seq_recs(State.env, State.mappo, watched_idx, name, exclude, k)
            rec_lists.append(recs); contributions[f"mappo:{name}"] = recs
    if State.qmix is not None:
        for name in State.qmix.agent_names:
            recs, _, _ = qmix_seq_recs(State.env, State.qmix, watched_idx, name, exclude, k)
            rec_lists.append(recs); contributions[f"qmix:{name}"] = recs

    # SVD always available
    P = np.load(pathlib.Path("data/processed/user_embeddings.npy"))   # not needed for cold-start path
    # cold-start: build pseudo-user vec from watched
    if not rec_lists:
        if watched_idx:
            uvec = State.embeds[np.asarray(watched_idx)].mean(axis=0)
            scores = State.embeds @ uvec
            scores[list(exclude)] = -1e9
            recs = np.argsort(-scores)[:k].tolist()
            rec_lists.append(recs); contributions["svd"] = recs
        else:
            recs = State.movies_meta.sort_values("n_ratings", ascending=False).head(k)["idx"].tolist()
            rec_lists.append(recs); contributions["popularity"] = recs

    n_items = len(State.movies_meta)
    rank = np.full(n_items, n_items, dtype=np.float32)
    for sl in rec_lists:
        for r, m in enumerate(sl):
            rank[int(m)] = min(rank[int(m)], r)
    if exclude:
        rank[list(exclude)] = n_items + 1
    order = np.argsort(rank)[:k].tolist()
    return [int(x) for x in order], contributions


@app.post("/api/recommend")
def recommend(req: RecommendReq):
    if req.k < 1 or req.k > 100:
        raise HTTPException(400, "k out of range")
    exclude = set(int(x) for x in req.watched_idx)
    pool = State.env.pool_idx
    contribs: dict[str, list[int]] = {}

    if req.model == "svd":
        if not req.watched_idx:
            recs = State.movies_meta.sort_values("n_ratings", ascending=False).head(req.k)["idx"].astype(int).tolist()
        else:
            uvec = State.embeds[np.asarray(req.watched_idx)].mean(axis=0)
            scores = State.embeds @ uvec
            scores[list(exclude)] = -1e9
            recs = np.argsort(-scores)[: req.k].tolist()
    elif req.model == "dqn" and State.dqn is not None:
        State.env.K = req.k
        recs, _, _ = dqn_seq_recs(State.env, State.dqn, req.watched_idx, exclude, req.k)
    elif req.model == "mappo" and State.mappo is not None:
        State.env.K = req.k
        n_items = len(State.movies_meta)
        persona_lists = []
        for name in State.mappo.agent_names:
            pl, _, _ = mappo_seq_recs(State.env, State.mappo, req.watched_idx, name, exclude, req.k)
            persona_lists.append(pl)
        recs = borda_combine(persona_lists, req.k, n_items, exclude)
    elif req.model == "qmix" and State.qmix is not None:
        State.env.K = req.k
        n_items = len(State.movies_meta)
        persona_lists = []
        for name in State.qmix.agent_names:
            pl, _, _ = qmix_seq_recs(State.env, State.qmix, req.watched_idx, name, exclude, req.k)
            persona_lists.append(pl)
        recs = borda_combine(persona_lists, req.k, n_items, exclude)
    elif req.model == "ensemble":
        recs, contribs = _ensemble_scores(req.watched_idx, req.k)
    else:
        raise HTTPException(400, f"unsupported model={req.model}")

    model_label = {
        "svd": "SVD · matrix factorization",
        "dqn": "DQN · single-agent RL",
        "mappo": "MAPPO · 5-persona team ensemble",
        "qmix": "QMIX · 5-persona team ensemble",
        "ensemble": "Ensemble · all agents",
    }.get(req.model, req.model)

    return {
        "model": req.model,
        "persona": req.persona,
        "model_label": model_label,
        "rows": [
            {"row": "Top picks for you",  "movies": [_movie_payload(i) for i in recs[:12]]},
            {"row": "More you might like", "movies": [_movie_payload(i) for i in recs[12: req.k]]},
        ],
        "contributions": {k: [_movie_payload(i) for i in v[:6]] for k, v in contribs.items()} if contribs else {},
    }


@app.post("/api/explain")
def explain(req: ExplainReq):
    """Return the per-agent score contributing to a specific movie suggestion."""
    out = {"target": _movie_payload(int(req.target_idx)), "agents": []}
    exclude = set(int(x) for x in req.watched_idx)
    State.env.K = 100
    if State.mappo is not None:
        for name in State.mappo.agent_names:
            recs, _, _ = mappo_seq_recs(State.env, State.mappo, req.watched_idx, name, exclude, 100)
            try:
                rank = recs.index(int(req.target_idx)) + 1
            except ValueError:
                rank = None
            out["agents"].append({"persona": name, "rank": rank})
    if State.qmix is not None:
        for name in State.qmix.agent_names:
            recs, _, _ = qmix_seq_recs(State.env, State.qmix, req.watched_idx, name, exclude, 100)
            try:
                rank = recs.index(int(req.target_idx)) + 1
            except ValueError:
                rank = None
            out["agents"].append({"persona": f"qmix-{name}", "rank": rank})
    if State.dqn is not None:
        recs, _, _ = dqn_seq_recs(State.env, State.dqn, req.watched_idx, exclude, 100)
        try:
            rank = recs.index(int(req.target_idx)) + 1
        except ValueError:
            rank = None
        out["agents"].append({"persona": "dqn", "rank": rank})
    return out
