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
from mrec.env.movie_env import MovieRecEnv
from mrec.env.multiagent_env import MultiAgentMovieEnv
from mrec.env.personas import PERSONAS, make_persona_set
from mrec.eval.runner import dqn_recs, mappo_recs, qmix_recs, svd_recs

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
    State.env = MovieRecEnv(State.proc, movie_embeddings=State.embeds, pool="deep")
    State.marl_env = MultiAgentMovieEnv(
        State.proc, State.embeds,
        make_persona_set(["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]),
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
    """For each persona, average the embeddings of movies that persona-as-scorer
    ranks in its top-100. This gives us a 'taste vector' per persona for routing."""
    if State.mappo is None:
        # fallback: use seed movies the persona reward function would prefer
        out: dict[str, np.ndarray] = {}
        embeds = State.embeds
        meta = State.movies_meta
        for name in ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]:
            if name == "explorer":
                idx = meta.index[:100]
            elif name == "loyalist":
                idx = meta.sort_values("avg_rating", ascending=False).index[:100]
            elif name == "follower":
                idx = meta.sort_values("avg_rating", ascending=False).index[:100]
            elif name == "niche_hunter":
                idx = meta.sort_values("n_ratings").index[:100]
            else:
                idx = meta.sample(100, random_state=42).index
            v = embeds[np.asarray(idx)].mean(axis=0)
            n = float(np.linalg.norm(v))
            out[name] = (v / n) if n > 0 else v
        return out

    import torch
    out: dict[str, np.ndarray] = {}
    n = State.env.n_movies
    pool = State.env.pool_idx
    genre_mat = State.env.genre_mat[pool]
    history = np.zeros((n, State.env.embed_dim), dtype=np.float32)
    scalars = np.zeros((n, 6), dtype=np.float32)
    scalars[:, 3] = State.env.avg_ratings[pool] / 5.0
    scalars[:, 4] = State.env.popularity[pool]
    social = np.zeros((n, 4), dtype=np.float32)
    obs = np.concatenate(
        [np.zeros((n, State.env.n_genres), dtype=np.float32), genre_mat, history, scalars, social], axis=1
    ).astype(np.float32)
    for name in State.mappo.agent_names:
        pid = State.mappo.persona_to_idx[name]
        oh = torch.zeros(n, len(State.mappo.agent_names), device=State.mappo.device)
        oh[:, pid] = 1.0
        with torch.no_grad():
            logits = State.mappo.actor(torch.as_tensor(obs, device=State.mappo.device), oh).cpu().numpy()
        watch_score = logits[:, 0] + 0.5 * logits[:, 2]
        top = np.argsort(-watch_score)[:100]
        v = State.embeds[pool[top]].mean(axis=0)
        nrm = float(np.linalg.norm(v))
        out[name] = (v / nrm) if nrm > 0 else v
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
def popular(limit: int = Query(24, ge=1, le=100)):
    df = State.movies_meta.sort_values("n_ratings", ascending=False).head(limit)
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
    user_vec = State.embeds[np.asarray(req.liked_idx)].mean(axis=0)
    n = float(np.linalg.norm(user_vec))
    user_vec = (user_vec / n) if n > 0 else user_vec
    sims = []
    for name, v in State.persona_vectors.items():
        nv = float(np.linalg.norm(v))
        sim = float(np.dot(user_vec, v) / ((np.linalg.norm(user_vec) + 1e-8) * (nv + 1e-8)))
        sims.append({"persona": name, "similarity": sim})
    sims.sort(key=lambda s: -s["similarity"])
    return {"matches": sims, "primary": sims[0]["persona"]}


def _ensemble_scores(watched_idx: list[int], k: int):
    """Run all available scorers and combine via Borda."""
    import numpy as np
    exclude = set(int(x) for x in watched_idx)
    pool = State.env.pool_idx
    rec_lists: list[list[int]] = []
    contributions: dict[str, list[int]] = {}

    if State.dqn is not None:
        recs = dqn_recs(State.env, State.dqn, State.embeds, watched_idx, exclude, k)
        rec_lists.append(recs); contributions["dqn"] = recs
    if State.mappo is not None:
        for name in State.mappo.agent_names:
            recs = mappo_recs(State.marl_env, State.mappo, State.embeds, watched_idx, name, exclude, k)
            rec_lists.append(recs); contributions[f"mappo:{name}"] = recs
    if State.qmix is not None:
        for name in State.qmix.agent_names:
            recs = qmix_recs(State.marl_env, State.qmix, State.embeds, watched_idx, name, exclude, k)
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
        recs = dqn_recs(State.env, State.dqn, State.embeds, req.watched_idx, exclude, req.k)
    elif req.model == "mappo" and State.mappo is not None:
        persona = req.persona or State.mappo.agent_names[0]
        recs = mappo_recs(State.marl_env, State.mappo, State.embeds, req.watched_idx, persona, exclude, req.k)
    elif req.model == "qmix" and State.qmix is not None:
        persona = req.persona or State.qmix.agent_names[0]
        recs = qmix_recs(State.marl_env, State.qmix, State.embeds, req.watched_idx, persona, exclude, req.k)
    elif req.model == "ensemble":
        recs, contribs = _ensemble_scores(req.watched_idx, req.k)
    else:
        raise HTTPException(400, f"unsupported model={req.model}")

    return {
        "model": req.model,
        "persona": req.persona,
        "rows": [
            {"row": "Top picks for you",         "movies": [_movie_payload(i) for i in recs[:12]]},
            {"row": "More you might like",        "movies": [_movie_payload(i) for i in recs[12: req.k]]},
        ],
        "contributions": {k: [_movie_payload(i) for i in v[:6]] for k, v in contribs.items()} if contribs else {},
    }


@app.post("/api/explain")
def explain(req: ExplainReq):
    """Return the per-agent score contributing to a specific movie suggestion."""
    out = {"target": _movie_payload(int(req.target_idx)), "agents": []}
    exclude = set(int(x) for x in req.watched_idx)
    if State.mappo is not None:
        for name in State.mappo.agent_names:
            recs = mappo_recs(State.marl_env, State.mappo, State.embeds, req.watched_idx, name, exclude, 100)
            try:
                rank = recs.index(int(req.target_idx)) + 1
            except ValueError:
                rank = None
            out["agents"].append({"persona": name, "rank": rank})
    if State.qmix is not None:
        for name in State.qmix.agent_names:
            recs = qmix_recs(State.marl_env, State.qmix, State.embeds, req.watched_idx, name, exclude, 100)
            try:
                rank = recs.index(int(req.target_idx)) + 1
            except ValueError:
                rank = None
            out["agents"].append({"persona": f"qmix-{name}", "rank": rank})
    if State.dqn is not None:
        recs = dqn_recs(State.env, State.dqn, State.embeds, req.watched_idx, exclude, 100)
        try:
            rank = recs.index(int(req.target_idx)) + 1
        except ValueError:
            rank = None
        out["agents"].append({"persona": "dqn", "rank": rank})
    return out
