# Multi-Agent Movie Recommendation System

A human-free movie recommender driven by a council of reinforcement-learning
agents trained on **MovieLens-25M** (25 M ratings, 162 K users, 5 K movies in
the deep pool, 19 genres).

The full pipeline is end-to-end:

  * a custom Gymnasium environment that simulates a user *browsing* a movie
    catalog (WATCH / SKIP / RATE / EXPLORE / REWATCH);
  * five **personas** with distinct reward shaping (Genre Explorer, Actor
    Loyalist, Rating Follower, Hidden-Gem Hunter, Mood Switcher);
  * tabular RL (Q-Learning / SARSA on a top-200 subset) — kept for the
    pedagogical baseline;
  * **DQN** with double-Q updates on the 5 K-movie deep pool;
  * **Independent multi-agent DQN** — the no-coordination baseline;
  * **MAPPO** with a *centralized critic* and parameter-sharing actors;
  * **QMIX** with monotonic value factorization via a hyper-network mixing
    layer;
  * a recommender that fuses every agent's policy into Borda / persona-routed
    / mixture top-K lists;
  * a **FastAPI** backend (`/api/recommend`, `/api/onboarding`, `/api/explain`);
  * a Netflix-style **Next.js + Tailwind** UI with onboarding, hover rows, a
    hero banner, and a *"Why this?"* modal that exposes which agent in the
    council ranked the suggested movie where.

## Quick start

```bash
# 1. python deps
pip install -r requirements.txt

# 2. download ml-25m + ingest the parquet artifacts (one-time)
python scripts/01_download_data.py

# 3. train embeddings (≈10s on a laptop, SVD on the residual matrix)
python scripts/02_train_embeddings.py

# 4. (smoke test) verify env + tiny rollout
python scripts/03_smoke_test.py

# 5. enrich TMDb posters/cast/overview for the deep pool (~3 min, cached)
python scripts/04_enrich_tmdb.py

# 6. train all four RL methods (DQN, Indep-MARL, MAPPO, QMIX) — see scripts/
python scripts/05_train_all.py

# 7. evaluate everything (Hit@K, NDCG@K, MAP, ILD, Coverage, Serendipity)
python scripts/06_run_eval.py --users 1500

# 8. plot the report figures
python scripts/07_make_figures.py
```

## Run the demo (Netflix-style UI)

```bash
# terminal 1 — backend
uvicorn backend.app:app --port 8000 --reload

# terminal 2 — frontend
cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
# open http://localhost:3000
```

## Project layout

```
mrec/                  reusable python package
  config.py            paths and constants
  data/                ml-25m download + parquet ingest, SVD embeddings, TMDb
  env/                 movie_env (single) + multiagent_env (cooperative) + personas
  agents/              dqn.py · mappo.py · qmix.py
  training/            one driver per method
  eval/                metrics, user-split, runner, paired-bootstrap p-values
  recommend/           rank-voting · persona-routing · mixture aggregator
backend/               FastAPI app with /recommend /explain /onboarding
frontend/              Next.js 14 + Tailwind + Framer Motion (Netflix-style)
scripts/               numbered driver scripts (download → train → eval → figures)
notebooks/             original checkpoint notebooks (Q-Learning/SARSA/DQN/MARL)
data/                  raw + processed (gitignored)
artifacts/             figures, training logs, eval tables
models/                trained weights
```

## Methods at a glance

| Method                | Paper                  | Centralization | Parameter-sharing | Cooperation reward |
|-----------------------|------------------------|----------------|-------------------|--------------------|
| Q-Learning / SARSA    | classical              | —              | —                 | none               |
| DQN (single-agent)    | Mnih+ 2015             | —              | —                 | —                  |
| Independent-MARL DQN  | naive baseline         | none           | none              | off                |
| **MAPPO**             | Yu+ 2022               | central critic | actors share weights | coverage + redundancy |
| **QMIX**              | Rashid+ 2018           | mixing network | agents share weights | coverage + redundancy |

The cooperation reward in `mrec/env/multiagent_env.py` adds:
  `+α · 1[movie newly covered by the team] − β · 1[movie redundantly rewatched]`
This is what makes the MARL methods diverge from the independent baseline.

## Dataset

  * **MovieLens-25M** (Harper & Konstan, 2015) — 25 069 095 ratings.
  * **TMDb API** — posters, casts, overviews, directors, runtimes (cached in
    `cache/tmdb_cache.sqlite`, exported to `data/processed/tmdb_metadata.parquet`).

## License

For the EAS546 final project, UB Spring 2026 — Team 10 (Vishal Ravi Muthaiah,
Emmanuel Joseph).
