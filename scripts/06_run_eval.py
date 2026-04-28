"""Step 6: run the full evaluation grid against a held-out user split.

Models compared:
    random, popularity, svd, dqn, mappo (per-persona + ensemble), qmix (per-persona + ensemble)

Outputs:
    artifacts/eval_long.parquet       per-(user, model, k) metric rows
    artifacts/eval_summary.csv        mean/std table
    artifacts/eval_pvalues.csv        paired bootstrap p-values vs SVD baseline
    artifacts/eval_summary.json       JSON dump for the report
"""
from __future__ import annotations

import json
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.eval.metrics import catalog_coverage
from mrec.eval.runner import (
    borda_combine, dqn_recs, mappo_recs, popularity_recs, qmix_recs, random_recs, svd_recs,
    paired_bootstrap_pvalue,
)
from mrec.eval.split import build_eval_users
from mrec.env.movie_env import MovieRecEnv
from mrec.env.multiagent_env import MultiAgentMovieEnv
from mrec.env.personas import make_persona_set


def main(max_users: int = 1500, k_values=(5, 10, 20), cold_start: bool = False, suffix: str | None = None):
    proc = load_processed()
    emb = load_embeddings()
    embeds = emb["Q"]
    P, mu, bu, bi = emb["P"], emb["mu"], emb["bu"], emb["bi"]
    n_items = proc["n_movies"]
    popularity = (proc["movies"]["n_ratings"].to_numpy() / proc["movies"]["n_ratings"].max()).astype(np.float32)

    label = "cold-start" if cold_start else "warm-start"
    print(f"loading evaluation users (max {max_users}, mode={label}) …")
    users = build_eval_users(proc["ratings"], max_users=max_users, cold_start=cold_start)
    print(f"  -> {len(users)} eligible users")
    if suffix is None:
        suffix = "_coldstart" if cold_start else ""

    env = MovieRecEnv(proc, movie_embeddings=embeds, pool="deep")
    marl_env = MultiAgentMovieEnv(
        proc, embeds,
        make_persona_set(["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]),
        pool="deep",
    )

    # load models if present
    import torch
    from mrec.agents.dqn import DQNAgent
    from mrec.agents.mappo import MAPPO
    from mrec.agents.qmix import QMIX

    dqn = None
    if (MODELS_DIR / "dqn.pt").exists():
        dqn = DQNAgent(env.observation_space.shape[0], env.action_space.n)
        dqn.load(MODELS_DIR / "dqn.pt")
        dqn.eps = 0.0

    mappo = None
    if (MODELS_DIR / "mappo.pt").exists():
        mappo = MAPPO(
            obs_dim=marl_env.obs_dim, state_dim=marl_env.state_dim,
            n_actions=marl_env.n_actions,
            agent_names=["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"],
        )
        mappo.load(str(MODELS_DIR / "mappo.pt"))

    qmix = None
    if (MODELS_DIR / "qmix.pt").exists():
        qmix = QMIX(
            obs_dim=marl_env.obs_dim, state_dim=marl_env.state_dim,
            n_actions=marl_env.n_actions,
            agent_names=["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"],
        )
        qmix.load(str(MODELS_DIR / "qmix.pt"))
        qmix.eps = 0.0

    rng = np.random.default_rng(0)
    K_MAX = max(k_values)

    rows = []
    coverage_per_model: dict[str, list[list[int]]] = {}

    from mrec.eval.metrics import evaluate_user

    print("scoring …")
    for ui, u in enumerate(users):
        watched = list(u["watched"])
        relevant = u["relevant"]
        # ---- recommendations from each model
        recs_random = random_recs(rng, n_items, set(watched), K_MAX)
        recs_pop    = popularity_recs(popularity, set(watched), K_MAX)
        recs_svd    = svd_recs(P, embeds, mu, bu, bi, u["uidx"], set(watched), K_MAX)

        per_model = {
            "random": recs_random,
            "popularity": recs_pop,
            "svd": recs_svd,
        }

        if dqn is not None:
            per_model["dqn"] = dqn_recs(env, dqn, embeds, watched, set(watched), K_MAX)

        if mappo is not None:
            persona_lists = {
                p: mappo_recs(marl_env, mappo, embeds, watched, p, set(watched), K_MAX)
                for p in mappo.agent_names
            }
            for p, recs in persona_lists.items():
                per_model[f"mappo:{p}"] = recs
            per_model["mappo:ensemble"] = borda_combine(list(persona_lists.values()), K_MAX, n_items, set(watched))

        if qmix is not None:
            persona_lists = {
                p: qmix_recs(marl_env, qmix, embeds, watched, p, set(watched), K_MAX)
                for p in qmix.agent_names
            }
            for p, recs in persona_lists.items():
                per_model[f"qmix:{p}"] = recs
            per_model["qmix:ensemble"] = borda_combine(list(persona_lists.values()), K_MAX, n_items, set(watched))

        for model_name, recs in per_model.items():
            coverage_per_model.setdefault(model_name, []).append(recs)
            for k in k_values:
                m = evaluate_user(recs, relevant, embeds, popularity, k=k)
                m["model"] = model_name
                m["k"] = k
                m["user_id"] = u["user_id"]
                rows.append(m)

        if (ui + 1) % 100 == 0:
            print(f"  {ui+1}/{len(users)} users scored")

    df = pd.DataFrame(rows)
    long_path = ARTIFACTS_DIR / f"eval_long{suffix}.parquet"
    df.to_parquet(long_path, index=False)
    print(f"wrote {len(df):,} rows -> {long_path}")

    # Summary at K=10
    K = 10
    summary = (
        df[df["k"] == K]
        .groupby("model")
        .agg(
            hit=("hit", "mean"),
            ndcg10=(f"ndcg@{K}", "mean"),
            map10=(f"map@{K}", "mean"),
            recall10=(f"recall@{K}", "mean"),
            ild=("ild", "mean"),
            serendipity=("serendipity", "mean"),
        )
        .reset_index()
    )
    coverage_table = []
    for model_name, lists in coverage_per_model.items():
        coverage_table.append({"model": model_name, "coverage": catalog_coverage(lists, n_items)})
    cov_df = pd.DataFrame(coverage_table)
    summary = summary.merge(cov_df, on="model", how="left")
    summary.to_csv(ARTIFACTS_DIR / f"eval_summary{suffix}.csv", index=False)

    # paired bootstrap p-values vs SVD on hit/ndcg/recall@10
    pvals = []
    base = df[(df["k"] == K) & (df["model"] == "svd")].sort_values("user_id")
    for model in summary["model"]:
        if model == "svd":
            continue
        comp = df[(df["k"] == K) & (df["model"] == model)].sort_values("user_id")
        merged = base.merge(comp, on="user_id", suffixes=("_svd", "_comp"))
        for metric in ["hit", f"ndcg@{K}", f"recall@{K}"]:
            if f"{metric}_svd" in merged and f"{metric}_comp" in merged:
                a = merged[f"{metric}_comp"].to_numpy()
                b = merged[f"{metric}_svd"].to_numpy()
                pvals.append({
                    "model": model,
                    "metric": metric,
                    "delta": float(a.mean() - b.mean()),
                    "p_value": paired_bootstrap_pvalue(a, b),
                })
    pd.DataFrame(pvals).to_csv(ARTIFACTS_DIR / f"eval_pvalues{suffix}.csv", index=False)

    print(f"\n=== summary @K=10 ({label}) ===")
    print(summary.round(4).to_string(index=False))
    (ARTIFACTS_DIR / f"eval_summary{suffix}.json").write_text(summary.round(4).to_json(orient="records"))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=1500)
    p.add_argument("--cold-start", action="store_true",
                   help="evaluate users with only ~4 ratings of history (recommends MARL win)")
    args = p.parse_args()
    main(max_users=args.users, cold_start=args.cold_start)
