"""Step 6: run the full evaluation grid against a held-out user split.

Models compared:
    random, popularity, svd,
    dqn (sequential rollout),
    mappo per-persona + ensemble (sequential rollout),
    qmix per-persona + ensemble (sequential rollout)

Outputs:
    artifacts/eval_long.parquet
    artifacts/eval_summary.csv
    artifacts/eval_pvalues.csv
    artifacts/eval_summary.json
"""
from __future__ import annotations

import json
import sys
import pathlib
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.eval.metrics import catalog_coverage, evaluate_user, novelty_score, long_tail_ratio, duplicate_rate
from mrec.eval.runner import (
    borda_combine,
    candidate_hit_diag,
    dqn_seq_recs,
    mappo_seq_recs,
    qmix_seq_recs,
    role_qmix_seq_recs,
    popularity_recs,
    random_recs,
    svd_recs,
    static_episode_reward,
    paired_bootstrap_pvalue,
    _user_genre_pref,
)
from mrec.eval.split import build_eval_users
from mrec.env.rec_env import SequentialRecEnv
from mrec.env.personas import make_seq_persona_set


def main(max_users: int = 1500, k_values=(5, 10, 20), cold_start: bool = False,
         suffix: str | None = None):
    proc = load_processed()
    emb = load_embeddings()
    embeds = emb["Q"]
    P, mu, bu, bi = emb["P"], emb["mu"], emb["bu"], emb["bi"]
    n_items = proc["n_movies"]
    popularity = (proc["movies"]["n_ratings"].to_numpy()
                  / proc["movies"]["n_ratings"].max()).astype(np.float32)
    avg_ratings = proc["movies"]["avg_rating"].to_numpy().astype(np.float32)
    genre_mat = proc["genre_matrix"]

    label = "cold-start" if cold_start else "warm-start"
    print(f"loading evaluation users (max {max_users}, mode={label}) …")
    users = build_eval_users(proc["ratings"], max_users=max_users, cold_start=cold_start)
    print(f"  -> {len(users)} eligible users")
    if suffix is None:
        suffix = "_coldstart" if cold_start else ""

    # Sequential env shared across all RL agents at eval time
    seq_env = SequentialRecEnv(proc, embeds, K=max(k_values), pool="deep")

    persona_names = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]

    import torch
    from mrec.agents.dqn import DQNAgent
    from mrec.agents.mappo import MAPPO
    from mrec.agents.qmix import QMIX
    from mrec.agents.role_qmix import RoleQMIX
    from mrec.env.personas import ROLE_AGENTS

    dqn = None
    if (MODELS_DIR / "dqn.pt").exists():
        dqn = DQNAgent(obs_dim=seq_env.obs_dim, n_actions=seq_env.action_space.n)
        dqn.load(MODELS_DIR / "dqn.pt")
        dqn.eps = 0.0

    mappo = None
    if (MODELS_DIR / "mappo.pt").exists():
        mappo = MAPPO(
            obs_dim=seq_env.obs_dim,
            state_dim=seq_env.obs_dim * len(persona_names),
            n_actions=seq_env.action_space.n,
            agent_names=persona_names,
        )
        mappo.load(str(MODELS_DIR / "mappo.pt"))

    qmix = None
    if (MODELS_DIR / "qmix.pt").exists():
        qmix = QMIX(
            obs_dim=seq_env.obs_dim,
            state_dim=seq_env.obs_dim * len(persona_names),
            n_actions=seq_env.action_space.n,
            agent_names=persona_names,
        )
        qmix.load(str(MODELS_DIR / "qmix.pt"))
        qmix.eps = 0.0

    role_qmix = None
    if (MODELS_DIR / "role_qmix.pt").exists():
        role_names = list(ROLE_AGENTS.keys())
        role_qmix = RoleQMIX(
            obs_dim=seq_env.obs_dim,
            state_dim=seq_env.obs_dim * len(role_names),
            n_actions=seq_env.action_space.n,
            role_names=role_names,
        )
        role_qmix.load(str(MODELS_DIR / "role_qmix.pt"))
        role_qmix.eps = 0.0

    rng = np.random.default_rng(0)
    K_MAX = max(k_values)
    rows = []
    reward_rows = []
    coverage_per_model: dict[str, list[list[int]]] = {}

    print("scoring …")
    for ui, u in enumerate(users):
        watched = list(u["watched"])
        relevant = u["relevant"]
        exclude = set(watched)
        user_gpref = _user_genre_pref(genre_mat, watched)

        # --- build per-model recommendation lists ---
        per_model_recs: dict[str, list[int]] = {
            "random":     random_recs(rng, n_items, exclude, K_MAX),
            "popularity": popularity_recs(popularity, exclude, K_MAX),
            "svd":        svd_recs(P, embeds, mu, bu, bi, u["uidx"], exclude, K_MAX),
        }
        # episode rewards for static models
        per_model_ep_reward: dict[str, float] = {}
        per_model_components: dict[str, dict] = {}

        for static_name in ("random", "popularity", "svd"):
            ep_r, comps = static_episode_reward(
                per_model_recs[static_name], user_gpref,
                genre_mat, avg_ratings,
                popularity, embeds,
            )
            per_model_ep_reward[static_name] = ep_r
            per_model_components[static_name] = comps

        if dqn is not None:
            recs, ep_r, comps = dqn_seq_recs(seq_env, dqn, watched, exclude, K_MAX)
            per_model_recs["dqn"] = recs
            per_model_ep_reward["dqn"] = ep_r
            per_model_components["dqn"] = comps

        if mappo is not None:
            persona_lists: dict[str, list[int]] = {}
            for p in persona_names:
                recs, ep_r, comps = mappo_seq_recs(seq_env, mappo, watched, p, exclude, K_MAX)
                persona_lists[p] = recs
                per_model_recs[f"mappo:{p}"] = recs
                per_model_ep_reward[f"mappo:{p}"] = ep_r
                per_model_components[f"mappo:{p}"] = comps
            ensemble = borda_combine(list(persona_lists.values()), K_MAX, n_items, exclude)
            per_model_recs["mappo:ensemble"] = ensemble
            ep_r, comps = static_episode_reward(
                ensemble, user_gpref,
                genre_mat, avg_ratings,
                popularity, embeds,
            )
            per_model_ep_reward["mappo:ensemble"] = ep_r
            per_model_components["mappo:ensemble"] = comps

        if qmix is not None:
            persona_lists = {}
            for p in persona_names:
                recs, ep_r, comps = qmix_seq_recs(seq_env, qmix, watched, p, exclude, K_MAX)
                persona_lists[p] = recs
                per_model_recs[f"qmix:{p}"] = recs
                per_model_ep_reward[f"qmix:{p}"] = ep_r
                per_model_components[f"qmix:{p}"] = comps
            ensemble = borda_combine(list(persona_lists.values()), K_MAX, n_items, exclude)
            per_model_recs["qmix:ensemble"] = ensemble
            ep_r, comps = static_episode_reward(
                ensemble, user_gpref,
                genre_mat, avg_ratings,
                popularity, embeds,
            )
            per_model_ep_reward["qmix:ensemble"] = ep_r
            per_model_components["qmix:ensemble"] = comps

        if role_qmix is not None:
            recs, ep_r, comps = role_qmix_seq_recs(seq_env, role_qmix, watched, exclude, K_MAX)
            per_model_recs["role_qmix"] = recs
            per_model_ep_reward["role_qmix"] = ep_r
            per_model_components["role_qmix"] = comps

        # --- score all models ---
        for model_name, recs in per_model_recs.items():
            coverage_per_model.setdefault(model_name, []).append(recs)
            for k in k_values:
                m = evaluate_user(recs, relevant, embeds, popularity, k=k)
                m["model"] = model_name
                m["k"] = k
                m["user_id"] = u["user_id"]
                m["episode_reward"] = per_model_ep_reward.get(model_name, 0.0)
                rows.append(m)

            # reward component row (one per user per model)
            comps = per_model_components.get(model_name, {})
            reward_rows.append({
                "model": model_name,
                "user_id": u["user_id"],
                "episode_reward": per_model_ep_reward.get(model_name, 0.0),
                **{f"comp_{k}": v for k, v in comps.items()},
            })

        if (ui + 1) % 100 == 0:
            print(f"  {ui+1}/{len(users)} users scored")

    # --- candidate exposure diagnostic (role_qmix) ---
    if role_qmix is not None:
        print("running candidate-exposure diagnostic for role_qmix …")
        diag_rows = []
        for ui, u in enumerate(users):
            watched  = list(u["watched"])
            relevant = set(u["relevant"])
            exclude  = set(watched)
            user_seed = int(abs(hash(str(u["user_id"]))) % (2 ** 30))
            diag = candidate_hit_diag(
                seq_env,
                action_fn=role_qmix.select_action,
                watched=watched,
                exclude=exclude,
                relevant=relevant,
                k=K_MAX,
                seed=user_seed,
            )
            diag["user_id"] = u["user_id"]
            diag_rows.append(diag)
            if (ui + 1) % 100 == 0:
                print(f"  diag {ui+1}/{len(users)}")

        diag_df = pd.DataFrame(diag_rows)
        diag_path = ARTIFACTS_DIR / f"candidate_diag{suffix}.csv"
        diag_df.to_csv(diag_path, index=False)
        print(f"\n=== candidate exposure diagnostic (role_qmix, slate_size={seq_env.n_candidates}) ===")
        print(f"  candidate_hit_rate  (mean): {diag_df['candidate_hit_rate'].mean():.4f}  "
              f"(fraction of steps where >=1 relevant item in slate)")
        print(f"  candidate_recall    (mean): {diag_df['candidate_recall'].mean():.4f}  "
              f"(fraction of relevant items seen in any slate)")
        print(f"  users with any hit        : "
              f"{(diag_df['steps_with_hit'] > 0).mean():.4f}  "
              f"(fraction of users where relevant item appeared at all)")
        print(f"  wrote -> {diag_path}")

    df = pd.DataFrame(rows)
    long_path = ARTIFACTS_DIR / f"eval_long{suffix}.parquet"
    df.to_parquet(long_path, index=False)
    print(f"wrote {len(df):,} rows -> {long_path}")

    pd.DataFrame(reward_rows).to_csv(ARTIFACTS_DIR / f"eval_reward_components{suffix}.csv", index=False)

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
            novelty=("novelty", "mean"),
            long_tail_ratio=("long_tail_ratio", "mean"),
            duplicate_rate=("duplicate_rate", "mean"),
            episode_reward=("episode_reward", "mean"),
        )
        .reset_index()
    )
    cov_df = pd.DataFrame([
        {"model": m, "coverage": catalog_coverage(lists, n_items)}
        for m, lists in coverage_per_model.items()
    ])
    summary = summary.merge(cov_df, on="model", how="left")
    summary.to_csv(ARTIFACTS_DIR / f"eval_summary{suffix}.csv", index=False)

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
                    "model": model, "metric": metric,
                    "delta": float(a.mean() - b.mean()),
                    "p_value": paired_bootstrap_pvalue(a, b),
                })
    pd.DataFrame(pvals).to_csv(ARTIFACTS_DIR / f"eval_pvalues{suffix}.csv", index=False)

    (ARTIFACTS_DIR / f"eval_summary{suffix}.json").write_text(
        summary.round(4).to_json(orient="records")
    )
    print(f"\n=== summary @K=10 ({label}) ===")
    # print the columns the user cares about most
    display_cols = ["model", "hit", "ndcg10", "ild", "coverage",
                    "novelty", "long_tail_ratio", "episode_reward"]
    display_cols = [c for c in display_cols if c in summary.columns]
    print(summary[display_cols].round(4).to_string(index=False))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=1500)
    p.add_argument("--cold-start", action="store_true")
    args = p.parse_args()
    main(max_users=args.users, cold_start=args.cold_start)
