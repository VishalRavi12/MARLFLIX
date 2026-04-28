"""Step 7: produce the figure set for the final report.

Reads:
    artifacts/{dqn,indep_marl,mappo,qmix}_train.json
    artifacts/eval_long{,_coldstart}.parquet
    artifacts/eval_summary{,_coldstart}.csv
    artifacts/eval_pvalues{,_coldstart}.csv
    artifacts/ablation_*.json
Writes:
    artifacts/fig_*.png
"""
from __future__ import annotations

import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from mrec.config import ARTIFACTS_DIR

sns.set_theme(style="white", context="notebook")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 140, "savefig.bbox": "tight",
})


def smooth(x, w=20):
    if len(x) < w:
        return np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(w) / w, mode="valid")


# ---------------------------------------------------------------- training curves
def fig_training_curves():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    paths = {
        "DQN (single-agent)":  "dqn_train.json",
        "Indep-MARL DQN":      "indep_marl_train.json",
        "MAPPO":               "mappo_train.json",
        "QMIX":                "qmix_train.json",
    }
    for ax, (label, fname) in zip(axes.ravel(), paths.items()):
        path = ARTIFACTS_DIR / fname
        if not path.exists():
            ax.set_title(f"{label} — not trained yet")
            ax.axis("off")
            continue
        log = json.loads(path.read_text())
        if "rewards" in log:
            r = log["rewards"]
            ax.plot(r, alpha=0.2, c="#999")
            sm = smooth(r)
            ax.plot(range(len(r) - len(sm) + 1, len(r) + 1), sm, c="#E50914", lw=2)
            ax.set_xlabel("episode"); ax.set_ylabel("reward")
        elif "team_reward" in log:
            r = log["team_reward"]
            ax.plot(r, alpha=0.2, c="#999")
            sm = smooth(r)
            ax.plot(range(len(r) - len(sm) + 1, len(r) + 1), sm, c="#E50914", lw=2)
            ax.set_xlabel("episode/iter"); ax.set_ylabel("team reward")
            if "coverage" in log:
                ax2 = ax.twinx()
                cov = np.asarray(log["coverage"], dtype=float)
                ax2.plot(cov, alpha=0.5, c="#2196F3", lw=1.2)
                ax2.set_ylabel("coverage", color="#2196F3")
                # force a positive y-range so cov isn't displayed as negative
                cov_max = float(cov.max()) if cov.size else 1.0
                ax2.set_ylim(0, max(cov_max * 1.15, 1e-3))
        ax.set_title(label)
        ax.grid(True, alpha=0.2)
    fig.suptitle("Training curves across methods", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_training_all.png")
    plt.close(fig)
    print("  fig_training_all.png")


# ---------------------------------------------------------------- bar chart split
def fig_metric_bars(suffix: str = ""):
    summary_path = ARTIFACTS_DIR / f"eval_summary{suffix}.csv"
    if not summary_path.exists():
        print(f"  (skip {summary_path.name} — missing)")
        return
    label = "cold-start" if suffix else "warm-start"
    s = pd.read_csv(summary_path).sort_values("ndcg10", ascending=False)

    # accuracy panel
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pal = sns.color_palette("rocket_r", n_colors=len(s))
    for ax, cols, title in [
        (axes[0], [("hit", "Hit@10"), ("ndcg10", "NDCG@10"), ("recall10", "Recall@10")], f"Accuracy — {label}"),
        (axes[1], [("ild", "ILD"), ("coverage", "Catalog coverage"), ("serendipity", "Serendipity")], f"Beyond-accuracy — {label}"),
    ]:
        x = np.arange(len(s))
        width = 0.27
        for i, (col, lbl) in enumerate(cols):
            ax.barh(x + (i - 1) * width, s[col], height=width, label=lbl,
                    color=plt.cm.rocket_r((i + 1) / 4))
        ax.set_yticks(x); ax.set_yticklabels(s["model"])
        ax.invert_yaxis(); ax.legend(loc="lower right")
        ax.set_title(title); ax.grid(True, axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / f"fig_metric_bars{suffix}.png")
    plt.close(fig)
    print(f"  fig_metric_bars{suffix}.png")


# ---------------------------------------------------------------- effect-size heatmap (replaces fig_pvalues)
def fig_effect_size_heatmap(suffix: str = ""):
    p = ARTIFACTS_DIR / f"eval_pvalues{suffix}.csv"
    if not p.exists():
        print(f"  (skip {p.name} — missing)")
        return
    pv = pd.read_csv(p)
    pivot_delta = pv.pivot(index="model", columns="metric", values="delta")
    pivot_p = pv.pivot(index="model", columns="metric", values="p_value")

    # annotate with delta value; star if p < 0.05
    annot = pivot_delta.copy().astype(str)
    for m in pivot_delta.index:
        for c in pivot_delta.columns:
            d = pivot_delta.loc[m, c]
            sig = "*" if pivot_p.loc[m, c] < 0.05 else ""
            annot.loc[m, c] = f"{d:+.3f}{sig}"

    vmax = float(pivot_delta.abs().max().max())
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(pivot_delta, annot=annot, fmt="", cmap="RdBu_r", center=0,
                vmin=-vmax, vmax=vmax,
                cbar_kws={"label": "Δmean vs SVD (positive = better than SVD)"}, ax=ax)
    label = "cold-start" if suffix else "warm-start"
    ax.set_title(f"Effect size vs SVD ({label}, K=10)\n* = p < 0.05 (paired bootstrap)")
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / f"fig_effect_size{suffix}.png")
    plt.close(fig)
    print(f"  fig_effect_size{suffix}.png")


# ---------------------------------------------------------------- box plot with symlog
def fig_ndcg_boxplots(suffix: str = ""):
    long = ARTIFACTS_DIR / f"eval_long{suffix}.parquet"
    if not long.exists():
        print(f"  (skip {long.name} — missing)")
        return
    df = pd.read_parquet(long)
    df = df[df["k"] == 10]
    order = df.groupby("model")["ndcg@10"].mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=df, x="model", y="ndcg@10", order=order, hue="model",
                ax=ax, showfliers=False, palette="rocket_r", legend=False)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=35, ha="right")
    label = "cold-start" if suffix else "warm-start"
    ax.set_title(f"Per-user NDCG@10 distributions — ml-25m ({label}, symlog y)")
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / f"fig_ndcg_box{suffix}.png")
    plt.close(fig)
    print(f"  fig_ndcg_box{suffix}.png")


# ---------------------------------------------------------------- t-SNE per persona, MAPPO + QMIX side by side
def _persona_topk_movies(env, scorer_fn, n: int, k: int = 80):
    """Score every movie under each persona, return (X, labels) for t-SNE."""
    pool = env.pool_idx
    genre_mat = env.genre_mat[pool]
    history = np.zeros((n, env.embed_dim), dtype=np.float32)
    scalars = np.zeros((n, 6), dtype=np.float32)
    scalars[:, 3] = env.avg_ratings[pool] / 5.0
    scalars[:, 4] = env.popularity[pool]
    social = np.zeros((n, 4), dtype=np.float32)
    obs = np.concatenate(
        [np.zeros((n, env.n_genres), dtype=np.float32), genre_mat, history, scalars, social],
        axis=1,
    ).astype(np.float32)
    return obs


def fig_persona_tsne():
    from sklearn.manifold import TSNE
    from mrec.data.embeddings import load_embeddings
    from mrec.data.ingest import load_processed
    from mrec.config import MODELS_DIR
    from mrec.env.multiagent_env import MultiAgentMovieEnv
    from mrec.env.personas import make_persona_set
    from mrec.agents.mappo import MAPPO
    from mrec.agents.qmix import QMIX
    import torch

    proc = load_processed()
    embeds = load_embeddings()["Q"]
    persona_names = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    persona_colors = {"explorer": "#2196F3", "loyalist": "#FF9800", "follower": "#E91E63",
                      "niche_hunter": "#9C27B0", "mood_switcher": "#4CAF50"}

    marl_env = MultiAgentMovieEnv(
        proc, embeds, make_persona_set(persona_names), pool="deep",
    )
    n = marl_env.n_movies
    pool = marl_env.pool_idx
    obs = _persona_topk_movies(marl_env, None, n)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    for ax, model_name, model_cls, model_path, n_agents_attr in [
        (axes[0], "MAPPO", MAPPO, MODELS_DIR / "mappo.pt", "agent_names"),
        (axes[1], "QMIX",  QMIX,  MODELS_DIR / "qmix.pt",  "agent_names"),
    ]:
        if not model_path.exists():
            ax.set_title(f"{model_name} — not trained yet")
            ax.axis("off")
            continue
        if model_name == "MAPPO":
            mod = MAPPO(obs_dim=marl_env.obs_dim, state_dim=marl_env.state_dim,
                        n_actions=marl_env.n_actions, agent_names=persona_names)
            mod.load(str(model_path))
            n_classes = len(mod.agent_names)
        else:
            mod = QMIX(obs_dim=marl_env.obs_dim, state_dim=marl_env.state_dim,
                       n_actions=marl_env.n_actions, agent_names=persona_names)
            mod.load(str(model_path))
            n_classes = mod.n_agents

        points, labels = [], []
        for name in persona_names:
            pid = mod.persona_to_idx[name]
            oh = torch.zeros(n, n_classes, device=mod.device)
            oh[:, pid] = 1.0
            with torch.no_grad():
                if model_name == "MAPPO":
                    logits = mod.actor(torch.as_tensor(obs, device=mod.device), oh).cpu().numpy()
                else:
                    logits = mod.q(torch.as_tensor(obs, device=mod.device), oh).cpu().numpy()
            score = logits[:, 0] + 0.5 * logits[:, 2]
            top = np.argsort(-score)[:80]
            points.append(embeds[pool[top]])
            labels.extend([name] * 80)
        X = np.concatenate(points, axis=0)
        Y = TSNE(n_components=2, perplexity=15, init="pca", random_state=0).fit_transform(X)
        for name, color in persona_colors.items():
            mask = np.array([l == name for l in labels])
            ax.scatter(Y[mask, 0], Y[mask, 1], c=color, label=name, alpha=0.7, s=22)
        ax.set_title(f"{model_name} — top-80 movies per persona")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Persona specialization (t-SNE on movie embeddings)",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_persona_tsne.png")
    plt.close(fig)
    print("  fig_persona_tsne.png")


# ---------------------------------------------------------------- action-distribution heatmap
def fig_action_distribution():
    """Roll out each persona policy in the env for a few episodes and tally
    how often each persona picks each of the 5 actions. The proposal claims
    personas specialize — this figure shows it directly."""
    from mrec.data.embeddings import load_embeddings
    from mrec.data.ingest import load_processed
    from mrec.config import MODELS_DIR
    from mrec.env.multiagent_env import MultiAgentMovieEnv
    from mrec.env.personas import make_persona_set
    from mrec.agents.mappo import MAPPO
    from mrec.agents.qmix import QMIX
    import torch

    persona_names = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    action_names = ["WATCH", "SKIP", "RATE", "EXPLORE", "REWATCH"]

    proc = load_processed()
    embeds = load_embeddings()["Q"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, mtag, model_path in [
        (axes[0], "MAPPO", MODELS_DIR / "mappo.pt"),
        (axes[1], "QMIX",  MODELS_DIR / "qmix.pt"),
    ]:
        if not model_path.exists():
            ax.set_title(f"{mtag} — not trained yet"); ax.axis("off")
            continue
        env = MultiAgentMovieEnv(proc, embeds, make_persona_set(persona_names), pool="deep", seed=99)
        if mtag == "MAPPO":
            mod = MAPPO(obs_dim=env.obs_dim, state_dim=env.state_dim,
                        n_actions=env.n_actions, agent_names=persona_names)
            mod.load(str(model_path))
            def pick(obs, name):
                a, _ = mod.act(obs, name, sample=False)
                return a
        else:
            mod = QMIX(obs_dim=env.obs_dim, state_dim=env.state_dim,
                       n_actions=env.n_actions, agent_names=persona_names)
            mod.load(str(model_path))
            mod.eps = 0.0
            def pick(obs, name):
                acts = mod.act({n: (obs if n == name else obs) for n in persona_names})
                return acts[name]

        counts = np.zeros((len(persona_names), 5), dtype=np.float32)
        for _ in range(20):  # 20 episodes
            obs_dict, _ = env.reset()
            done = False
            while not done:
                actions = {}
                for name in persona_names:
                    a = pick(obs_dict[name], name)
                    actions[name] = a
                    counts[persona_names.index(name), a] += 1
                obs_dict, _, _, all_done, _, _ = env.step(actions)
                done = all_done
        # row-normalize
        counts = counts / counts.sum(axis=1, keepdims=True).clip(min=1e-6)
        sns.heatmap(counts, annot=True, fmt=".2f", cmap="rocket_r",
                    xticklabels=action_names, yticklabels=persona_names, ax=ax)
        ax.set_title(f"{mtag} — action frequency by persona")

    fig.suptitle("Persona action-distribution heatmap",
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_action_dist.png")
    plt.close(fig)
    print("  fig_action_dist.png")


# ---------------------------------------------------------------- ablation overlays
def fig_ablation_summaries():
    coop_path = ARTIFACTS_DIR / "ablation_cooperation.json"
    nag_path = ARTIFACTS_DIR / "ablation_n_agents.json"
    # the 08 script writes its own figures; here we just bar-summarize the finals
    if coop_path.exists():
        coop = json.loads(coop_path.read_text())
        labels = list(coop.keys())
        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = np.arange(len(labels))
        width = 0.35
        ax.bar(x - width / 2, [coop[k]["team_reward_final"] for k in labels],
               width, label="team reward", color="#E50914")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("team reward (last 5 iters)")
        ax2 = ax.twinx()
        ax2.bar(x + width / 2, [coop[k]["coverage_final"] for k in labels],
                width, label="coverage", color="#2196F3")
        ax2.set_ylabel("coverage (last 5 iters)", color="#2196F3")
        ax.set_title("Cooperation reward — final-iter summary")
        fig.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig_ablation_coop_summary.png")
        plt.close(fig)
        print("  fig_ablation_coop_summary.png")

    if nag_path.exists():
        nag = json.loads(nag_path.read_text())
        labels = list(nag.keys())
        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = np.arange(len(labels))
        width = 0.35
        ax.bar(x - width / 2, [nag[k]["team_reward_final"] for k in labels],
               width, label="per-agent reward", color="#FF9800")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylabel("per-agent reward (last 5 iters)")
        ax2 = ax.twinx()
        ax2.bar(x + width / 2, [nag[k]["coverage_final"] for k in labels],
                width, label="coverage", color="#9C27B0")
        ax2.set_ylabel("coverage (last 5 iters)", color="#9C27B0")
        ax.set_title("Number of agents — final-iter summary")
        fig.tight_layout()
        fig.savefig(ARTIFACTS_DIR / "fig_ablation_nag_summary.png")
        plt.close(fig)
        print("  fig_ablation_nag_summary.png")


if __name__ == "__main__":
    print("generating figures …")
    fig_training_curves()
    fig_metric_bars(suffix="")
    fig_metric_bars(suffix="_coldstart")
    fig_effect_size_heatmap(suffix="")
    fig_effect_size_heatmap(suffix="_coldstart")
    fig_ndcg_boxplots(suffix="")
    fig_ndcg_boxplots(suffix="_coldstart")
    try:
        fig_persona_tsne()
    except Exception as e:
        print(f"  tsne failed: {e}")
    try:
        fig_action_distribution()
    except Exception as e:
        print(f"  action_dist failed: {e}")
    try:
        fig_ablation_summaries()
    except Exception as e:
        print(f"  ablation summary failed: {e}")
    print("done")
