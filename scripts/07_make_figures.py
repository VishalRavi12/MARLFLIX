"""Step 7: produce the figure set for the final report.

Reads:
    artifacts/{dqn,indep_marl,mappo,qmix}_train.json
    artifacts/eval_long.parquet
    artifacts/eval_summary.csv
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
    if len(x) < w: return np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(w) / w, mode="valid")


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
            ax.plot(range(len(r) - len(smooth(r)) + 1, len(r) + 1), smooth(r), c="#E50914", lw=2)
            ax.set_xlabel("episode"); ax.set_ylabel("reward")
        elif "team_reward" in log:
            r = log["team_reward"]
            ax.plot(r, alpha=0.2, c="#999")
            ax.plot(range(len(r) - len(smooth(r)) + 1, len(r) + 1), smooth(r), c="#E50914", lw=2)
            ax.set_xlabel("episode/iter"); ax.set_ylabel("team reward")
            if "coverage" in log:
                ax2 = ax.twinx()
                cov = log["coverage"]
                ax2.plot(cov, alpha=0.4, c="#2196F3", lw=1)
                ax2.set_ylabel("coverage", color="#2196F3")
        ax.set_title(label)
        ax.grid(True, alpha=0.2)
    fig.suptitle("Training curves across methods", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_training_all.png")
    plt.close(fig)
    print("  fig_training_all.png")


def fig_metric_bars():
    summary_path = ARTIFACTS_DIR / "eval_summary.csv"
    if not summary_path.exists():
        print("  (skip — eval_summary.csv missing)")
        return
    s = pd.read_csv(summary_path).sort_values("ndcg10", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    palette = sns.color_palette("rocket_r", n_colors=len(s))
    for ax, (col, title) in zip(axes, [
        ("hit", "Hit Rate@10"),
        ("ndcg10", "NDCG@10"),
        ("coverage", "Catalog coverage"),
    ]):
        ax.barh(s["model"], s[col], color=palette)
        ax.set_title(title); ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.2)
    fig.suptitle("Recommendation metrics — ml-25m, K=10", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_metric_bars.png")
    plt.close(fig)
    print("  fig_metric_bars.png")


def fig_pvalue_heatmap():
    p = ARTIFACTS_DIR / "eval_pvalues.csv"
    if not p.exists():
        print("  (skip — eval_pvalues.csv missing)")
        return
    pv = pd.read_csv(p)
    pivot = pv.pivot(index="model", columns="metric", values="p_value")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="rocket_r",
                cbar_kws={"label": "p-value vs SVD"}, ax=ax)
    ax.set_title("Paired-bootstrap significance vs SVD baseline (K=10)")
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_pvalues.png")
    plt.close(fig)
    print("  fig_pvalues.png")


def fig_ndcg_boxplots():
    long = ARTIFACTS_DIR / "eval_long.parquet"
    if not long.exists():
        print("  (skip — eval_long.parquet missing)")
        return
    df = pd.read_parquet(long)
    df = df[df["k"] == 10]
    order = df.groupby("model")["ndcg@10"].mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=df, x="model", y="ndcg@10", order=order, ax=ax,
                showfliers=False, palette="rocket_r")
    ax.set_xticklabels([t.get_text() for t in ax.get_xticklabels()], rotation=35, ha="right")
    ax.set_title("Per-user NDCG@10 distributions — ml-25m")
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_ndcg_box.png")
    plt.close(fig)
    print("  fig_ndcg_box.png")


def fig_persona_tsne():
    """Project each agent's top-100 movie embedding centroids via t-SNE."""
    from sklearn.manifold import TSNE
    from mrec.data.embeddings import load_embeddings
    from mrec.data.ingest import load_processed
    from mrec.config import MODELS_DIR

    if not (MODELS_DIR / "mappo.pt").exists():
        print("  (skip — mappo.pt missing)")
        return
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    from mrec.env.multiagent_env import MultiAgentMovieEnv
    from mrec.env.personas import make_persona_set
    from mrec.agents.mappo import MAPPO
    import torch

    marl_env = MultiAgentMovieEnv(
        proc, embeds,
        make_persona_set(["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]),
        pool="deep",
    )
    mappo = MAPPO(
        obs_dim=marl_env.obs_dim, state_dim=marl_env.state_dim,
        n_actions=marl_env.n_actions,
        agent_names=["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"],
    )
    mappo.load(str(MODELS_DIR / "mappo.pt"))

    n = marl_env.pool_idx.shape[0]
    pool = marl_env.pool_idx
    genre_mat = marl_env.genre_mat[pool]
    history = np.zeros((n, marl_env.embed_dim), dtype=np.float32)
    scalars = np.zeros((n, 6), dtype=np.float32)
    scalars[:, 3] = marl_env.avg_ratings[pool] / 5.0
    scalars[:, 4] = marl_env.popularity[pool]
    social = np.zeros((n, 4), dtype=np.float32)
    obs = np.concatenate(
        [np.zeros((n, marl_env.n_genres), dtype=np.float32), genre_mat, history, scalars, social], axis=1
    ).astype(np.float32)

    points, labels = [], []
    for name in mappo.agent_names:
        pid = mappo.persona_to_idx[name]
        oh = torch.zeros(n, len(mappo.agent_names), device=mappo.device)
        oh[:, pid] = 1.0
        with torch.no_grad():
            logits = mappo.actor(torch.as_tensor(obs, device=mappo.device), oh).cpu().numpy()
        score = logits[:, 0] + 0.5 * logits[:, 2]
        top = np.argsort(-score)[:80]
        points.append(embeds[pool[top]])
        labels.extend([name] * 80)
    X = np.concatenate(points, axis=0)
    Y = TSNE(n_components=2, perplexity=15, init="pca", random_state=0).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 7))
    persona_colors = {"explorer": "#2196F3", "loyalist": "#FF9800", "follower": "#E91E63",
                      "niche_hunter": "#9C27B0", "mood_switcher": "#4CAF50"}
    for name, color in persona_colors.items():
        m = np.array([l == name for l in labels])
        ax.scatter(Y[m, 0], Y[m, 1], c=color, label=name, alpha=0.7, s=22)
    ax.set_title("Top-80 movies per MAPPO persona (t-SNE on movie embeddings)")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_persona_tsne.png")
    plt.close(fig)
    print("  fig_persona_tsne.png")


if __name__ == "__main__":
    print("generating figures …")
    fig_training_curves()
    fig_metric_bars()
    fig_pvalue_heatmap()
    fig_ndcg_boxplots()
    try:
        fig_persona_tsne()
    except Exception as e:
        print(f"  tsne failed: {e}")
    print("done")
