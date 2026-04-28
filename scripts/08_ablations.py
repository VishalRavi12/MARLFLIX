"""Ablation studies for the report.

  A) Cooperation reward on/off  — proves the MARL coordination reward matters.
  B) Number of agents (2 / 5 / 10) — proposal-required ablation.

Outputs:
  artifacts/ablation_cooperation.json
  artifacts/ablation_n_agents.json
  artifacts/fig_ablation_cooperation.png
  artifacts/fig_ablation_n_agents.png
"""
from __future__ import annotations

import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.multiagent_env import MultiAgentMovieEnv
from mrec.env.personas import PERSONAS, make_persona_set
from mrec.agents.mappo import MAPPO
from mrec.training.train_mappo import collect_rollout


# ---------------------------------------------------------------- (A) cooperation
def cooperation_ablation(n_iters: int = 30, episodes_per_iter: int = 4):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    persona_names = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]

    out = {}
    for label, alpha, beta in [("coop_off", 0.0, 0.0), ("coop_on", 0.5, 0.3)]:
        print(f"\n=== {label} (alpha={alpha}, beta={beta}) ===")
        personas = make_persona_set(persona_names)
        env = MultiAgentMovieEnv(proc, embeds, personas, pool="deep",
                                 coop_alpha=alpha, redundancy_beta=beta, seed=1)
        mappo = MAPPO(
            obs_dim=env.obs_dim, state_dim=env.state_dim, n_actions=env.n_actions,
            agent_names=persona_names,
        )
        log = {"team_reward": [], "coverage": []}
        for it in range(n_iters):
            buffers, m, last_state = collect_rollout(env, mappo, n_episodes=episodes_per_iter)
            mappo.update(buffers, last_state)
            log["team_reward"].append(m["team_reward"])
            log["coverage"].append(m["coverage"])
            if (it + 1) % 5 == 0:
                print(f"  iter {it+1:>3}/{n_iters}  team_r={m['team_reward']:+.2f}  cov={m['coverage']:.4f}")
        mappo.save(str(MODELS_DIR / f"mappo_{label}.pt"))
        out[label] = {
            "team_reward_final": float(np.mean(log["team_reward"][-5:])),
            "coverage_final": float(np.mean(log["coverage"][-5:])),
            "team_reward_log": log["team_reward"],
            "coverage_log": log["coverage"],
        }
    (ARTIFACTS_DIR / "ablation_cooperation.json").write_text(json.dumps(out, indent=2))
    print("saved -> ablation_cooperation.json")
    _plot_cooperation(out)


def _plot_cooperation(out: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"coop_off": "#888", "coop_on": "#E50914"}
    for label, data in out.items():
        ax1.plot(data["team_reward_log"], color=colors[label], lw=2, label=label)
        ax2.plot(data["coverage_log"], color=colors[label], lw=2, label=label)
    ax1.set_xlabel("iter"); ax1.set_ylabel("team reward")
    ax1.set_title("Team reward — cooperation on vs off")
    ax1.legend(); ax1.grid(True, alpha=0.2)
    ax2.set_xlabel("iter"); ax2.set_ylabel("catalog coverage / episode")
    ax2.set_title("Coverage — cooperation on vs off")
    ax2.legend(); ax2.grid(True, alpha=0.2)
    fig.suptitle("Ablation: cooperation reward (α, β)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_ablation_cooperation.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved -> fig_ablation_cooperation.png")


# ---------------------------------------------------------------- (B) n-agents
def _make_personas_with_count(n: int) -> tuple[list[str], dict]:
    """Return (unique_names, name -> reward_fn) of length n.
    Cycles through the 5 base personas so n=10 means each persona twice.
    """
    base = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    names = []
    seen: dict[str, int] = {}
    for i in range(n):
        b = base[i % len(base)]
        seen[b] = seen.get(b, 0) + 1
        names.append(f"{b}__{seen[b]}")
    fns = {nm: PERSONAS[nm.split("__")[0]].reward_fn for nm in names}
    return names, fns


def n_agents_ablation(n_iters: int = 25, episodes_per_iter: int = 4):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    out = {}
    for n in (2, 5, 10):
        tag = f"n_agents={n}"
        print(f"\n=== {tag} ===")
        names, personas = _make_personas_with_count(n)
        env = MultiAgentMovieEnv(proc, embeds, personas, pool="deep", seed=2)
        mappo = MAPPO(
            obs_dim=env.obs_dim, state_dim=env.state_dim, n_actions=env.n_actions,
            agent_names=names,
        )
        log = {"team_reward": [], "coverage": []}
        for it in range(n_iters):
            buffers, m, last_state = collect_rollout(env, mappo, n_episodes=episodes_per_iter)
            mappo.update(buffers, last_state)
            # normalize team_reward by n agents so the comparison is per-agent
            log["team_reward"].append(m["team_reward"] / n)
            log["coverage"].append(m["coverage"])
            if (it + 1) % 5 == 0:
                print(f"  iter {it+1:>3}/{n_iters}  per_agent_r={log['team_reward'][-1]:+.2f}  cov={m['coverage']:.4f}")
        out[tag] = {
            "team_reward_final": float(np.mean(log["team_reward"][-5:])),
            "coverage_final": float(np.mean(log["coverage"][-5:])),
            "team_reward_log": log["team_reward"],
            "coverage_log": log["coverage"],
            "n": n,
        }
    (ARTIFACTS_DIR / "ablation_n_agents.json").write_text(json.dumps(out, indent=2))
    print("saved -> ablation_n_agents.json")
    _plot_n_agents(out)


def _plot_n_agents(out: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"n_agents=2": "#2196F3", "n_agents=5": "#FF9800", "n_agents=10": "#9C27B0"}
    for label, data in out.items():
        ax1.plot(data["team_reward_log"], color=colors.get(label, "#444"), lw=2, label=label)
        ax2.plot(data["coverage_log"], color=colors.get(label, "#444"), lw=2, label=label)
    ax1.set_xlabel("iter"); ax1.set_ylabel("per-agent reward")
    ax1.set_title("Per-agent reward vs. team size")
    ax1.legend(); ax1.grid(True, alpha=0.2)
    ax2.set_xlabel("iter"); ax2.set_ylabel("coverage / episode")
    ax2.set_title("Catalog coverage vs. team size")
    ax2.legend(); ax2.grid(True, alpha=0.2)
    fig.suptitle("Ablation: number of agents (2 / 5 / 10)", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ARTIFACTS_DIR / "fig_ablation_n_agents.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("saved -> fig_ablation_n_agents.png")


if __name__ == "__main__":
    cooperation_ablation()
    n_agents_ablation()
