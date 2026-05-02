"""Ablation studies for the report.

  A) Cooperation reward on/off  — proves the MARL coordination reward matters.
  B) Number of agents (2 / 5 / 10) — proposal-required ablation.

Outputs:
  artifacts/ablation_cooperation.json
  artifacts/ablation_n_agents.json
  artifacts/fig_ablation_cooperation.png
  artifacts/fig_ablation_n_agents.png

Run:
  python scripts/08_ablations.py
"""
from __future__ import annotations

import json
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.pettingzoo_env import MARLRecEnv
from mrec.env.personas import SEQ_PERSONAS, make_seq_persona_set
from mrec.agents.mappo import MAPPO
from mrec.training.train_mappo import collect_rollout


# ─────────────────────────────────────────── (A) cooperation reward on/off

def cooperation_ablation(n_iters: int = 30, episodes_per_iter: int = 4):
    """Train MAPPO with and without cooperation bonus; compare team reward + coverage."""
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    persona_names = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    personas = make_seq_persona_set(persona_names)

    out = {}
    for label, coop_alpha in [("coop_off", 0.0), ("coop_on", 0.3)]:
        print(f"\n=== {label}  (coop_alpha={coop_alpha}) ===")
        env = MARLRecEnv(proc, embeds, personas, pool="deep",
                         coop_alpha=coop_alpha, seed=1)
        mappo = MAPPO(
            obs_dim=env.obs_dim, state_dim=env.state_dim,
            n_actions=env.n_actions, agent_names=persona_names,
        )
        log: dict[str, list] = {"team_reward": [], "coverage": [], "ild": []}
        for it in range(n_iters):
            buffers, m, last_state = collect_rollout(env, mappo,
                                                     n_episodes=episodes_per_iter)
            mappo.update(buffers, last_state)
            log["team_reward"].append(m["team_reward"])
            log["coverage"].append(m["coverage"])
            log["ild"].append(m.get("ild", 0.0))
            if (it + 1) % 5 == 0:
                print(f"  iter {it+1:>3}/{n_iters}  "
                      f"team_r={m['team_reward']:+.2f}  "
                      f"cov={m['coverage']:.4f}  "
                      f"ild={m.get('ild', 0.0):.4f}")
        MODELS_DIR.mkdir(exist_ok=True)
        mappo.save(str(MODELS_DIR / f"mappo_{label}.pt"))
        out[label] = {
            "team_reward_final": float(np.mean(log["team_reward"][-5:])),
            "coverage_final":    float(np.mean(log["coverage"][-5:])),
            "ild_final":         float(np.mean(log["ild"][-5:])),
            "team_reward_log":   log["team_reward"],
            "coverage_log":      log["coverage"],
            "ild_log":           log["ild"],
        }

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    (ARTIFACTS_DIR / "ablation_cooperation.json").write_text(json.dumps(out, indent=2))
    print("saved -> ablation_cooperation.json")
    _plot_cooperation(out)


def _plot_cooperation(out: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    colors = {"coop_off": "#888888", "coop_on": "#E50914"}
    labels = {"coop_off": "Coop OFF (α=0)", "coop_on": "Coop ON (α=0.3)"}

    for key, series_key, ylabel, title in [
        (axes[0], "team_reward_log", "Team Reward",        "Team Reward"),
        (axes[1], "coverage_log",    "Catalog Coverage",   "Catalog Coverage"),
        (axes[2], "ild_log",         "ILD",                "Intra-List Diversity"),
    ]:
        for label, data in out.items():
            series = data.get(series_key, [])
            key.plot(series, color=colors[label], lw=2, label=labels[label])
        key.set_xlabel("Iteration")
        key.set_ylabel(ylabel)
        key.set_title(title)
        key.legend(fontsize=9)
        key.grid(True, alpha=0.25)

    fig.suptitle("Ablation A: Cooperation Reward On vs Off", fontweight="bold")
    fig.savefig(ARTIFACTS_DIR / "fig_ablation_cooperation.png", dpi=140)
    plt.close(fig)
    print("saved -> fig_ablation_cooperation.png")


# ─────────────────────────────────────────── (B) number of agents: 2 / 5 / 10

def _make_personas_n(n: int) -> tuple[list[str], dict]:
    """Build a persona dict of size n by cycling through the 5 base personas.
    Duplicate entries get a __2, __3 suffix so agent names are unique.
    """
    base = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    names: list[str] = []
    seen: dict[str, int] = {}
    for i in range(n):
        b = base[i % len(base)]
        seen[b] = seen.get(b, 0) + 1
        names.append(b if seen[b] == 1 else f"{b}__{seen[b]}")
    # map each unique name back to the underlying seq reward function
    personas = {nm: SEQ_PERSONAS[nm.split("__")[0]] for nm in names}
    return names, personas


def n_agents_ablation(n_iters: int = 25, episodes_per_iter: int = 4):
    """Train MAPPO with 2, 5, and 10 agents; compare per-agent reward + coverage."""
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    out = {}

    for n in (2, 5, 10):
        tag = f"n_agents={n}"
        print(f"\n=== {tag} ===")
        names, personas = _make_personas_n(n)
        env = MARLRecEnv(proc, embeds, personas, pool="deep", seed=2)
        mappo = MAPPO(
            obs_dim=env.obs_dim, state_dim=env.state_dim,
            n_actions=env.n_actions, agent_names=names,
        )
        log: dict[str, list] = {"team_reward": [], "coverage": [], "ild": []}
        for it in range(n_iters):
            buffers, m, last_state = collect_rollout(env, mappo,
                                                     n_episodes=episodes_per_iter)
            mappo.update(buffers, last_state)
            log["team_reward"].append(m["team_reward"] / n)   # per-agent
            log["coverage"].append(m["coverage"])
            log["ild"].append(m.get("ild", 0.0))
            if (it + 1) % 5 == 0:
                print(f"  iter {it+1:>3}/{n_iters}  "
                      f"per_agent_r={log['team_reward'][-1]:+.2f}  "
                      f"cov={m['coverage']:.4f}  "
                      f"ild={m.get('ild', 0.0):.4f}")
        out[tag] = {
            "n":                    n,
            "team_reward_final":    float(np.mean(log["team_reward"][-5:])),
            "coverage_final":       float(np.mean(log["coverage"][-5:])),
            "ild_final":            float(np.mean(log["ild"][-5:])),
            "team_reward_log":      log["team_reward"],
            "coverage_log":         log["coverage"],
            "ild_log":              log["ild"],
        }

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    (ARTIFACTS_DIR / "ablation_n_agents.json").write_text(json.dumps(out, indent=2))
    print("saved -> ablation_n_agents.json")
    _plot_n_agents(out)


def _plot_n_agents(out: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    palette = {"n_agents=2": "#2196F3", "n_agents=5": "#FF9800", "n_agents=10": "#9C27B0"}

    for ax, series_key, ylabel, title in [
        (axes[0], "team_reward_log", "Per-Agent Reward",  "Per-Agent Reward vs Team Size"),
        (axes[1], "coverage_log",    "Catalog Coverage",  "Catalog Coverage vs Team Size"),
        (axes[2], "ild_log",         "ILD",               "Intra-List Diversity vs Team Size"),
    ]:
        for label, data in out.items():
            ax.plot(data.get(series_key, []),
                    color=palette.get(label, "#444444"), lw=2, label=label)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)

    fig.suptitle("Ablation B: Number of Agents (2 / 5 / 10)", fontweight="bold")
    fig.savefig(ARTIFACTS_DIR / "fig_ablation_n_agents.png", dpi=140)
    plt.close(fig)
    print("saved -> fig_ablation_n_agents.png")


# ─────────────────────────────────────────── entry point

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--iters-coop",   type=int, default=30)
    p.add_argument("--iters-nagent", type=int, default=25)
    p.add_argument("--eps-per-iter", type=int, default=4)
    args = p.parse_args()

    cooperation_ablation(n_iters=args.iters_coop,
                         episodes_per_iter=args.eps_per_iter)
    n_agents_ablation(n_iters=args.iters_nagent,
                      episodes_per_iter=args.eps_per_iter)
