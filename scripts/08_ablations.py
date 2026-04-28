"""Ablation study: number of agents (2/5/10) and cooperation reward (on/off)."""
from __future__ import annotations

import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from mrec.config import ARTIFACTS_DIR
from mrec.training.train_mappo import train as t_mappo
from mrec.training.train_qmix import train as t_qmix


def n_agents_ablation():
    """Repeat MAPPO with 2, 5, 10 personas (using random duplication for n=10)."""
    base = ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    configs = {
        "n_agents=2": ["explorer", "loyalist"],
        "n_agents=5": base,
        "n_agents=10": base + base,                            # parameter-sharing makes this trivial
    }
    results = {}
    for tag, names in configs.items():
        # parameter-sharing: append _N suffix to make names unique while keeping personas
        unique_names = []
        seen = {}
        for n in names:
            seen[n] = seen.get(n, 0) + 1
            unique_names.append(f"{n}_{seen[n]}" if seen[n] > 1 else n)
        # but reward functions look up by base name — recreate make_persona_set with duplicates
        from mrec.env.personas import PERSONAS
        personas = {un: PERSONAS[un.rsplit("_", 1)[0] if un.rsplit("_", 1)[-1].isdigit() else un].reward_fn for un in unique_names}
        from mrec.config import MODELS_DIR
        save_name = f"mappo_ablation_{tag.replace('=','-')}"
        print(f"\n=== {tag} ({len(unique_names)} agents) ===")
        # short training so the ablation finishes fast
        t_mappo.__globals__["make_persona_set"] = lambda names: personas
        try:
            mappo, log = t_mappo(n_iters=30, episodes_per_iter=4, save_name=save_name,
                                 persona_names=unique_names)
            results[tag] = {
                "team_reward_final": float(np.mean(log["team_reward"][-5:])),
                "coverage_final": float(np.mean(log["coverage"][-5:])),
            }
        except Exception as e:
            print(f"  failed: {e}")
            results[tag] = {"error": str(e)}

    (ARTIFACTS_DIR / "ablation_n_agents.json").write_text(json.dumps(results, indent=2))
    print(f"saved -> ablation_n_agents.json")


def cooperation_ablation():
    """Train MAPPO with cooperation off vs on, see how coverage shifts."""
    from mrec.data.embeddings import load_embeddings
    from mrec.data.ingest import load_processed
    from mrec.env.multiagent_env import MultiAgentMovieEnv
    from mrec.env.personas import make_persona_set
    from mrec.agents.mappo import MAPPO, RolloutBuffer
    from mrec.training.train_mappo import collect_rollout
    from mrec.config import MODELS_DIR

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
        for it in range(30):
            buffers, m, last_state = collect_rollout(env, mappo, n_episodes=4)
            mappo.update(buffers, last_state)
            log["team_reward"].append(m["team_reward"])
            log["coverage"].append(m["coverage"])
        mappo.save(str(MODELS_DIR / f"mappo_{label}.pt"))
        out[label] = {
            "team_reward_final": float(np.mean(log["team_reward"][-5:])),
            "coverage_final": float(np.mean(log["coverage"][-5:])),
            "team_reward_log": log["team_reward"],
            "coverage_log": log["coverage"],
        }
    (ARTIFACTS_DIR / "ablation_cooperation.json").write_text(json.dumps(out, indent=2))
    print("saved -> ablation_cooperation.json")


if __name__ == "__main__":
    cooperation_ablation()
    n_agents_ablation()
