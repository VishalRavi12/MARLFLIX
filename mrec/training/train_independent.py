"""Independent multi-agent DQN: each persona learns alone, no coordination."""
from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np

from mrec.agents.dqn import DQNAgent
from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.multiagent_env import MultiAgentMovieEnv
from mrec.env.personas import make_persona_set


def train(
    n_episodes: int = 500,
    pool: str = "deep",
    save_name: str = "indep_marl",
    seed: int = 0,
    persona_names: list[str] | None = None,
):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    persona_names = persona_names or ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    personas = make_persona_set(persona_names)
    # disable cooperative shaping for the independent baseline
    env = MultiAgentMovieEnv(proc, embeds, personas, pool=pool, seed=seed,
                             coop_alpha=0.0, redundancy_beta=0.0)

    agents = {
        n: DQNAgent(env.obs_dim, env.n_actions, eps_decay_steps=int(0.7 * n_episodes))
        for n in persona_names
    }

    log = defaultdict(list)
    t0 = time.time()
    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset()
        team_r = 0.0
        done = False
        while not done:
            actions = {n: agents[n].act(obs[n]) for n in persona_names}
            nobs, rewards, dones, all_done, _, _ = env.step(actions)
            for n in persona_names:
                agents[n].store(obs[n], actions[n], rewards[n], nobs[n], dones[n])
                agents[n].train_step()
                team_r += rewards[n]
            obs = nobs
            done = all_done

        for a in agents.values():
            a.end_episode()
        log["team_reward"].append(team_r)
        log["coverage"].append(len(set().union(*(s.watched for s in env.slots))) / max(len(env.pool_idx), 1))

        if ep % 50 == 0 or ep == 1:
            avg = float(np.mean(log["team_reward"][-50:]))
            cov = float(np.mean(log["coverage"][-50:]))
            eps = agents[persona_names[0]].eps
            print(f"  ep {ep:>4}/{n_episodes}  team_r={team_r:+.2f}  "
                  f"avg50={avg:+.2f}  cov50={cov:.3f}  eps={eps:.3f}")

    elapsed = time.time() - t0
    MODELS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    for name, agent in agents.items():
        agent.save(MODELS_DIR / f"{save_name}_{name}.pt")
    log_path = ARTIFACTS_DIR / f"{save_name}_train.json"
    log_path.write_text(json.dumps({**log, "elapsed_sec": elapsed, "personas": persona_names}))
    print(f"saved {len(agents)} agents under prefix {save_name}_*  ({elapsed:.1f}s)")
    return agents, log


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--pool", default="deep")
    p.add_argument("--name", default="indep_marl")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(args.episodes, args.pool, args.name, args.seed)
