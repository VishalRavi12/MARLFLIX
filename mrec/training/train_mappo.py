"""Train MAPPO on the cooperative multi-agent movie environment."""
from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np

from mrec.agents.mappo import MAPPO, RolloutBuffer
from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.multiagent_env import MultiAgentMovieEnv
from mrec.env.personas import make_persona_set


def collect_rollout(env: MultiAgentMovieEnv, mappo: MAPPO, n_episodes: int = 8) -> tuple[dict[str, RolloutBuffer], dict, np.ndarray]:
    buffers: dict[str, RolloutBuffer] = {n: RolloutBuffer() for n in env.agent_names}
    metrics: dict = {"team_reward": 0.0, "coverage": 0.0, "n_steps": 0}
    last_state = None

    for _ in range(n_episodes):
        obs, state = env.reset()
        last_state = state
        done = False
        team_seen_start = set()
        while not done:
            actions = {}
            log_probs = {}
            values = {n: mappo.value(state) for n in env.agent_names}
            for name in env.agent_names:
                a, lp = mappo.act(obs[name], name)
                actions[name] = a
                log_probs[name] = lp

            nobs, rewards, dones, all_done, nstate, _ = env.step(actions)
            for name in env.agent_names:
                buffers[name].add(
                    obs=obs[name],
                    state=state,
                    action=actions[name],
                    log_prob=log_probs[name],
                    reward=rewards[name],
                    value=values[name],
                    persona_id=mappo.persona_to_idx[name],
                    done=dones[name],
                )
                metrics["team_reward"] += rewards[name]
            obs = nobs
            state = nstate
            last_state = state
            metrics["n_steps"] += 1
            done = all_done
        # episode-level coverage
        team_seen = set().union(*(s.watched for s in env.slots))
        metrics["coverage"] += len(team_seen) / max(len(env.pool_idx), 1)

    metrics["coverage"] /= n_episodes
    metrics["team_reward"] /= n_episodes
    return buffers, metrics, last_state


def train(
    n_iters: int = 80,
    episodes_per_iter: int = 8,
    pool: str = "deep",
    save_name: str = "mappo",
    seed: int = 0,
    persona_names: list[str] | None = None,
):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    persona_names = persona_names or ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    personas = make_persona_set(persona_names)
    env = MultiAgentMovieEnv(proc, embeds, personas, pool=pool, seed=seed)

    mappo = MAPPO(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        agent_names=persona_names,
    )

    log = defaultdict(list)
    t0 = time.time()
    for it in range(1, n_iters + 1):
        buffers, metrics, last_state = collect_rollout(env, mappo, n_episodes=episodes_per_iter)
        info = mappo.update(buffers, last_state)
        log["team_reward"].append(metrics["team_reward"])
        log["coverage"].append(metrics["coverage"])
        log["actor_loss"].append(info.get("actor_loss", 0.0))
        log["critic_loss"].append(info.get("critic_loss", 0.0))
        log["entropy"].append(info.get("entropy", 0.0))
        if it % 5 == 0 or it == 1:
            print(f"  iter {it:>3}/{n_iters}  team_r={metrics['team_reward']:+.2f}  "
                  f"cov={metrics['coverage']:.3f}  actor_l={info.get('actor_loss',0):.4f}  "
                  f"critic_l={info.get('critic_loss',0):.4f}  ent={info.get('entropy',0):.3f}")

    elapsed = time.time() - t0
    MODELS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f"{save_name}.pt"
    mappo.save(str(model_path))
    log_path = ARTIFACTS_DIR / f"{save_name}_train.json"
    log_path.write_text(json.dumps({**log, "elapsed_sec": elapsed, "personas": persona_names}))
    print(f"saved -> {model_path}  ({elapsed:.1f}s)")
    return mappo, log


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=80)
    p.add_argument("--episodes_per_iter", type=int, default=8)
    p.add_argument("--pool", default="deep")
    p.add_argument("--name", default="mappo")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(args.iters, args.episodes_per_iter, args.pool, args.name, args.seed)
