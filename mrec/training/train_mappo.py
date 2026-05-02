"""Train MAPPO on the multi-agent sequential recommendation environment."""
from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np

from mrec.agents.mappo import MAPPO, RolloutBuffer
from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.pettingzoo_env import MARLRecEnv
from mrec.env.personas import make_seq_persona_set


def collect_rollout(
    env: MARLRecEnv, mappo: MAPPO, n_episodes: int = 8
) -> tuple[dict[str, RolloutBuffer], dict, np.ndarray]:
    buffers: dict[str, RolloutBuffer] = {n: RolloutBuffer() for n in env.agent_names}
    metrics: dict = {"team_reward": 0.0, "coverage": 0.0, "ild": 0.0}
    last_state = None

    for _ in range(n_episodes):
        obs, _ = env.reset()
        state = env.state()
        last_state = state
        while env.agents:
            actions, log_probs, values = {}, {}, {}
            for name in env.agent_names:
                a, lp = mappo.act(obs[name], name)
                actions[name] = a
                log_probs[name] = lp
                values[name] = mappo.value(state)
            nobs, rewards, terminations, truncations, _ = env.step(actions)
            nstate = env.state()
            all_done = not env.agents
            for name in env.agent_names:
                buffers[name].add(
                    obs=obs[name], state=state,
                    action=actions[name], log_prob=log_probs[name],
                    reward=rewards[name], value=values[name],
                    persona_id=mappo.persona_to_idx[name],
                    done=terminations[name],
                )
                metrics["team_reward"] += rewards[name]
            obs, state = nobs, nstate
            last_state = state
        metrics["coverage"] += len(set().union(*(s.rec_set for s in env.slots))) / max(len(env.pool_idx), 1)
        metrics["ild"] += float(np.mean([s.ild for s in env.slots]))

    metrics["coverage"] /= n_episodes
    metrics["team_reward"] /= n_episodes
    metrics["ild"] /= n_episodes
    return buffers, metrics, last_state


def _curriculum_k(it: int, n_iters: int, k_start: int = 3, k_end: int = 10) -> int:
    frac = min(it / max(int(0.6 * n_iters), 1), 1.0)
    return int(k_start + frac * (k_end - k_start))


def train(
    n_iters: int = 200,
    episodes_per_iter: int = 8,
    pool: str = "deep",
    save_name: str = "mappo",
    seed: int = 0,
    persona_names: list[str] | None = None,
):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    persona_names = persona_names or ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    personas = make_seq_persona_set(persona_names)
    env = MARLRecEnv(proc, embeds, personas, pool=pool, seed=seed)

    mappo = MAPPO(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        agent_names=persona_names,
    )

    ckpt_every = max(1, n_iters // 5)
    ckpt_dir = MODELS_DIR / "checkpoints"

    log = defaultdict(list)
    t0 = time.time()
    for it in range(1, n_iters + 1):
        env.K = _curriculum_k(it, n_iters)
        buffers, metrics, last_state = collect_rollout(env, mappo, n_episodes=episodes_per_iter)
        info = mappo.update(buffers, last_state)
        log["team_reward"].append(metrics["team_reward"])
        log["coverage"].append(metrics["coverage"])
        log["ild"].append(metrics["ild"])
        log["actor_loss"].append(info.get("actor_loss", 0.0))
        log["critic_loss"].append(info.get("critic_loss", 0.0))
        log["entropy"].append(info.get("entropy", 0.0))
        if it % ckpt_every == 0 or it == 1:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            mappo.save(str(ckpt_dir / f"{save_name}_it{it}.pt"))
        if it % 5 == 0 or it == 1:
            print(f"  iter {it:>3}/{n_iters}  team_r={metrics['team_reward']:+.2f}  "
                  f"cov={metrics['coverage']:.3f}  actor_l={info.get('actor_loss',0):.4f}  "
                  f"ent={info.get('entropy',0):.3f}")

    elapsed = time.time() - t0
    MODELS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    mappo.save(str(MODELS_DIR / f"{save_name}.pt"))
    (ARTIFACTS_DIR / f"{save_name}_train.json").write_text(
        json.dumps({**log, "elapsed_sec": elapsed, "personas": persona_names})
    )
    print(f"saved -> {MODELS_DIR / save_name}.pt  ({elapsed:.1f}s)")
    return mappo, log


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--episodes_per_iter", type=int, default=8)
    p.add_argument("--pool", default="deep")
    p.add_argument("--name", default="mappo")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(args.iters, args.episodes_per_iter, args.pool, args.name, args.seed)
