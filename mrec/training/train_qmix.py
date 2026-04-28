"""Train QMIX on the cooperative multi-agent movie environment."""
from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np

from mrec.agents.qmix import QMIX, EpisodeBatch
from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.multiagent_env import MultiAgentMovieEnv
from mrec.env.personas import make_persona_set


def run_episode(env: MultiAgentMovieEnv, qmix: QMIX) -> tuple[EpisodeBatch, dict]:
    obs, state = env.reset()
    ep = EpisodeBatch()
    metrics = {"team_reward": 0.0}

    done = False
    while not done:
        actions = qmix.act(obs)
        nobs, rewards, dones, all_done, nstate, _ = env.step(actions)
        # stack per-agent obs/actions/rewards in a fixed order
        order = qmix.agent_names
        ep.obs.append(np.stack([obs[n] for n in order]))
        ep.next_obs.append(np.stack([nobs[n] for n in order]))
        ep.states.append(state)
        ep.next_states.append(nstate)
        ep.actions.append(np.array([actions[n] for n in order], dtype=np.int64))
        ep.rewards.append(np.array([rewards[n] for n in order], dtype=np.float32))
        ep.dones.append(all_done)
        metrics["team_reward"] += sum(rewards.values())
        obs, state = nobs, nstate
        done = all_done

    metrics["coverage"] = len(set().union(*(s.watched for s in env.slots))) / max(len(env.pool_idx), 1)
    return ep, metrics


def train(
    n_episodes: int = 600,
    pool: str = "deep",
    save_name: str = "qmix",
    seed: int = 0,
    persona_names: list[str] | None = None,
    update_every: int = 4,
):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    persona_names = persona_names or ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    personas = make_persona_set(persona_names)
    env = MultiAgentMovieEnv(proc, embeds, personas, pool=pool, seed=seed)

    qmix = QMIX(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        agent_names=persona_names,
        eps_decay_steps=int(0.7 * n_episodes),
    )

    log = defaultdict(list)
    t0 = time.time()
    for ep in range(1, n_episodes + 1):
        episode, metrics = run_episode(env, qmix)
        qmix.store_episode(episode)
        qmix.end_episode()
        if ep % update_every == 0:
            for _ in range(2):
                upd = qmix.update()
            if upd is not None:
                log["loss"].append(upd["loss"])
        log["team_reward"].append(metrics["team_reward"])
        log["coverage"].append(metrics["coverage"])
        if ep % 50 == 0 or ep == 1:
            avg = float(np.mean(log["team_reward"][-50:]))
            cov = float(np.mean(log["coverage"][-50:]))
            print(f"  ep {ep:>4}/{n_episodes}  team_r={metrics['team_reward']:+.2f}  "
                  f"avg50={avg:+.2f}  cov50={cov:.3f}  eps={qmix.eps:.3f}")

    elapsed = time.time() - t0
    MODELS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f"{save_name}.pt"
    qmix.save(str(model_path))
    log_path = ARTIFACTS_DIR / f"{save_name}_train.json"
    log_path.write_text(json.dumps({**log, "elapsed_sec": elapsed, "personas": persona_names}))
    print(f"saved -> {model_path}  ({elapsed:.1f}s)")
    return qmix, log


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--pool", default="deep")
    p.add_argument("--name", default="qmix")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(args.episodes, args.pool, args.name, args.seed)
