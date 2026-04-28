"""Train a single-agent DQN on the embedding-based MovieRecEnv."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from mrec.agents.dqn import DQNAgent
from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.movie_env import MovieRecEnv


def train(
    n_episodes: int = 800,
    pool: str = "deep",
    seed: int = 0,
    save_name: str = "dqn",
    persona: str | None = None,
):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    if persona is not None:
        from mrec.env.personas import PERSONAS
        reward_fn = PERSONAS[persona].reward_fn
    else:
        reward_fn = None

    env = MovieRecEnv(proc, movie_embeddings=embeds, pool=pool, reward_fn=reward_fn)
    agent = DQNAgent(
        obs_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        eps_decay_steps=int(0.7 * n_episodes),
    )
    rewards = []
    losses = []
    t0 = time.time()
    for ep in range(1, n_episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        total = 0.0
        ep_losses = []
        done = False
        while not done:
            a = agent.act(obs)
            nobs, r, term, trunc, _ = env.step(a)
            done = term or trunc
            agent.store(obs, a, r, nobs, done)
            loss = agent.train_step()
            if loss is not None:
                ep_losses.append(loss)
            obs = nobs
            total += r
        agent.end_episode()
        rewards.append(total)
        losses.append(float(np.mean(ep_losses)) if ep_losses else 0.0)
        if ep % 50 == 0 or ep == 1:
            avg = float(np.mean(rewards[-50:]))
            print(f"  ep {ep:>4}/{n_episodes}  reward={total:+6.2f}  avg50={avg:+6.2f}  eps={agent.eps:.3f}")
    elapsed = time.time() - t0

    MODELS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / f"{save_name}.pt"
    agent.save(model_path)
    log_path = ARTIFACTS_DIR / f"{save_name}_train.json"
    log_path.write_text(json.dumps({
        "rewards": rewards, "losses": losses,
        "elapsed_sec": elapsed, "pool": pool, "persona": persona,
    }))
    print(f"saved -> {model_path}  ({elapsed:.1f}s)")
    return agent, rewards, losses


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--pool", default="deep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="dqn")
    p.add_argument("--persona", default=None)
    args = p.parse_args()
    train(args.episodes, args.pool, args.seed, args.name, args.persona)
