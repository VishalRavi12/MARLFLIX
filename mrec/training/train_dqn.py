"""Train a single-agent DQN on the sequential recommendation environment."""
from __future__ import annotations

import json
import time

import numpy as np

from mrec.agents.dqn import DQNAgent
from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.rec_env import SequentialRecEnv
from mrec.env.personas import SEQ_PERSONAS


def _curriculum_k(ep: int, n_episodes: int, k_start: int = 3, k_end: int = 10) -> int:
    frac = min(ep / max(int(0.6 * n_episodes), 1), 1.0)
    return int(k_start + frac * (k_end - k_start))


def train(
    n_episodes: int = 5000,
    pool: str = "deep",
    seed: int = 0,
    save_name: str = "dqn",
    persona: str | None = None,
):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    reward_fn = SEQ_PERSONAS.get(persona) if persona else None

    env = SequentialRecEnv(proc, embeds, pool=pool, reward_fn=reward_fn)
    agent = DQNAgent(
        obs_dim=env.obs_dim,
        n_actions=env.action_space.n,
        eps_decay_steps=int(0.7 * n_episodes),
    )

    ckpt_every = max(1, n_episodes // 5)
    ckpt_dir = MODELS_DIR / "checkpoints"

    rewards, losses, ilds = [], [], []
    t0 = time.time()
    for ep in range(1, n_episodes + 1):
        env.K = _curriculum_k(ep, n_episodes)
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
        ilds.append(float(env._ild))
        if ep % ckpt_every == 0 or ep == 1:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            agent.save(ckpt_dir / f"{save_name}_ep{ep}.pt")
        if ep % 50 == 0 or ep == 1:
            avg = float(np.mean(rewards[-50:]))
            print(f"  ep {ep:>4}/{n_episodes}  reward={total:+6.2f}  avg50={avg:+6.2f}  eps={agent.eps:.3f}")

    elapsed = time.time() - t0
    MODELS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    agent.save(MODELS_DIR / f"{save_name}.pt")
    (ARTIFACTS_DIR / f"{save_name}_train.json").write_text(json.dumps({
        "rewards": rewards, "losses": losses, "ild": ilds,
        "elapsed_sec": elapsed, "pool": pool, "persona": persona,
    }))
    print(f"saved -> {MODELS_DIR / save_name}.pt  ({elapsed:.1f}s)")
    return agent, rewards, losses


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--pool", default="deep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="dqn")
    p.add_argument("--persona", default=None)
    args = p.parse_args()
    train(args.episodes, args.pool, args.seed, args.name, args.persona)
