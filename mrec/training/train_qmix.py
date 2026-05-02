"""Train QMIX on the multi-agent sequential recommendation environment."""
from __future__ import annotations

import json
import time
from collections import defaultdict

import numpy as np

from mrec.agents.qmix import QMIX, EpisodeBatch
from mrec.config import ARTIFACTS_DIR, MODELS_DIR
from mrec.data.embeddings import load_embeddings
from mrec.data.ingest import load_processed
from mrec.env.pettingzoo_env import MARLRecEnv
from mrec.env.personas import make_seq_persona_set


def _curriculum_k(ep: int, n_episodes: int, k_start: int = 3, k_end: int = 10) -> int:
    frac = min(ep / max(int(0.6 * n_episodes), 1), 1.0)
    return int(k_start + frac * (k_end - k_start))


def run_episode(env: MARLRecEnv, qmix: QMIX) -> tuple[EpisodeBatch, dict]:
    obs, _ = env.reset()
    state = env.state()
    ep = EpisodeBatch()
    metrics = {"team_reward": 0.0}
    while env.agents:
        actions = qmix.act(obs)
        cur_obs = obs
        cur_state = state
        nobs, rewards, terminations, truncations, _ = env.step(actions)
        nstate = env.state()
        all_done = not env.agents
        order = qmix.agent_names
        ep.obs.append(np.stack([cur_obs[n] for n in order]))
        ep.next_obs.append(np.stack([nobs[n] for n in order]))
        ep.states.append(cur_state)
        ep.next_states.append(nstate)
        ep.actions.append(np.array([actions[n] for n in order], dtype=np.int64))
        ep.rewards.append(np.array([rewards[n] for n in order], dtype=np.float32))
        ep.dones.append(all_done)
        metrics["team_reward"] += sum(rewards.values())
        obs, state = nobs, nstate

    metrics["coverage"] = len(set().union(*(s.rec_set for s in env.slots))) / max(len(env.pool_idx), 1)
    metrics["ild"] = float(np.mean([s.ild for s in env.slots]))
    return ep, metrics


def train(
    n_episodes: int = 10000,
    pool: str = "deep",
    save_name: str = "qmix",
    seed: int = 0,
    persona_names: list[str] | None = None,
    update_every: int = 2,
):
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    persona_names = persona_names or ["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"]
    personas = make_seq_persona_set(persona_names)
    env = MARLRecEnv(proc, embeds, personas, pool=pool, seed=seed)

    qmix = QMIX(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        n_actions=env.n_actions,
        agent_names=persona_names,
        eps_decay_steps=int(0.7 * n_episodes),
    )

    ckpt_every = max(1, n_episodes // 5)
    ckpt_dir = MODELS_DIR / "checkpoints"

    log = defaultdict(list)
    t0 = time.time()
    for ep in range(1, n_episodes + 1):
        env.K = _curriculum_k(ep, n_episodes)
        episode, metrics = run_episode(env, qmix)
        qmix.store_episode(episode)
        qmix.end_episode()
        if ep % update_every == 0:
            for _ in range(5):
                upd = qmix.update()
            if upd is not None:
                log["loss"].append(upd["loss"])
        log["team_reward"].append(metrics["team_reward"])
        log["coverage"].append(metrics["coverage"])
        log["ild"].append(metrics["ild"])
        if ep % ckpt_every == 0 or ep == 1:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            qmix.save(str(ckpt_dir / f"{save_name}_ep{ep}.pt"))
        if ep % 50 == 0 or ep == 1:
            avg = float(np.mean(log["team_reward"][-50:]))
            cov = float(np.mean(log["coverage"][-50:]))
            print(f"  ep {ep:>4}/{n_episodes}  team_r={metrics['team_reward']:+.2f}  "
                  f"avg50={avg:+.2f}  cov50={cov:.3f}  eps={qmix.eps:.3f}")

    elapsed = time.time() - t0
    MODELS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    qmix.save(str(MODELS_DIR / f"{save_name}.pt"))
    (ARTIFACTS_DIR / f"{save_name}_train.json").write_text(
        json.dumps({**log, "elapsed_sec": elapsed, "personas": persona_names})
    )
    print(f"saved -> {MODELS_DIR / save_name}.pt  ({elapsed:.1f}s)")
    return qmix, log


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=10000)
    p.add_argument("--pool", default="deep")
    p.add_argument("--name", default="qmix")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(args.episodes, args.pool, args.name, args.seed)
