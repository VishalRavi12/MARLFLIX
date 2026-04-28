"""Quick smoke test: env reset, random rollout, 5-episode tiny train of each agent."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from mrec.data.ingest import load_processed
from mrec.data.embeddings import load_embeddings
from mrec.env.movie_env import MovieRecEnv
from mrec.env.multiagent_env import MultiAgentMovieEnv
from mrec.env.personas import make_persona_set


def smoke_single():
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    env = MovieRecEnv(proc, movie_embeddings=embeds, pool="deep")
    obs, info = env.reset(seed=0)
    print(f"single-agent obs dim={obs.shape}, n_movies={env.n_movies}, n_genres={env.n_genres}")
    total = 0.0
    for _ in range(env.max_steps):
        obs, r, t, tr, info = env.step(env.action_space.sample())
        total += r
        if t or tr: break
    print(f"  random episode reward: {total:+.2f}, n_watched={info['n_watched']}")


def smoke_marl():
    proc = load_processed()
    embeds = load_embeddings()["Q"]
    personas = make_persona_set(["explorer", "loyalist", "follower", "niche_hunter", "mood_switcher"])
    env = MultiAgentMovieEnv(proc, embeds, personas, pool="deep", seed=0)
    obs, state = env.reset()
    print(f"marl obs dim={env.obs_dim}, state dim={env.state_dim}, agents={env.agent_names}")
    rng = np.random.default_rng(0)
    for _ in range(8):
        actions = {n: int(rng.integers(0, env.n_actions)) for n in env.agent_names}
        obs, rewards, dones, all_done, state, _ = env.step(actions)
        print(f"  rewards: {{{', '.join(f'{n}: {r:+.2f}' for n,r in rewards.items())}}}  cov={len(set().union(*(s.watched for s in env.slots)))/len(env.pool_idx):.3f}")
        if all_done: break


if __name__ == "__main__":
    smoke_single()
    smoke_marl()
