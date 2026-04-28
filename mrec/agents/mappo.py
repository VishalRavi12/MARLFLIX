"""MAPPO: decentralized actors + a centralized critic that sees the joint state.

Key differences from independent PPO:
  * One critic V(s_global) shared across all agents (sees concatenated obs).
  * Actors share parameters across agents (we set persona_id one-hot on input)
    which is the standard MAPPO trick from Yu et al. 2022.
  * GAE for advantage estimation, clipped surrogate, entropy bonus.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def _mlp(sizes: Iterable[int]) -> nn.Sequential:
    layers = []
    sizes = list(sizes)
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, n_personas: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.body = _mlp([obs_dim + n_personas, hidden, hidden])
        self.head = nn.Linear(hidden, n_actions)
        self.tanh = nn.Tanh()

    def forward(self, obs: torch.Tensor, persona_onehot: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, persona_onehot], dim=-1)
        h = self.tanh(self.body(x))
        return self.head(h)  # logits


class CentralCritic(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.net = _mlp([state_dim, hidden, hidden, 1])

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


@dataclass
class RolloutBuffer:
    obs:         list = field(default_factory=list)
    states:      list = field(default_factory=list)
    actions:     list = field(default_factory=list)
    log_probs:   list = field(default_factory=list)
    rewards:     list = field(default_factory=list)
    values:      list = field(default_factory=list)
    persona_ids: list = field(default_factory=list)
    dones:       list = field(default_factory=list)

    def add(self, obs, state, action, log_prob, reward, value, persona_id, done):
        self.obs.append(obs)
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.persona_ids.append(persona_id)
        self.dones.append(done)

    def clear(self):
        for f in [self.obs, self.states, self.actions, self.log_probs,
                  self.rewards, self.values, self.persona_ids, self.dones]:
            f.clear()

    def __len__(self):
        return len(self.obs)


class MAPPO:
    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_actions: int,
        agent_names: list[str],
        actor_lr: float = 3e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip: float = 0.2,
        ent_coef: float = 0.05,
        ent_coef_min: float = 0.01,
        ent_coef_decay: float = 0.995,
        vf_coef: float = 0.5,
        epochs: int = 4,
        batch_size: int = 256,
        hidden: int = 256,
        device: str | torch.device = "auto",
    ):
        self.agent_names = list(agent_names)
        self.n_personas = len(self.agent_names)
        self.n_actions = n_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip = clip
        self.ent_coef = ent_coef
        self.ent_coef_min = ent_coef_min
        self.ent_coef_decay = ent_coef_decay
        self.vf_coef = vf_coef
        self.epochs = epochs
        self.batch_size = batch_size

        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else
            ("cpu" if device == "auto" else device)
        )
        self.actor = Actor(obs_dim, self.n_personas, n_actions, hidden).to(self.device)
        self.critic = CentralCritic(state_dim, hidden).to(self.device)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.persona_to_idx = {n: i for i, n in enumerate(self.agent_names)}

    # ------------------------------------------------------------------ utils
    def _onehot(self, idx: int) -> torch.Tensor:
        v = torch.zeros(self.n_personas, device=self.device)
        v[idx] = 1.0
        return v

    @torch.no_grad()
    def act(self, obs: np.ndarray, persona: str, sample: bool = True):
        pid = self.persona_to_idx[persona]
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        oh = self._onehot(pid).unsqueeze(0)
        logits = self.actor(obs_t, oh)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample() if sample else logits.argmax(dim=-1)
        return int(a.item()), float(dist.log_prob(a).item())

    @torch.no_grad()
    def value(self, state: np.ndarray) -> float:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        return float(self.critic(s).item())

    # ---------------------------------------------------------------- updates
    def compute_gae(self, rewards: list[float], values: list[float], dones: list[bool], last_value: float):
        adv = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_v = last_value if t == len(rewards) - 1 else values[t + 1]
            mask = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * next_v * mask - values[t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            adv[t] = gae
        returns = adv + np.asarray(values, dtype=np.float32)
        return adv, returns

    def update(self, buffers: dict[str, RolloutBuffer], last_state: np.ndarray):
        last_value = self.value(last_state)

        # combine trajectories from all agents into a single batch
        all_obs, all_states, all_actions, all_logprobs, all_pids = [], [], [], [], []
        all_advs, all_returns = [], []
        for name, buf in buffers.items():
            if len(buf) == 0:
                continue
            adv, ret = self.compute_gae(buf.rewards, buf.values, buf.dones, last_value)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            all_obs += buf.obs
            all_states += buf.states
            all_actions += buf.actions
            all_logprobs += buf.log_probs
            all_pids += buf.persona_ids
            all_advs += adv.tolist()
            all_returns += ret.tolist()

        if not all_obs:
            return {}

        obs_t = torch.as_tensor(np.asarray(all_obs), dtype=torch.float32, device=self.device)
        st_t  = torch.as_tensor(np.asarray(all_states), dtype=torch.float32, device=self.device)
        a_t   = torch.as_tensor(all_actions, dtype=torch.long, device=self.device)
        lp_t  = torch.as_tensor(all_logprobs, dtype=torch.float32, device=self.device)
        pid_t = torch.as_tensor(all_pids, dtype=torch.long, device=self.device)
        adv_t = torch.as_tensor(all_advs, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(all_returns, dtype=torch.float32, device=self.device)

        oh = F.one_hot(pid_t, num_classes=self.n_personas).float()

        n = obs_t.shape[0]
        idx_all = np.arange(n)
        info = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "n": n, "epochs": self.epochs}

        for _ in range(self.epochs):
            np.random.shuffle(idx_all)
            for start in range(0, n, self.batch_size):
                idx = idx_all[start:start + self.batch_size]
                logits = self.actor(obs_t[idx], oh[idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(a_t[idx])
                ratio = torch.exp(logp - lp_t[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv_t[idx]
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy = dist.entropy().mean()

                v = self.critic(st_t[idx])
                critic_loss = F.smooth_l1_loss(v, ret_t[idx])

                loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy

                self.actor_opt.zero_grad()
                self.critic_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.actor_opt.step()
                self.critic_opt.step()

                info["actor_loss"] += float(actor_loss.item())
                info["critic_loss"] += float(critic_loss.item())
                info["entropy"] += float(entropy.item())

        n_updates = max(1, self.epochs * (n // self.batch_size + 1))
        for k in ("actor_loss", "critic_loss", "entropy"):
            info[k] /= n_updates
        # decay entropy bonus toward the floor (slow exploration shrink)
        self.ent_coef = max(self.ent_coef_min, self.ent_coef * self.ent_coef_decay)
        info["ent_coef"] = self.ent_coef
        return info

    def save(self, path: str):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "agent_names": self.agent_names,
        }, path)

    def load(self, path: str):
        ck = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ck["actor"])
        self.critic.load_state_dict(ck["critic"])
