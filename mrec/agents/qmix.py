"""QMIX: per-agent Q-networks combined by a monotonic mixing network.

Implements the formulation from Rashid et al. 2018:
  Q_tot(tau, u) = f_mix(Q_1(tau_1,u_1), ..., Q_n(tau_n,u_n); s)
with f_mix non-decreasing in each Q_i, enforced by taking abs() of the
hyper-network weights. The hyper-network is conditioned on the global
state s.

We use full-episode replay (a list of transitions per episode) and train
on TD(0) of Q_tot. Per-agent Q-networks share parameters (param-sharing
with persona-id one-hot input) — same trick as MAPPO.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


@dataclass
class EpisodeBatch:
    obs:       list = field(default_factory=list)        # T x N x obs_dim
    states:    list = field(default_factory=list)        # T x state_dim
    actions:   list = field(default_factory=list)        # T x N
    rewards:   list = field(default_factory=list)        # T x N
    next_obs:  list = field(default_factory=list)
    next_states: list = field(default_factory=list)
    dones:     list = field(default_factory=list)


class AgentQNet(nn.Module):
    def __init__(self, obs_dim: int, n_personas: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + n_personas, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor, persona_oh: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, persona_oh], dim=-1))


class MixingNet(nn.Module):
    """Monotonic mixer (positive weights from hyper-net)."""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 64, hyper_hidden: int = 128):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim

        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
            nn.Linear(hyper_hidden, n_agents * embed_dim),
        )
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
            nn.Linear(hyper_hidden, embed_dim),
        )
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden), nn.ReLU(),
            nn.Linear(hyper_hidden, 1),
        )

    def forward(self, agent_qs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # agent_qs: (B, N), state: (B, S)
        B = agent_qs.shape[0]
        w1 = torch.abs(self.hyper_w1(state)).view(B, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(B, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), w1) + b1)        # (B, 1, E)
        w2 = torch.abs(self.hyper_w2(state)).view(B, self.embed_dim, 1)
        b2 = self.hyper_b2(state).view(B, 1, 1)
        out = torch.bmm(hidden, w2) + b2                                  # (B, 1, 1)
        return out.view(B)


class QMIX:
    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_actions: int,
        agent_names: list[str],
        lr: float = 5e-4,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 1500,
        target_update: int = 200,
        buffer_size: int = 5000,
        batch_size: int = 32,
        embed_dim: int = 64,
        hidden: int = 256,
        device: str | torch.device = "auto",
    ):
        self.agent_names = list(agent_names)
        self.n_agents = len(self.agent_names)
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = (eps_start - eps_end) / max(eps_decay_steps, 1)
        self.persona_to_idx = {n: i for i, n in enumerate(self.agent_names)}

        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else
            ("cpu" if device == "auto" else device)
        )
        self.q = AgentQNet(obs_dim, self.n_agents, n_actions, hidden).to(self.device)
        self.q_target = AgentQNet(obs_dim, self.n_agents, n_actions, hidden).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.mix = MixingNet(self.n_agents, state_dim, embed_dim).to(self.device)
        self.mix_target = MixingNet(self.n_agents, state_dim, embed_dim).to(self.device)
        self.mix_target.load_state_dict(self.mix.state_dict())

        params = list(self.q.parameters()) + list(self.mix.parameters())
        self.opt = optim.Adam(params, lr=lr)
        self.buffer: deque = deque(maxlen=buffer_size)
        self.train_steps = 0

    # ---------------------------------------------------------------- helpers
    def _onehots(self, n: int = 1) -> torch.Tensor:
        eye = torch.eye(self.n_agents, device=self.device)
        return eye.unsqueeze(0).expand(n, -1, -1)  # (n, N_agents, N_agents)

    @torch.no_grad()
    def act(self, obs_per_agent: dict[str, np.ndarray]) -> dict[str, int]:
        actions = {}
        for name in self.agent_names:
            if random.random() < self.eps:
                actions[name] = random.randint(0, self.n_actions - 1)
                continue
            o = torch.as_tensor(obs_per_agent[name], dtype=torch.float32, device=self.device).unsqueeze(0)
            pid = self.persona_to_idx[name]
            oh = F.one_hot(torch.tensor([pid], device=self.device), self.n_agents).float()
            qs = self.q(o, oh)
            actions[name] = int(qs.argmax(dim=-1).item())
        return actions

    def store_episode(self, ep: EpisodeBatch):
        self.buffer.append(ep)

    def end_episode(self):
        self.eps = max(self.eps_end, self.eps - self.eps_decay)

    # ----------------------------------------------------------------- update
    def update(self) -> dict | None:
        if len(self.buffer) < self.batch_size:
            return None
        batch = random.sample(self.buffer, self.batch_size)
        max_T = max(len(ep.obs) for ep in batch)
        N = self.n_agents

        # pad to max_T
        obs_b = np.zeros((self.batch_size, max_T, N, batch[0].obs[0].shape[-1]), dtype=np.float32)
        nobs_b = np.zeros_like(obs_b)
        st_b  = np.zeros((self.batch_size, max_T, batch[0].states[0].shape[-1]), dtype=np.float32)
        nst_b = np.zeros_like(st_b)
        a_b = np.zeros((self.batch_size, max_T, N), dtype=np.int64)
        r_b = np.zeros((self.batch_size, max_T, N), dtype=np.float32)
        d_b = np.ones((self.batch_size, max_T), dtype=np.float32)  # 1 = done/pad
        mask = np.zeros((self.batch_size, max_T), dtype=np.float32)

        for i, ep in enumerate(batch):
            T = len(ep.obs)
            obs_b[i, :T]  = np.stack(ep.obs)            # ep.obs[t] is (N, obs_dim)
            nobs_b[i, :T] = np.stack(ep.next_obs)
            st_b[i, :T]   = np.stack(ep.states)
            nst_b[i, :T]  = np.stack(ep.next_states)
            a_b[i, :T]    = np.stack(ep.actions)
            r_b[i, :T]    = np.stack(ep.rewards)
            d_b[i, :T]    = np.array([float(x) for x in ep.dones])
            mask[i, :T]   = 1.0

        obs_t  = torch.as_tensor(obs_b, device=self.device)
        nobs_t = torch.as_tensor(nobs_b, device=self.device)
        st_t   = torch.as_tensor(st_b, device=self.device)
        nst_t  = torch.as_tensor(nst_b, device=self.device)
        a_t    = torch.as_tensor(a_b, device=self.device)
        r_t    = torch.as_tensor(r_b, device=self.device).sum(dim=-1)  # team reward (B, T)
        d_t    = torch.as_tensor(d_b, device=self.device)
        mask_t = torch.as_tensor(mask, device=self.device)

        B, T = obs_t.shape[0], obs_t.shape[1]
        # build persona onehots once: (B*T*N, N)
        persona_oh = torch.eye(N, device=self.device).unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1)

        flat_obs   = obs_t.reshape(B * T * N, -1)
        flat_nobs  = nobs_t.reshape(B * T * N, -1)
        flat_pers  = persona_oh.reshape(B * T * N, -1)

        q_all = self.q(flat_obs, flat_pers).reshape(B, T, N, self.n_actions)
        q_taken = q_all.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)         # (B, T, N)

        with torch.no_grad():
            # double-Q: use online net to pick action, target net to value it
            q_next_online = self.q(flat_nobs, flat_pers).reshape(B, T, N, self.n_actions)
            best_next = q_next_online.argmax(dim=-1, keepdim=True)
            q_next_target = self.q_target(flat_nobs, flat_pers).reshape(B, T, N, self.n_actions)
            q_next_taken = q_next_target.gather(-1, best_next).squeeze(-1)

        flat_st  = st_t.reshape(B * T, -1)
        flat_nst = nst_t.reshape(B * T, -1)
        q_tot      = self.mix(q_taken.reshape(B * T, N), flat_st).reshape(B, T)
        with torch.no_grad():
            q_tot_next = self.mix_target(q_next_taken.reshape(B * T, N), flat_nst).reshape(B, T)
            target = r_t + self.gamma * q_tot_next * (1 - d_t)

        td = (q_tot - target) ** 2
        loss = (td * mask_t).sum() / mask_t.sum().clamp(min=1.0)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(self.q.parameters()) + list(self.mix.parameters()), 5.0)
        self.opt.step()

        self.train_steps += 1
        if self.train_steps % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())
            self.mix_target.load_state_dict(self.mix.state_dict())
        return {"loss": float(loss.item()), "eps": self.eps}

    def save(self, path: str):
        torch.save({
            "q": self.q.state_dict(),
            "mix": self.mix.state_dict(),
            "agent_names": self.agent_names,
        }, path)

    def load(self, path: str):
        ck = torch.load(path, map_location=self.device)
        self.q.load_state_dict(ck["q"])
        self.q_target.load_state_dict(ck["q"])
        self.mix.load_state_dict(ck["mix"])
        self.mix_target.load_state_dict(ck["mix"])
