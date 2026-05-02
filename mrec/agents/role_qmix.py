"""Role-based QMIX: four structurally distinct agents cooperate to recommend.

Each agent optimises one objective dimension (relevance / diversity /
novelty / quality).  Agents have *separate* Q-networks (no parameter
sharing) because their objectives are structurally different.

Action selection uses the QMIX mixing network to compute Q_tot(a) for
every candidate action and picks the action that maximises Q_tot.  This
lets the mixer balance the four role utilities given the global state.

Training: same TD(0) loss as vanilla QMIX — the team reward is the sum
of role-specific rewards from MultiAgentSeqRecEnv.

Eval (single-agent env): all role Q-nets observe the same observation;
a pseudo-state is constructed by tiling obs over n_agents.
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

from mrec.agents.qmix import EpisodeBatch, MixingNet   # reuse data structures


class _RoleNet(nn.Module):
    """Single-role Q-network — no persona conditioning needed."""
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class RoleQMIX:
    """QMIX with four role-specific Q-networks and a shared mixing network."""

    DEFAULT_ROLES = ["relevance", "diversity", "novelty", "quality"]

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_actions: int,
        role_names: list[str] | None = None,
        lr: float = 1e-4,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 1500,
        target_update: int = 200,
        buffer_size: int = 10000,
        batch_size: int = 32,
        embed_dim: int = 64,
        hidden: int = 256,
        device: str | torch.device = "auto",
    ):
        self.role_names = list(role_names or self.DEFAULT_ROLES)
        self.n_agents = len(self.role_names)
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = (eps_start - eps_end) / max(eps_decay_steps, 1)
        # keep same interface as QMIX for eval runners
        self.agent_names = self.role_names
        self.persona_to_idx = {n: i for i, n in enumerate(self.role_names)}

        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else
            ("cpu" if device == "auto" else device)
        )

        # Separate Q-network per role (no parameter sharing)
        self.q_nets = nn.ModuleList([
            _RoleNet(obs_dim, n_actions, hidden).to(self.device)
            for _ in self.role_names
        ])
        self.q_targets = nn.ModuleList([
            _RoleNet(obs_dim, n_actions, hidden).to(self.device)
            for _ in self.role_names
        ])
        for net, tgt in zip(self.q_nets, self.q_targets):
            tgt.load_state_dict(net.state_dict())

        self.mix = MixingNet(self.n_agents, state_dim, embed_dim).to(self.device)
        self.mix_target = MixingNet(self.n_agents, state_dim, embed_dim).to(self.device)
        self.mix_target.load_state_dict(self.mix.state_dict())

        all_params = (
            list(self.mix.parameters()) +
            [p for net in self.q_nets for p in net.parameters()]
        )
        self.opt = optim.Adam(all_params, lr=lr)
        self.buffer: deque = deque(maxlen=buffer_size)
        self.train_steps = 0

    # -------------------------------------------------------------- act
    @torch.no_grad()
    def _qtot_per_action(self, obs_list: list[np.ndarray], state: np.ndarray) -> np.ndarray:
        """Return Q_tot(a) for each action given per-role observations."""
        st_t = torch.as_tensor(state.astype(np.float32), device=self.device).unsqueeze(0)
        obs_ts = [
            torch.as_tensor(o.astype(np.float32), device=self.device).unsqueeze(0)
            for o in obs_list
        ]
        # q_per_role: (n_agents, n_actions)
        q_per_role = torch.stack([net(o) for net, o in zip(self.q_nets, obs_ts)]).squeeze(1)
        qtot = np.zeros(self.n_actions)
        for a in range(self.n_actions):
            q_a = q_per_role[:, a].unsqueeze(0)          # (1, n_agents)
            qtot[a] = self.mix(q_a, st_t).item()
        return qtot

    @torch.no_grad()
    def act(self, obs_per_agent: dict[str, np.ndarray]) -> dict[str, int]:
        """ε-greedy action based on joint Q_tot. All roles take the same action."""
        if random.random() < self.eps:
            a = random.randint(0, self.n_actions - 1)
        else:
            obs_list = [obs_per_agent[n] for n in self.role_names]
            # pseudo-state: concatenate all role observations
            state = np.concatenate(obs_list)
            qtot = self._qtot_per_action(obs_list, state)
            a = int(np.argmax(qtot))
        return {name: a for name in self.role_names}

    @torch.no_grad()
    def select_action(self, obs: np.ndarray) -> int:
        """Single-agent eval: all role nets see the same obs; state = tiled obs."""
        if random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        obs_list = [obs] * self.n_agents
        state = np.tile(obs, self.n_agents)
        qtot = self._qtot_per_action(obs_list, state)
        return int(np.argmax(qtot))

    # ---------------------------------------------------------- replay
    def store_episode(self, ep: EpisodeBatch):
        self.buffer.append(ep)

    def end_episode(self):
        self.eps = max(self.eps_end, self.eps - self.eps_decay)

    # ---------------------------------------------------------- update
    def update(self) -> dict | None:
        if len(self.buffer) < 100:
            return None
        batch = random.sample(self.buffer, self.batch_size)
        max_T = max(len(ep.obs) for ep in batch)
        N = self.n_agents

        obs_b  = np.zeros((self.batch_size, max_T, N, self.obs_dim), dtype=np.float32)
        nobs_b = np.zeros_like(obs_b)
        st_b   = np.zeros((self.batch_size, max_T, self.state_dim), dtype=np.float32)
        nst_b  = np.zeros_like(st_b)
        a_b = np.zeros((self.batch_size, max_T, N), dtype=np.int64)
        r_b = np.zeros((self.batch_size, max_T, N), dtype=np.float32)
        d_b = np.ones((self.batch_size, max_T), dtype=np.float32)
        mask = np.zeros((self.batch_size, max_T), dtype=np.float32)

        for i, ep in enumerate(batch):
            T = len(ep.obs)
            obs_b[i, :T]  = np.stack(ep.obs)
            nobs_b[i, :T] = np.stack(ep.next_obs)
            st_b[i, :T]   = np.stack(ep.states)
            nst_b[i, :T]  = np.stack(ep.next_states)
            a_b[i, :T]    = np.stack(ep.actions)
            r_b[i, :T]    = np.stack(ep.rewards)
            d_b[i, :T]    = np.array([float(x) for x in ep.dones])
            mask[i, :T]   = 1.0

        B, T = obs_b.shape[0], obs_b.shape[1]
        obs_t  = torch.as_tensor(obs_b, device=self.device)    # (B,T,N,D)
        nobs_t = torch.as_tensor(nobs_b, device=self.device)
        st_t   = torch.as_tensor(st_b, device=self.device)
        nst_t  = torch.as_tensor(nst_b, device=self.device)
        a_t    = torch.as_tensor(a_b, device=self.device)
        r_t    = torch.as_tensor(r_b, device=self.device).sum(dim=-1)   # team reward (B,T)
        d_t    = torch.as_tensor(d_b, device=self.device)
        mask_t = torch.as_tensor(mask, device=self.device)

        # Compute per-role Q-values — use stack (not in-place) to preserve grad graph
        q_per_role, qn_per_role = [], []
        for i, (net, tgt) in enumerate(zip(self.q_nets, self.q_targets)):
            flat_obs  = obs_t[:, :, i, :].reshape(B * T, -1)
            flat_nobs = nobs_t[:, :, i, :].reshape(B * T, -1)
            q_per_role.append(net(flat_obs).reshape(B, T, self.n_actions))
            with torch.no_grad():
                qn_per_role.append(tgt(flat_nobs).reshape(B, T, self.n_actions))

        q_all   = torch.stack(q_per_role, dim=2)    # (B, T, N, n_actions)  grad OK
        q_n_all = torch.stack(qn_per_role, dim=2)   # (B, T, N, n_actions)  no_grad

        q_taken = q_all.gather(-1, a_t.unsqueeze(-1)).squeeze(-1)       # (B,T,N)

        with torch.no_grad():
            # double-Q: online net selects action, target net evaluates
            q_next_online = torch.stack([
                net(nobs_t[:, :, i, :].reshape(B * T, -1)).reshape(B, T, self.n_actions)
                for i, net in enumerate(self.q_nets)
            ], dim=2)
            best_next = q_next_online.argmax(dim=-1, keepdim=True)
            q_next_taken = q_n_all.gather(-1, best_next).squeeze(-1)    # (B,T,N)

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
        all_params = [p for net in self.q_nets for p in net.parameters()] + list(self.mix.parameters())
        nn.utils.clip_grad_norm_(all_params, 1.0)
        self.opt.step()

        self.train_steps += 1
        if self.train_steps % self.target_update == 0:
            for net, tgt in zip(self.q_nets, self.q_targets):
                tgt.load_state_dict(net.state_dict())
            self.mix_target.load_state_dict(self.mix.state_dict())
        return {"loss": float(loss.item()), "eps": self.eps}

    # ----------------------------------------------------------- I/O
    def save(self, path: str):
        torch.save({
            "q_nets":    [net.state_dict() for net in self.q_nets],
            "mix":       self.mix.state_dict(),
            "role_names": self.role_names,
        }, path)

    def load(self, path: str):
        ck = torch.load(path, map_location=self.device)
        for net, tgt, sd in zip(self.q_nets, self.q_targets, ck["q_nets"]):
            net.load_state_dict(sd)
            tgt.load_state_dict(sd)
        self.mix.load_state_dict(ck["mix"])
        self.mix_target.load_state_dict(ck["mix"])
