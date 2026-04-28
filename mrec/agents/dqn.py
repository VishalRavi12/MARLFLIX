"""DQN agent for the embedding-based MovieRecEnv."""
from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 50000):
        self.buf: deque = deque(maxlen=capacity)

    def push(self, s, a, r, ns, d):
        self.buf.append((s, a, r, ns, float(d)))

    def sample(self, n: int, device: torch.device):
        batch = random.sample(self.buf, n)
        s, a, r, ns, d = zip(*batch)
        return (
            torch.as_tensor(np.asarray(s), dtype=torch.float32, device=device),
            torch.as_tensor(a, dtype=torch.long, device=device),
            torch.as_tensor(r, dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(ns), dtype=torch.float32, device=device),
            torch.as_tensor(d, dtype=torch.float32, device=device),
        )

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float = 5e-4,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 1500,
        buffer_size: int = 50000,
        batch_size: int = 128,
        target_update: int = 500,
        hidden: int = 256,
        device: str | torch.device = "auto",
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = (eps_start - eps_end) / max(eps_decay_steps, 1)

        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else
            ("cpu" if device == "auto" else device)
        )
        self.online = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.target = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.opt = optim.Adam(self.online.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = ReplayBuffer(buffer_size)
        self.steps = 0

    def act(self, obs: np.ndarray) -> int:
        if random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online(t).argmax(dim=1).item())

    def act_greedy(self, obs: np.ndarray) -> int:
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online(t).argmax(dim=1).item())

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return self.online(t).squeeze(0).cpu().numpy()

    def store(self, s, a, r, ns, done):
        self.buffer.push(s, a, r, ns, done)

    def train_step(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, ns, d = self.buffer.sample(self.batch_size, self.device)
        q = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_a = self.online(ns).argmax(dim=1)             # double-DQN
            q_next = self.target(ns).gather(1, next_a.unsqueeze(1)).squeeze(1)
            target = r + self.gamma * q_next * (1.0 - d)
        loss = self.loss_fn(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 1.0)
        self.opt.step()
        self.steps += 1
        if self.steps % self.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def end_episode(self):
        self.eps = max(self.eps_end, self.eps - self.eps_decay)

    def save(self, path: str | Path):
        torch.save({
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "steps": self.steps,
            "eps": self.eps,
        }, str(path))

    def load(self, path: str | Path):
        ck = torch.load(str(path), map_location=self.device)
        self.online.load_state_dict(ck["online"])
        self.target.load_state_dict(ck["target"])
        self.steps = ck.get("steps", 0)
        self.eps = ck.get("eps", self.eps_end)
