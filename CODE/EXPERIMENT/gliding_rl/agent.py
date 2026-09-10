"""DQN network, optimization and observation-aware checkpoints."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import AgentConfig
from .replay import bellman_target


class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_count):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_count)
        for layer in (self.fc1, self.fc2):
            nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.uniform_(self.fc3.weight, -1e-3, 1e-3)
        nn.init.uniform_(self.fc3.bias, -0.1, 0.1)

    def forward(self, obs):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(obs)))))


class DQNAgent:
    def __init__(self, observation_config, action_table, config=None, device=None):
        self.config = config or AgentConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.obs_dim = observation_config.input_dim
        self.action_count = len(action_table)
        self.metadata = {
            "history_length": observation_config.history_length,
            "feature_names": observation_config.feature_names,
            "bounds": observation_config.bounds,
            "history_order": "newest_first",
            "action_table": tuple(action_table),
        }
        self.q = QNetwork(self.obs_dim, self.action_count).to(self.device)
        self.q_target = QNetwork(self.obs_dim, self.action_count).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.config.learning_rate)
        self.q_values, self.target_values, self.losses = [], [], []

    def act(self, obs):
        if np.random.rand() < self.config.epsilon:
            return int(np.random.randint(self.action_count))
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(1, self.obs_dim)
        with torch.no_grad():
            return int(self.q(obs).argmax(dim=1).item())

    def train_step(self, replay):
        obs, actions, reward, next_obs, done = (
            torch.as_tensor(value, device=self.device)
            for value in replay.sample(self.config.batch_size)
        )
        selected = self.q(obs).gather(1, actions.long())
        with torch.no_grad():
            next_value = self.q_target(next_obs).max(dim=1, keepdim=True)[0]
            target = bellman_target(reward, done, next_value, self.config.gamma)
        loss = F.mse_loss(selected, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            for source, destination in zip(self.q.parameters(), self.q_target.parameters()):
                destination.mul_(1.0 - self.config.tau).add_(source, alpha=self.config.tau)
        self.q_values.append(float(selected.mean().detach().item()))
        self.target_values.append(float(target.mean().item()))
        self.losses.append(float(loss.item()))
        return self.losses[-1]

    def snapshot(self):
        """Portable CPU weights instead of pickling an entire live agent."""
        return {
            "metadata": self.metadata,
            "q": {key: value.detach().cpu().clone() for key, value in self.q.state_dict().items()},
            "q_target": {key: value.detach().cpu().clone() for key, value in self.q_target.state_dict().items()},
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.snapshot(), path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get("metadata") != self.metadata:
            raise ValueError("Checkpoint observation history, features, scaling or actions differ; train a fresh agent")
        self.q.load_state_dict(checkpoint["q"])
        self.q_target.load_state_dict(checkpoint["q_target"])
