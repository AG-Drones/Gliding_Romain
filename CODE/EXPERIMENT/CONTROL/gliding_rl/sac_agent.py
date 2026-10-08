"""One-dimensional Soft Actor-Critic agent for continuous pitch targets."""

from pathlib import Path
from math import log

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .sac_config import SACAgentConfig


class Actor(nn.Module):
    def __init__(self, observation_dim, action_dim=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(observation_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.mean = nn.Linear(128, action_dim)
        self.log_std = nn.Linear(128, action_dim)

    def distribution_parameters(self, obs):
        hidden = self.body(obs)
        return self.mean(hidden), self.log_std(hidden).clamp(-5.0, 2.0)

    def sample(self, obs):
        mean, log_std = self.distribution_parameters(obs)
        distribution = torch.distributions.Normal(mean, log_std.exp())
        raw_action = distribution.rsample()
        action = torch.tanh(raw_action)
        log_probability = distribution.log_prob(raw_action)
        log_probability -= torch.log(1.0 - action.pow(2) + 1e-6)
        return action, log_probability.sum(dim=-1, keepdim=True)

    def deterministic(self, obs):
        mean, _ = self.distribution_parameters(obs)
        return torch.tanh(mean)


class Critic(nn.Module):
    def __init__(self, observation_dim, action_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim + action_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs, action):
        return self.net(torch.cat((obs, action), dim=-1))


class SACAgent:
    artifact_prefix = "saccontrol"

    def __init__(self, observation_config, control_config, config=None, device=None):
        self.config = config or SACAgentConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.observation_dim = observation_config.input_dim
        self.actor = Actor(self.observation_dim).to(self.device)
        self.q1 = Critic(self.observation_dim).to(self.device)
        self.q2 = Critic(self.observation_dim).to(self.device)
        self.q1_target = Critic(self.observation_dim).to(self.device)
        self.q2_target = Critic(self.observation_dim).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.config.actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=self.config.critic_learning_rate,
        )
        self.log_alpha = torch.tensor(
            log(self.config.initial_alpha), dtype=torch.float32,
            device=self.device, requires_grad=self.config.automatic_entropy_tuning,
        )
        self.alpha_optimizer = (torch.optim.Adam([self.log_alpha], lr=self.config.alpha_learning_rate)
                                if self.config.automatic_entropy_tuning else None)
        self.environment_steps = 0
        self.q_values, self.target_values, self.losses = [], [], []
        self.actor_losses, self.alpha_losses, self.alpha_values = [], [], []
        self.metadata = {
            "algorithm": "SAC",
            "history_length": observation_config.history_length,
            "feature_names": observation_config.feature_names,
            "bounds": observation_config.bounds,
            "history_order": "newest_first",
            "action": "absolute_pitch_target_normalized_to_minus_one_plus_one",
            "desired_pitch_limit": control_config.desired_pitch_limit,
            "motor_step_angle": control_config.motor_step_angle,
            "maximum_pulses_per_decision": control_config.maximum_pulses_per_decision,
        }

    @property
    def alpha(self):
        return self.log_alpha.detach().exp()

    def act(self, observation, deterministic=False):
        observation = torch.as_tensor(
            observation, dtype=torch.float32, device=self.device,
        ).reshape(1, self.observation_dim)
        with torch.no_grad():
            action = (self.actor.deterministic(observation) if deterministic
                      else self.actor.sample(observation)[0])
        return float(action.cpu().item())

    def train_step(self, replay):
        obs, action, reward, next_obs, done = (
            torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for value in replay.sample(self.config.batch_size)
        )
        with torch.no_grad():
            next_action, next_log_probability = self.actor.sample(next_obs)
            next_q = torch.minimum(
                self.q1_target(next_obs, next_action),
                self.q2_target(next_obs, next_action),
            ) - self.alpha * next_log_probability
            target = reward + self.config.gamma * (1.0 - done) * next_q

        q1, q2 = self.q1(obs, action), self.q2(obs, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        for parameter in list(self.q1.parameters()) + list(self.q2.parameters()):
            parameter.requires_grad_(False)
        sampled_action, log_probability = self.actor.sample(obs)
        actor_loss = (self.alpha * log_probability - torch.minimum(
            self.q1(obs, sampled_action), self.q2(obs, sampled_action))).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        for parameter in list(self.q1.parameters()) + list(self.q2.parameters()):
            parameter.requires_grad_(True)

        if self.alpha_optimizer is not None:
            alpha_loss = -(
                self.log_alpha * (log_probability + self.config.target_entropy).detach()
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha_loss_value = float(alpha_loss.item())
        else:
            alpha_loss_value = 0.0

        with torch.no_grad():
            for source, target_network in ((self.q1, self.q1_target),
                                           (self.q2, self.q2_target)):
                for source_parameter, target_parameter in zip(
                        source.parameters(), target_network.parameters()):
                    target_parameter.mul_(1.0 - self.config.tau).add_(
                        source_parameter, alpha=self.config.tau)

        self.q_values.append(float(torch.minimum(q1, q2).mean().detach().item()))
        self.target_values.append(float(target.mean().item()))
        self.losses.append(float(critic_loss.item()))
        self.actor_losses.append(float(actor_loss.item()))
        self.alpha_losses.append(alpha_loss_value)
        self.alpha_values.append(float(self.alpha.item()))
        return self.losses[-1]

    def snapshot(self):
        def cpu_state(network):
            return {key: value.detach().cpu().clone()
                    for key, value in network.state_dict().items()}
        return {
            "metadata": self.metadata,
            "actor": cpu_state(self.actor),
            "q1": cpu_state(self.q1), "q2": cpu_state(self.q2),
            "q1_target": cpu_state(self.q1_target),
            "q2_target": cpu_state(self.q2_target),
            "alpha": float(self.alpha.item()),
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = self.snapshot()
        checkpoint.update(
            actor_optimizer=self.actor_optimizer.state_dict(),
            critic_optimizer=self.critic_optimizer.state_dict(),
            alpha_optimizer=(self.alpha_optimizer.state_dict()
                             if self.alpha_optimizer is not None else None),
            log_alpha=self.log_alpha.detach().cpu(),
            environment_steps=self.environment_steps,
        )
        torch.save(checkpoint, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get("metadata") != self.metadata:
            raise ValueError("SAC checkpoint observation or action definition differs")
        for name in ("actor", "q1", "q2", "q1_target", "q2_target"):
            getattr(self, name).load_state_dict(checkpoint[name])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        with torch.no_grad():
            self.log_alpha.copy_(checkpoint["log_alpha"])
        if self.alpha_optimizer is not None and checkpoint["alpha_optimizer"] is not None:
            self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer"])
        self.environment_steps = int(checkpoint.get("environment_steps", 0))
