"""Replay buffer for one-dimensional continuous SAC actions."""

import numpy as np


class SACReplayBuffer:
    def __init__(self, observation_dim, capacity, action_dim=1):
        self.capacity = int(capacity)
        if min(observation_dim, self.capacity, action_dim) < 1:
            raise ValueError("Replay dimensions and capacity must be positive")
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((self.capacity, observation_dim), dtype=np.float32)
        self.action = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)

    def add(self, obs, action, reward, next_obs, done):
        if np.shape(obs) != self.obs.shape[1:] or np.shape(next_obs) != self.obs.shape[1:]:
            raise ValueError(f"Replay expects observations of shape {self.obs.shape[1:]}")
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != self.action.shape[1:]:
            raise ValueError(f"Replay expects actions of shape {self.action.shape[1:]}")
        self.obs[self.ptr] = obs
        self.action[self.ptr] = action
        self.reward[self.ptr, 0] = reward
        self.next_obs[self.ptr] = next_obs
        self.done[self.ptr, 0] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size == 0:
            raise ValueError("Cannot sample an empty replay buffer")
        index = np.random.randint(0, self.size, size=batch_size)
        return tuple(array[index] for array in
                     (self.obs, self.action, self.reward, self.next_obs, self.done))
