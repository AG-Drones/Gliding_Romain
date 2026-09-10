"""Replay stores complete stacked observations, never cross-episode windows."""

import numpy as np


class ReplayBuffer:
    def __init__(self, obs_dim, capacity):
        self.capacity = int(capacity)
        if self.capacity < 1 or obs_dim < 1:
            raise ValueError("Replay capacity and observation dimension must be positive")
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.act = np.zeros((self.capacity, 1), dtype=np.int64)
        self.rew = np.zeros((self.capacity, 1), dtype=np.float32)
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)

    def add(self, obs, action, reward, next_obs, done):
        expected = self.obs.shape[1:]
        if np.shape(obs) != expected or np.shape(next_obs) != expected:
            raise ValueError(f"Replay expects stacked observations of shape {expected}")
        self.obs[self.ptr] = obs
        self.act[self.ptr, 0] = action
        self.rew[self.ptr, 0] = reward
        self.next_obs[self.ptr] = next_obs
        self.done[self.ptr, 0] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size == 0:
            raise ValueError("Cannot sample an empty replay buffer")
        indices = np.random.randint(0, self.size, size=batch_size)
        return tuple(array[indices] for array in
                     (self.obs, self.act, self.rew, self.next_obs, self.done))


def bellman_target(reward, done, next_value, gamma):
    """Works with NumPy arrays or torch tensors; terminal states do not bootstrap."""
    return reward + gamma * (1.0 - done) * next_value
