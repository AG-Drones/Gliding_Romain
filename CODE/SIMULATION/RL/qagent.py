# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 15:01:18 2026

@author: poletti
"""

import numpy as np

import torch
import torch.nn.functional as F

from qnet import QNetwork
from buffer import ReplayBuffer

#DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE = torch.device("cpu")

def soft_update(target, source, tau):
    with torch.no_grad():
        for p_targ, p in zip(target.parameters(), source.parameters()):
            p_targ.data.mul_(1.0 - tau)
            p_targ.data.add_(tau * p.data)

class DQNAgent:
    def __init__(self, DQN_OBS_DIM, DQN_OUT_DIM, LR_Q, DQN_GAMMA, DQN_tau, EPSILON_REF):
        self.q = QNetwork(DQN_OBS_DIM, DQN_OUT_DIM).to(DEVICE)
        self.q_target = QNetwork(DQN_OBS_DIM, DQN_OUT_DIM).to(DEVICE)
        self.q_target.load_state_dict(self.q.state_dict())

        self.opt = torch.optim.Adam(self.q.parameters(), lr=LR_Q)
        self.DQN_OBS_DIM = DQN_OBS_DIM
        self.epsilon   =  EPSILON_REF  # exploration
        self.DQN_GAMMA = DQN_GAMMA
        self.DQN_tau   = DQN_tau
        
        # Bookeeping
        self.q_list =[]
        self.target_q_list = []
    def act(self, obs):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.DQN_OBS_DIM)
    
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=DEVICE)
    
        with torch.no_grad():
            q_values = self.q(obs_t)
    
        return torch.argmax(q_values).item()


    def train_step(self, replay):
        obs, act, rew, next_obs, done = replay.sample(replay.batch_size)
        
        device = next(self.q.parameters()).device
        
        obs = obs.to(device=device, dtype=torch.float32)
        next_obs = next_obs.to(device=device, dtype=torch.float32)
        act_idx = act.to(device=device, dtype=torch.long)
        rew = rew.to(device=device, dtype=torch.float32)
        done = done.to(device=device, dtype=torch.float32)
    
        # act is now already an index: shape (batch, 1)
        #act_idx = act.long()
        act_idx = act.to(device=device, dtype=torch.long)
        
        q_values = self.q(obs)
        q_selected = q_values.gather(1, act_idx)
    
        with torch.no_grad():
            next_q = self.q_target(next_obs)
            next_q_max = next_q.max(dim=1, keepdim=True)[0]
    
            target = rew + self.DQN_GAMMA  * next_q_max  # * (1 - done)
    
        loss = F.mse_loss(q_selected, target)
        
        self.q_list.append(torch.mean(q_selected).detach().numpy())
        self.target_q_list.append(torch.mean(target).detach().numpy())
    
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
    
        # soft target update
        tau = self.DQN_tau
        for p, p_targ in zip(self.q.parameters(), self.q_target.parameters()):
            p_targ.data.mul_(1.0 - tau)
            p_targ.data.add_(tau * p.data)
                    
        return float(loss.item())