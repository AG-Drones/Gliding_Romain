# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 15:00:53 2026

@author: poletti
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    # def __init__(self, obs_dim):
    #     super().__init__()
    #     self.net = nn.Sequential(
    #         nn.Linear(obs_dim, 128), nn.ReLU(),
    #         nn.Linear(128, 128), nn.ReLU(),
    #         nn.Linear(128, 3)  # Q-values for [-1,0,1]
    #     )
    
    def __init__(self, obs_dim,out_dim):
        super().__init__()
    
        self.fc1 = nn.Linear(obs_dim, 32)
        self.fc2 = nn.Linear(32,32)
        self.fc3 = nn.Linear(32, out_dim)
    
        self._init_weights()
        
        
    def _init_weights(self):
        # Hidden layers → Kaiming (good for ReLU)
        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity='relu')
        nn.init.zeros_(self.fc1.bias)

        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity='relu')
        nn.init.zeros_(self.fc2.bias)

        # Output layer: small weights (very important in RL)
        # nn.init.uniform_(self.fc3.weight, -0.05, 0.05)
        # nn.init.uniform_(self.fc3.bias, -0.1, 0.1)
        
        nn.init.uniform_(self.fc3.weight, -1e-3, 1e-3)
        nn.init.uniform_(self.fc3.bias, -0.1, 0.1)
        #nn.init.zeros_(self.fc3.bias)
    


    # def forward(self, x):
    #     return self.net(x)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
    

