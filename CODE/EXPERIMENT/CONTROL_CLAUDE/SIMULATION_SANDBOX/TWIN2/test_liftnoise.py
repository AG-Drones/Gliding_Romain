# -*- coding: utf-8 -*-
"""
Created on Sun Nov 15 10:58:56 2026

@author: poletti
"""

import numpy as np
import matplotlib.pyplot as plt

lift = 40*np.ones(100)
dt = 0.005

theta, mu, sigma = 100, 0., 10
rng = np.random.default_rng(0)  # Create once, outside the episode function

rho = np.exp(-theta * dt)
noise_std = sigma * np.sqrt((1. - rho**2) / (2. * theta))

# Before each plant episode: initialize from the stationary distribution
noise = rng.normal(mu, sigma / np.sqrt(2. * theta))

# Inside the simulation loop
measured_lift = []
for i in range(len(lift)):
    #noise = mu + rho * (noise - mu) + noise_std * rng.normal()
    noise = rng.normal(mu, sigma)
    measured_lift.append(lift[i] + noise)
   
plt.close('all')
plt.figure()
plt.plot(measured_lift)