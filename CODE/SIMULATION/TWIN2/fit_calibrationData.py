# -*- coding: utf-8 -*-
"""
Created on Fri Nov 20 22:19:01 2026

@author: poletti
"""

from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from controller import LiftPI, wing_model
from validation_fan import fan_disturbance
from lift_reference import lift_reference


folder = Path(__file__).resolve().parent
polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']
angles = np.rad2deg(angles)
duties_tab, angles_tab= np.meshgrid(duties,angles)
duties_tab= duties_tab.T
angles_tab= angles_tab.T

duties_col = duties_tab.reshape(-1,1)
angles_col = angles_tab.reshape(-1,1)
lift_col = table.reshape(-1,1)


def twin_lift(alpha, duty, coefficients):
    a0, a1, a2, a3 = coefficients
    return a0 + a1 * alpha + a2 * duty + a3 * duty * alpha


matrix = np.column_stack([np.ones(duties_col.size), angles_col, duties_col, duties_col * angles_col])
coefficients = np.linalg.lstsq(matrix, lift_col, rcond=None)[0]

duty_test = 40
alpha_test = np.linspace(-15,15,100)
lift_twin_test = twin_lift(alpha_test, duty_test, coefficients)

plt.figure()
plt.plot(alpha_test,lift_twin_test,'--')
plt.plot(angles,table[-3,:],'k-.')
