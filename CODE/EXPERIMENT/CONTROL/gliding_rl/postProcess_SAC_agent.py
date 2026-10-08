
import time
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

import joblib


from reference_lift import (
    L_ref_np as _original_L_ref_np,
)

from UTILS.utils import av_mat, rawToForce, plotPolarsData, computeCoeffPolar, removeOutlierFilter, loadPolarData, build_basis

from scipy.interpolate import interp1d

from scipy.signal import medfilt,butter, filtfilt

import jax
import jax.numpy as jnp

from jaxopt import LBFGS, LBFGSB, ScipyMinimize, ProjectedGradient
from collections import deque


test_name = 'LQR_cascade_force_feedback'

calibration_number = 37
folder_weight = '../calibration_data/weight_output/CALIBRATION_{}/'.format(calibration_number) #'../../weight_output/CALIBRATION_17/'
folder_polar            = '../calibration_data/polar_{}/'.format(calibration_number)




#%%

hx_labels = ['DRD','DRL','URL','URD','DLD','DLL','ULL','ULD']
Nl   = 8 # number of load cell
Nout = 2 # number of output: 2 or 3

c_list = ['o-k','o-b','o-r','o-y','o-m']
ind_lift = 0

tf = 15

###################### CALIBRATION INFO ################################

# Where the w are saved (Y=wX)
# Basis type
basis_type = 'lc'
# Load ridge model 
ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
ridge_model_mom = joblib.load(folder_weight + "ridge_model_mom.joblib")
scaler          = joblib.load(folder_weight + "x_scaler.joblib")
scaler_mom      = joblib.load(folder_weight  + "x_scaler_mom.joblib")
ridge_dict      = {'model':ridge_model, 'scaler':scaler,'basis_type': basis_type}
# Where to load the X from the polar 
# Loading calibration data
nRepeat_Wind = 2    # nb of times experiment was repeated
removeOulier = True # True to remove outlier from data

duty_cycle_list = [0,30,40,50] #  duty cycle of the fan
duty_cycle_list_noZero = duty_cycle_list[1:]

pitch_list, X_pitch_flow, Y_pitch_flow, L_interp_noFlow, D_interp_noFlow = loadPolarData(duty_cycle_list,nRepeat_Wind,ridge_dict,removeOulier = removeOulier,folder_polar=folder_polar)


###################### MPC DATA  ################################

#### Load
#folder_root = './CL_data/save/test3/'
dt = 0.2
Kp = 4
Ki = 8.0
q_lift = 10.0
q_wing_angle = 0.2
q_wing_rate = 0.05
q_motor_angle = 0.05
r_pulses = 0 #0.25
nrepeat       = 15
folder_out = './data_control/sac/testAgent/'

remove_outlier_post_CL = False
testName = 'SAC'
angle_list_list         = np.load(folder_out+'aLC_{}.npy'.format(testName),allow_pickle=True)
angle_list_list_control = np.load(folder_out+'acontrol_{}.npy'.format(testName),allow_pickle=True)
t_list_list             = np.load(folder_out+'tLC_{}.npy'.format(testName),allow_pickle=True)
t_list_list_control     = np.load(folder_out+'tcontrol_{}.npy'.format(testName),allow_pickle=True)
L_list_list             = np.load(folder_out+'LLC_{}.npy'.format(testName),allow_pickle=True)


t_interp_CL = np .linspace(0,tf,200)
L_interp_CL = []
alpha_interp_CL = []
for i in range(nrepeat):
    # ~ for j in range(len(L_CL[i])):
       # ~ L_CL[i][j] = L_CL[i][j][0]
    if remove_outlier_post_CL:
       L_list_list[i] = medfilt(L_list_list[i], kernel_size=3)
    #print(len(t_CL[i]),L_CL[i])
    L_interp_CL_i =interp1d(t_list_list[i],L_list_list[i], kind='linear', fill_value="extrapolate")
    alpha_interp_CL_i =interp1d(t_list_list[i],angle_list_list[i], kind='linear', fill_value="extrapolate")
    L_interp_CL.append(L_interp_CL_i(t_interp_CL))
    alpha_interp_CL.append(alpha_interp_CL_i(t_interp_CL))



# Mean
L_mean_interp_CL = np.mean(np.array(L_interp_CL),axis=0)
L_mean_interp_CL = np.asarray(L_mean_interp_CL, dtype=float)
alpha_mean_interp_CL = np.mean(np.array(alpha_interp_CL),axis=0)
alpha_mean_interp_CL = np.asarray(alpha_mean_interp_CL, dtype=float)
# std
ci95_CL_exp = 1.96 * np.std(np.asarray(L_interp_CL, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_exp_alpha = 1.96 * np.std(np.asarray(alpha_interp_CL, dtype=float), axis=0) / np.sqrt(nrepeat)

## Reference lift


#%%


fig_runs, ax_runs = plt.subplots(figsize=(11, 6))
measured_label_added = False
for t_run, L_run in zip(t_list_list, L_list_list):
    t_run = np.asarray(t_run, dtype=float)
    L_run = np.asarray(L_run, dtype=float)
    n_run = min(t_run.size, L_run.size)
    if n_run == 0:
        continue
    valid_run = (
        np.isfinite(t_run[:n_run])
        & np.isfinite(L_run[:n_run])
    )
    ax_runs.plot(
        t_run[:n_run][valid_run],
        L_run[:n_run][valid_run],
        linewidth=1.3,
        alpha=0.55,
        label=(
            'Measured runs'
            if not measured_label_added
            else None
        ),
    )
    measured_label_added = True

t_ref_plot = np.linspace(0.0, tf, 1000)
ax_runs.plot(
    t_ref_plot,
    _original_L_ref_np(t_ref_plot),
    '--k',
    linewidth=2.5,
    label='Reference lift',
)
ax_runs.plot(t_interp_CL, L_mean_interp_CL, 'b',linewidth=3.5, label='LQR cascade, mean')
ax_runs.fill_between(t_interp_CL,L_mean_interp_CL - ci95_CL_exp,L_mean_interp_CL + ci95_CL_exp,color='b',alpha=0.5,label='95% CI')
ax_runs.set_xlabel('Time (s)')
ax_runs.set_ylabel('Lift (g)')
ax_runs.set_title('SAC lift tracking')
ax_runs.grid(True)
ax_runs.legend()


fig_runs, ax_runs = plt.subplots(figsize=(11, 6))
measured_label_added = False
for t_run, a_run in zip(t_list_list, angle_list_list):
    t_run = np.asarray(t_run, dtype=float)
    a_run = np.asarray(a_run, dtype=float)
    n_run = min(t_run.size, a_run.size)
    if n_run == 0:
        continue
    valid_run = (
        np.isfinite(t_run[:n_run])
        & np.isfinite(a_run[:n_run])
    )
    ax_runs.plot(
        t_run[:n_run][valid_run],
        a_run[:n_run][valid_run],
        linewidth=1.3,
        alpha=0.55,
        label=(
            'Measured runs'
            if not measured_label_added
            else None
        ),
    )
    measured_label_added = True


ax_runs.plot(t_interp_CL, alpha_mean_interp_CL, 'b',linewidth=3.5, label='LQR cascade, mean')
ax_runs.fill_between(t_interp_CL,alpha_mean_interp_CL - ci95_CL_exp_alpha,alpha_mean_interp_CL + ci95_CL_exp_alpha,color='b',alpha=0.5,label='95% CI')
ax_runs.set_xlabel('Time (s)')
ax_runs.set_ylabel('alpha (deg)')
ax_runs.set_title('SAC lift tracking')
ax_runs.grid(True)
ax_runs.legend()

# plt.figure();
# plt.plot(u_CL[0][:,1],'k')
# plt.xlabel('Time (s)')
# plt.ylabel('duty (%)')



