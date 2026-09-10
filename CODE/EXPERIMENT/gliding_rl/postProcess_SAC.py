# import serial
# import time
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

from collections import deque

import jax
import jax.numpy as jnp

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

import joblib

from reference_lift import L_ref_np, L_ref_jax
from UTILS.utils import *


calibration_number = '37'

testName = 'SAC'
folder_out = './data_control/sac/gusts/training/'
#### Saving
angle_list_list         = np.load(folder_out+'aLC_{}.npy'.format(testName),allow_pickle=True)
angle_list_list_control = np.load(folder_out+'acontrol_{}.npy'.format(testName),allow_pickle=True)
t_list_list             = np.load(folder_out+'tLC_{}.npy'.format(testName),allow_pickle=True)
t_list_list_control     = np.load(folder_out+'tcontrol_{}.npy'.format(testName),allow_pickle=True)
L_list_list             = np.load(folder_out+'LLC_{}.npy'.format(testName),allow_pickle=True)
u_list_list_control     = np.load(folder_out+'ucontrol_{}.npy'.format(testName),allow_pickle=True)
cum_rew_list            = np.load(folder_out+'cumrew_{}.npy'.format(testName),allow_pickle=True)
q_list                  = np.load(folder_out+'q_{}.npy'.format(testName),allow_pickle=True)
target_q_list           = np.load(folder_out+'targetq_{}.npy'.format(testName),allow_pickle=True)
loss_cost_list          = np.load(folder_out+'loss_cost_{}.npy'.format(testName),allow_pickle=True)
rew_1_list              = np.load(folder_out+'rew1_{}.npy'.format(testName),allow_pickle=True)
rew_2_list              = np.load(folder_out+'rew2_{}.npy'.format(testName),allow_pickle=True)
rew_3_list              = np.load(folder_out+'rew3_{}.npy'.format(testName),allow_pickle=True)
rew_4_list              = np.load(folder_out+'rew4_{}.npy'.format(testName),allow_pickle=True)
pulse_count             = np.load(folder_out+'pulse_count_{}.npy'.format(testName),allow_pickle=True)
#dqn_debug               = np.load(folder_out+'dqncontrol_{}.npy'.format(testName),allow_pickle=True)



folder_weight = '../calibration_data/weight_output/CALIBRATION_{}/'.format(calibration_number) #'../../weight_output/CALIBRATION_17/'
folder_polar            = '../calibration_data/polar_{}/'.format(calibration_number)

# Basis type
basis_type = 'lc'
# Load ridge model 
ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
scaler          = joblib.load(folder_weight + "x_scaler.joblib")
ridge_dict      = {'model':ridge_model, 'scaler':scaler,'basis_type': basis_type}

fodler_zeroEncoder      = './ZERO_ENCODER/'

nameZero      = 'zeroEncoder.npy'
zeroPitch     = np.load(fodler_zeroEncoder + nameZero,allow_pickle=True)

nrepeat_wind = 2
remove_outlier_polar = True # True to remove outlier from data

duty_cycle_list = [0,30,40,50] #  duty cycle of the fan
duty_cycle_list_noZero = duty_cycle_list[1:]

pitch_list, X_pitch_flow, Y_pitch_flow, L_interp_noFlow, D_interp_noFlow = loadPolarData(duty_cycle_list,nrepeat_wind,ridge_dict,removeOulier=remove_outlier_polar,folder_polar=folder_polar)

pitchAngle = pitch_list[0]
pitchAngle_rad = np.deg2rad(pitchAngle)

Lift_list_off = []
for j in range(len(duty_cycle_list_noZero)):
    Lift_list_off.append(Y_pitch_flow[j][0, :] - L_interp_noFlow(pitch_list[j]))

Lift_list_off = np.array(Lift_list_off, dtype=np.float64)
Lift_list_off = Lift_list_off.reshape(len(duty_cycle_list_noZero), len(pitchAngle))


# Convert interpolation data to JAX arrays once
U_grid_jax = jnp.array(duty_cycle_list_noZero)
theta_grid_jax = jnp.array(pitchAngle_rad)
Lift_table_jax = jnp.array(Lift_list_off)


def fast_interp_jax(U, theta):
    """
    Bilinear interpolation on regular grid with clipping.
    """
    U_grid     = U_grid_jax
    theta_grid = theta_grid_jax
    values     = Lift_table_jax
    
    Uc = jnp.clip(U, U_grid[0], U_grid[-1])
    thetac = jnp.clip(theta, theta_grid[0], theta_grid[-1])

    i = jnp.searchsorted(U_grid, Uc, side='right') - 1
    j = jnp.searchsorted(theta_grid, thetac, side='right') - 1

    i = jnp.clip(i, 0, U_grid.shape[0] - 2)
    j = jnp.clip(j, 0, theta_grid.shape[0] - 2)

    U1, U2 = U_grid[i], U_grid[i + 1]
    t1, t2 = theta_grid[j], theta_grid[j + 1]

    Q11 = values[i, j]
    Q12 = values[i, j + 1]
    Q21 = values[i + 1, j]
    Q22 = values[i + 1, j + 1]

    denom = (U2 - U1) * (t2 - t1)

    return (
        Q11 * (U2 - Uc) * (t2 - thetac)
        + Q21 * (Uc - U1) * (t2 - thetac)
        + Q12 * (U2 - Uc) * (thetac - t1)
        + Q22 * (Uc - U1) * (thetac - t1)
    ) / denom
    


### Ploting
plt.figure('Cummulative rew vs ep');
plt.plot(cum_rew_list)
plt.ylabel('Cum rew')
plt.xlabel('ep')

plt.figure()
plt.plot(loss_cost_list,'b')
plt.ylabel('Loss Q')

# ~ #### Q and Q target
plt.figure()
plt.plot(q_list,'b',label='q')
plt.plot(target_q_list,'r',label='q target')
plt.ylabel('Q mean')
plt.legend()

cumMax = -1e6
for i in range(len(cum_rew_list)):
	print(i,len(L_list_list[i]),cum_rew_list[i])
	if len(L_list_list[i]) > 55:
		j = np.argmax([cumMax,cum_rew_list[i]])
	#cumMax = [cumMax,cum_rew_list[i]][j]
		if j >0:
			print('new best')
			ibest = i
			cumMax = cum_rew_list[i]

print('Best results was found at ep {} with cummulative reward = {}'.format(ibest,cumMax))  

i_run = ibest

print(len(t_list_list_control[i_run]))
print(len(t_list_list[i_run]))

plt.figure()
plt.plot(t_list_list_control[i_run],np.array(u_list_list_control[i_run])[:,0],label='best run')
plt.ylabel('Motor step input')
plt.xlabel('t (s)')
plt.legend()

plt.figure()
plt.plot(t_list_list_control[i_run],np.array(angle_list_list_control[i_run]),label='best run')
plt.ylabel('Angle (deg)')
plt.xlabel('t (s)')
plt.legend()

plt.figure()
plt.plot(t_list_list_control[i_run],np.array(u_list_list_control[i_run])[:,1],label='best run')
plt.ylabel('Fan PWM (%)')
plt.xlabel('t (s)')
plt.legend()

L_model = []
for i in range(len(u_list_list_control[i_run])):
	angle_i = np.array(angle_list_list_control[i_run])[i]
	u_i = np.array(u_list_list_control[i_run])[i,1]
	L_model.append(fast_interp_jax(u_i, np.deg2rad(angle_i)))
    
t_ref = np.linspace(0,15,100)
plt.figure()
plt.plot(t_ref,L_ref_np(np.array(t_ref)),'--k',label='ref')
plt.plot(t_list_list[i_run],L_list_list[i_run],label='best RL run')
plt.plot(t_list_list[0],L_list_list[0],'b',label='run 0')
plt.plot(t_list_list_control[i_run],L_model,label='model using best run')
plt.ylabel('Lift (g)')
plt.xlabel('t (s)')
plt.legend()

index_best_rew_sort = np.flip(np.argsort(cum_rew_list))
plt.figure()
plt.plot(t_ref,L_ref_np(np.array(t_ref)),'--k',label='ref')
plt.plot(t_list_list[index_best_rew_sort[0]],L_list_list[index_best_rew_sort[0]],label='b run {}'.format(index_best_rew_sort[0]))
plt.plot(t_list_list[index_best_rew_sort[1]],L_list_list[index_best_rew_sort[1]],label='sb run {}'.format(index_best_rew_sort[1]))
plt.plot(t_list_list[index_best_rew_sort[2]],L_list_list[index_best_rew_sort[2]],label='sb run {}'.format(index_best_rew_sort[2]))
plt.plot(t_list_list[index_best_rew_sort[3]],L_list_list[index_best_rew_sort[3]],label='sb run {}'.format(index_best_rew_sort[3]))
plt.plot(t_list_list[index_best_rew_sort[4]],L_list_list[index_best_rew_sort[4]],label='sb run {}'.format(index_best_rew_sort[4]))
plt.plot(t_list_list_control[i_run],L_model,label='model using best run')
plt.ylabel('Lift (g)')
plt.xlabel('t (s)')
plt.legend()

plt.figure()
plt.plot(t_list_list_control[index_best_rew_sort[0]],angle_list_list_control[index_best_rew_sort[0]],label='b run {}'.format(index_best_rew_sort[0]))
plt.plot(t_list_list_control[index_best_rew_sort[1]],angle_list_list_control[index_best_rew_sort[1]],label='sb run {}'.format(index_best_rew_sort[1]))
plt.plot(t_list_list_control[index_best_rew_sort[2]],angle_list_list_control[index_best_rew_sort[2]],label='sb run {}'.format(index_best_rew_sort[2]))
plt.plot(t_list_list_control[index_best_rew_sort[3]],angle_list_list_control[index_best_rew_sort[3]],label='sb run {}'.format(index_best_rew_sort[3]))
plt.plot(t_list_list_control[index_best_rew_sort[4]],angle_list_list_control[index_best_rew_sort[4]],label='sb run {}'.format(index_best_rew_sort[4]))
plt.ylabel('Lift (g)')
plt.xlabel('t (s)')
plt.legend()

plt.figure()
plt.plot(t_list_list[index_best_rew_sort[0]][1:],pulse_count[index_best_rew_sort[0]],label='b run {}'.format(index_best_rew_sort[0]))
plt.ylabel('Pulse count (g)')
plt.xlabel('t (s)')
plt.legend()

n = 10
N = len(L_list_list) // n
l_ev_list = []
c_ev_list = []
tmean_list = []
for i in range(N):
    l = np.array(L_list_list[n*i+1:n*(i+1):2])
    tl = np.array(t_list_list[n*i+1:n*(i+1):2])
    lmean = np.mean(l,axis=0)
    tmean = np.mean(tl,axis=0)
    ci95_l_exp = 1.96 * np.std(np.asarray(l, dtype=float), axis=0) / np.sqrt(n)
    l_ev_list.append(lmean)
    c_ev_list.append(ci95_l_exp)
    tmean_list.append(tmean)


import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize

fig, ax = plt.subplots(figsize=(11, 6))

# Reference
ax.plot(
    t_ref,
    L_ref_np(np.asarray(t_ref)),
    '--k',
    linewidth=2.5,
    label='Reference',
    zorder=10
)

n_runs = len(l_ev_list)

# Color = episode number
cmap = np.flip(cm.viridis)
norm = Normalize(vmin=0, vmax=max(n_runs - 1, 1))

for i in range(n_runs):

    t = np.asarray(tmean_list[i], dtype=float)
    L = np.asarray(l_ev_list[i], dtype=float)
    ci = np.asarray(c_ev_list[i], dtype=float)

    color = cmap(norm(i))

    # Mean trajectory
    ax.plot(
        t,
        L,
        color=color,
        linewidth=1.5,
        alpha=0.75
    )

    # Much lighter confidence interval
    ax.fill_between(
        t,
        L - ci,
        L + ci,
        color=color,
        alpha=0.06,
        linewidth=0
    )


# Highlight first and last episodes
ax.plot(
    np.asarray(tmean_list[0]),
    np.asarray(l_ev_list[0]),
    color=cmap(norm(0)),
    linewidth=3,
    label='Mean of the first 10 episode'
)

ax.plot(
    np.asarray(tmean_list[-1]),
    np.asarray(l_ev_list[-1]),
    color=cmap(norm(n_runs - 1)),
    linewidth=3,
    label='Mean of the last 10 episode'
)


# Colorbar showing learning progression
sm = cm.ScalarMappable(norm=norm, cmap=cmap)
cbar = fig.colorbar(sm, ax=ax)
cbar.set_label('Episode')

ax.set_ylabel('Lift (g)')
ax.set_xlabel('Time (s)')
ax.set_title('Evolution of lift tracking across episodes')

ax.grid(alpha=0.25)
ax.legend()

fig.tight_layout()
# ~ i_run_test = 20
# ~ i_run_0, i_run_1, i_run_2 = i_run_test,i_run_test+1,i_run_test-1
# ~ plt.figure()
# ~ plt.plot(t_list_list_control[i_run_0],np.array(angle_list_list_control[i_run_0]),label='run {}'.format(i_run_0))
# ~ plt.plot(t_list_list_control[i_run_1],np.array(angle_list_list_control[i_run_1]),label='run {}'.format(i_run_1))
# ~ plt.plot(t_list_list_control[i_run_2],np.array(angle_list_list_control[i_run_2]),label='run {}'.format(i_run_2))
# ~ plt.ylabel('Angle (deg)')
# ~ plt.xlabel('t (s)')
# ~ plt.legend()

i_run_0 = i_run
plt.figure()
plt.plot(t_list_list[i_run_0],rew_1_list[i_run_0],'k',label='rew lift error')
plt.plot(t_list_list[i_run_0],rew_2_list[i_run_0],'b',label='-r')
plt.plot(t_list_list[i_run_0],rew_3_list[i_run_0],'r',label='theta')
plt.plot(t_list_list[i_run_0],rew_4_list[i_run_0],'m',label='action diff')
plt.legend()


plt.show()
