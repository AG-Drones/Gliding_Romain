
import time
import matplotlib.pyplot as plt
import numpy as np
import sys
import os

import joblib


from reference_lift import (
    L_ref_np as _original_L_ref_np,
    L_ref_jax as _original_L_ref_jax,
)

from UTILS.utils import av_mat, rawToForce, plotPolarsData, computeCoeffPolar, removeOutlierFilter, loadPolarData, build_basis

from scipy.interpolate import interp1d

from scipy.signal import medfilt,butter, filtfilt

import jax
import jax.numpy as jnp

from jaxopt import LBFGS, LBFGSB, ScipyMinimize, ProjectedGradient
from collections import deque

#%% Lref selection

reference_case = "short_valley_then_ascent"

reference_lift_base = 50.0
reference_lift_low = 30.0
reference_lift_high = 58.0

# Smooth preamble replacing the original 0--5 s constant plateau:
# 50 g -> 55 g -> 45 g -> 50 g.  The final recovery leaves the controller
# close to the base condition before the horizon-sensitive valley starts.
reference_preamble_high = 55.0
reference_preamble_low = 45.0

reference_preamble_rise_start = 0.6
reference_preamble_rise_end = 1.1
reference_preamble_fall_start = 1.8
reference_preamble_fall_end = 2.4
reference_preamble_recover_start = 3.2
reference_preamble_recover_end = 3.9

reference_descent_start = 5.0
reference_descent_end = 5.25
reference_ascent_start = 6.2
reference_ascent_end = 6.5
reference_return_start = 10.0
reference_return_end = 10.8


def _smooth_step_np(t, t_start, t_end):
    """Vectorized cubic transition from zero to one."""
    t = np.asarray(t, dtype=float)
    x = np.clip((t - t_start) / (t_end - t_start), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _smooth_step_jax(t, t_start, t_end):
    """JAX-compatible cubic transition from zero to one."""
    t = jnp.asarray(t)
    x = jnp.clip((t - t_start) / (t_end - t_start), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _horizon_sensitive_reference_np(t):
    preamble_rise = _smooth_step_np(
        t, reference_preamble_rise_start, reference_preamble_rise_end
    )
    preamble_fall = _smooth_step_np(
        t, reference_preamble_fall_start, reference_preamble_fall_end
    )
    preamble_recover = _smooth_step_np(
        t, reference_preamble_recover_start, reference_preamble_recover_end
    )
    descent = _smooth_step_np(
        t, reference_descent_start, reference_descent_end
    )
    ascent = _smooth_step_np(
        t, reference_ascent_start, reference_ascent_end
    )
    return_to_base = _smooth_step_np(
        t, reference_return_start, reference_return_end
    )
    return (
        reference_lift_base
        + (reference_preamble_high - reference_lift_base) * preamble_rise
        + (reference_preamble_low - reference_preamble_high) * preamble_fall
        + (reference_lift_base - reference_preamble_low) * preamble_recover
        + (reference_lift_low - reference_lift_base) * descent
        + (reference_lift_high - reference_lift_low) * ascent
        + (reference_lift_base - reference_lift_high) * return_to_base
    )


def _horizon_sensitive_reference_jax(t):
    preamble_rise = _smooth_step_jax(
        t, reference_preamble_rise_start, reference_preamble_rise_end
    )
    preamble_fall = _smooth_step_jax(
        t, reference_preamble_fall_start, reference_preamble_fall_end
    )
    preamble_recover = _smooth_step_jax(
        t, reference_preamble_recover_start, reference_preamble_recover_end
    )
    descent = _smooth_step_jax(
        t, reference_descent_start, reference_descent_end
    )
    ascent = _smooth_step_jax(
        t, reference_ascent_start, reference_ascent_end
    )
    return_to_base = _smooth_step_jax(
        t, reference_return_start, reference_return_end
    )
    return (
        reference_lift_base
        + (reference_preamble_high - reference_lift_base) * preamble_rise
        + (reference_preamble_low - reference_preamble_high) * preamble_fall
        + (reference_lift_base - reference_preamble_low) * preamble_recover
        + (reference_lift_low - reference_lift_base) * descent
        + (reference_lift_high - reference_lift_low) * ascent
        + (reference_lift_base - reference_lift_high) * return_to_base
    )


if reference_case == "short_valley_then_ascent":
    L_ref_np = _horizon_sensitive_reference_np
    L_ref_jax = _horizon_sensitive_reference_jax
elif reference_case == "original":
    L_ref_np = _original_L_ref_np
    L_ref_jax = _original_L_ref_jax
else:
    raise ValueError(f"Unknown reference_case: {reference_case}")
    
    


#%%

hx_labels = ['DRD','DRL','URL','URD','DLD','DLL','ULL','ULD']
Nl   = 8 # number of load cell
Nout = 2 # number of output: 2 or 3

c_list = ['o-k','o-b','o-r','o-y','o-m']
ind_lift = 0

tf = 15

###################### CALIBRATION INFO ################################
calibration_number = 37
# Where the w are saved (Y=wX)
folder_weight = '../Post processing/weight_output/CALIBRATION_{}/'.format(calibration_number) #'../../weight_output/CALIBRATION_17/'
# Basis type
basis_type = 'lc'
# Load ridge model 
ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
ridge_model_mom = joblib.load(folder_weight + "ridge_model_mom.joblib")
scaler          = joblib.load(folder_weight + "x_scaler.joblib")
scaler_mom      = joblib.load(folder_weight  + "x_scaler_mom.joblib")
ridge_dict      = {'model':ridge_model, 'scaler':scaler,'basis_type': basis_type}
# Where to load the X from the polar 
folder_polar = '../DIOGENIS/polar_{}/'.format(calibration_number) 
# Loading calibration data
nRepeat_Wind = 2    # nb of times experiment was repeated
removeOulier = True # True to remove outlier from data

duty_cycle_list = [0,30,40,50] #  duty cycle of the fan
duty_cycle_list_noZero = duty_cycle_list[1:]

pitch_list, X_pitch_flow, Y_pitch_flow, L_interp_noFlow, D_interp_noFlow = loadPolarData(duty_cycle_list,nRepeat_Wind,ridge_dict,removeOulier = removeOulier,folder_polar=folder_polar)


###################### MPC DATA  ################################

#### Load
#folder_root = './CL_data/save/test3/'

nrepeat       = 5
folder_root = './CL_data/constant_alpha/gpt_ref/th0.5_nMPC60_tol0.001_wa5_tau1.6_twin/'

folder_online_exp      = folder_root # this is online( = RT) MPC
remove_outlier_post_CL = False
test_name = 'MPC_fan_short_valley_then_ascent_twinning'#'MPC_CL_filter_stateAv_vel2'
X_CL = np.load(f'{folder_online_exp}X_n{nrepeat}_{test_name}.npy',allow_pickle = True)
alpha_CL = np.load(f'{folder_online_exp}a_n{nrepeat}_{test_name}.npy',allow_pickle = True)
alpha_dot_CL = np.load(f'{folder_online_exp}ad_n{nrepeat}_{test_name}.npy',allow_pickle = True)
alpha_mot_CL = np.load(f'{folder_online_exp}amot_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_CL = np.load(f'{folder_online_exp}L_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_noFilter_CL = np.load(f'{folder_online_exp}LnoFilter_n{nrepeat}_{test_name}.npy',allow_pickle = True)
# L_noFilter2_CL = np.load(f'{folder_online_exp}LnoFilter2_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_raw_CL = np.load(f'{folder_online_exp}Lraw_n{nrepeat}_{test_name}.npy',allow_pickle = True)
t_CL = np.load(f'{folder_online_exp}t_n{nrepeat}_{test_name}.npy',allow_pickle = True)
u_CL = np.load(f'{folder_online_exp}u_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Lmodel_CL = np.load(f'{folder_online_exp}Lmodel_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Jmodel_CL = np.load(f'{folder_online_exp}J_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Udelay_CL = np.load(f'{folder_online_exp}Udelay_n{nrepeat}_{test_name}.npy',allow_pickle = True)
MPCit_CL = np.load(f'{folder_online_exp}MPCiterations_n{nrepeat}_{test_name}.npy',allow_pickle = True)
if test_name[-1] == 'n':
    tau_twin_CL = np.load(f'{folder_online_exp}tauTwin_n{nrepeat}_{test_name}.npy',allow_pickle = True)

nrepeat       = 5
folder_root =  './CL_data/constant_alpha/gpt_ref/th1.5_nMPC60_tol0.001_wa5_tau1.6_twin/'

folder_online_exp      = folder_root # this is online( = RT) MPC
remove_outlier_post_CL = False

X_CL_2 = np.load(f'{folder_online_exp}X_n{nrepeat}_{test_name}.npy',allow_pickle = True)
alpha_CL_2 = np.load(f'{folder_online_exp}a_n{nrepeat}_{test_name}.npy',allow_pickle = True)
alpha_dot_CL_2 = np.load(f'{folder_online_exp}ad_n{nrepeat}_{test_name}.npy',allow_pickle = True)
alpha_mot_CL_2 = np.load(f'{folder_online_exp}amot_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_CL_2 = np.load(f'{folder_online_exp}L_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_noFilter_CL_2 = np.load(f'{folder_online_exp}LnoFilter_n{nrepeat}_{test_name}.npy',allow_pickle = True)
# L_noFilter2_CL = np.load(f'{folder_online_exp}LnoFilter2_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_raw_CL_2 = np.load(f'{folder_online_exp}Lraw_n{nrepeat}_{test_name}.npy',allow_pickle = True)
t_CL_2 = np.load(f'{folder_online_exp}t_n{nrepeat}_{test_name}.npy',allow_pickle = True)
u_CL_2 = np.load(f'{folder_online_exp}u_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Jmodel_CL_2 = np.load(f'{folder_online_exp}J_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Lmodel_CL_2 = np.load(f'{folder_online_exp}Lmodel_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Udelay_CL_2 = np.load(f'{folder_online_exp}Udelay_n{nrepeat}_{test_name}.npy',allow_pickle = True)
MPCit_CL_2 = np.load(f'{folder_online_exp}MPCiterations_n{nrepeat}_{test_name}.npy',allow_pickle = True)
if test_name[-1] == 'n':
    tau_twin_CL_2 = np.load(f'{folder_online_exp}tauTwin_n{nrepeat}_{test_name}.npy',allow_pickle = True)

nrepeat       = 5
folder_root = './CL_data/constant_alpha/gpt_ref/th3.5_nMPC60_tol0.001_wa5_tau1.6_twin/'

folder_online_exp      = folder_root # this is online( = RT) MPC
remove_outlier_post_CL = False

alpha_CL_3 = np.load(f'{folder_online_exp}a_n{nrepeat}_{test_name}.npy',allow_pickle = True)
alpha_dot_CL_3 = np.load(f'{folder_online_exp}ad_n{nrepeat}_{test_name}.npy',allow_pickle = True)
alpha_mot_CL_3 = np.load(f'{folder_online_exp}amot_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_CL_3 = np.load(f'{folder_online_exp}L_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_noFilter_CL_3 = np.load(f'{folder_online_exp}LnoFilter_n{nrepeat}_{test_name}.npy',allow_pickle = True)
# L_noFilter2_CL = np.load(f'{folder_online_exp}LnoFilter2_n{nrepeat}_{test_name}.npy',allow_pickle = True)
L_raw_CL_3 = np.load(f'{folder_online_exp}Lraw_n{nrepeat}_{test_name}.npy',allow_pickle = True)
t_CL_3 = np.load(f'{folder_online_exp}t_n{nrepeat}_{test_name}.npy',allow_pickle = True)
u_CL_3 = np.load(f'{folder_online_exp}u_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Jmodel_CL_3 = np.load(f'{folder_online_exp}J_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Lmodel_CL_3 = np.load(f'{folder_online_exp}Lmodel_n{nrepeat}_{test_name}.npy',allow_pickle = True)
Udelay_CL_3 = np.load(f'{folder_online_exp}Udelay_n{nrepeat}_{test_name}.npy',allow_pickle = True)
MPCit_CL_3 = np.load(f'{folder_online_exp}MPCiterations_n{nrepeat}_{test_name}.npy',allow_pickle = True)
if test_name[-1] == 'n':
     tau_twin_CL_3 = np.load(f'{folder_online_exp}tauTwin_n{nrepeat}_{test_name}.npy',allow_pickle = True)

t_interp_CL = np .linspace(0,tf,200)
L_interp_CL, L_interp_CL_2, Jmodel_interp_CL, Jmodel_interp_CL_2, Lmodel_interp_CL_2, Lmodel_interp_CL = [], [], [], [], [], []
Lmodel_interp_CL_3,L_interp_CL_3 = [],[]
#L_interp_pred_CL = []
for i in range(nrepeat):
    # ~ for j in range(len(L_CL[i])):
       # ~ L_CL[i][j] = L_CL[i][j][0]
    if remove_outlier_post_CL:
       L_CL[i] = medfilt(L_CL[i], kernel_size=3)
    #print(len(t_CL[i]),L_CL[i])
    L_interp_CL_i =interp1d(t_CL[i],L_CL[i], kind='linear', fill_value="extrapolate")
    L_interp_CL_i_2 =interp1d(t_CL_2[i],L_CL_2[i], kind='linear', fill_value="extrapolate")
    L_interp_CL_i_3 =interp1d(t_CL_3[i],L_CL_3[i], kind='linear', fill_value="extrapolate")
    Lmodel_interp_CL_i_2 =interp1d(t_CL_2[i],Lmodel_CL_2[i], kind='linear', fill_value="extrapolate")
    Lmodel_interp_CL_i_3 =interp1d(t_CL_3[i],Lmodel_CL_3[i], kind='linear', fill_value="extrapolate")
    Lmodel_interp_CL_i =interp1d(t_CL[i],Lmodel_CL[i], kind='linear', fill_value="extrapolate")
    Jmodel_interp_CL_i_2 =interp1d(t_CL_2[i],Jmodel_CL_2[i], kind='linear', fill_value="extrapolate")
    Jmodel_interp_CL_i =interp1d(t_CL[i],Jmodel_CL[i], kind='linear', fill_value="extrapolate")
    L_interp_CL.append(L_interp_CL_i(t_interp_CL))
    L_interp_CL.append(L_interp_CL_i(t_interp_CL))
    L_interp_CL_2.append(L_interp_CL_i_2(t_interp_CL))
    L_interp_CL_3.append(L_interp_CL_i_3(t_interp_CL))
    Lmodel_interp_CL_2.append(Lmodel_interp_CL_i_2(t_interp_CL))
    Lmodel_interp_CL_3.append(Lmodel_interp_CL_i_3(t_interp_CL))
    Lmodel_interp_CL.append(Lmodel_interp_CL_i(t_interp_CL))
    Jmodel_interp_CL.append(Jmodel_interp_CL_i(t_interp_CL))
    Jmodel_interp_CL_2.append(Jmodel_interp_CL_i_2(t_interp_CL))
    #L_interp_pred_CL.append(L_interp_pred_CL_i(t_interp_CL))


plt.figure()
for i in range(len(t_CL_3)):
    plt.plot(t_CL_3[i],Lmodel_CL_3[i])
    
plt.figure()
for i in range(len(t_CL_3)):
    plt.plot(t_CL_3[i],np.array(u_CL_3[i])[:,1])

# Mean
L_mean_interp_CL = np.mean(np.array(L_interp_CL),axis=0)
L_mean_interp_CL_2 = np.mean(np.array(L_interp_CL_2),axis=0)
L_mean_interp_CL_3 = np.mean(np.array(L_interp_CL_3),axis=0)
Lmodel_mean_interp_CL_2 = np.mean(np.array(Lmodel_interp_CL_2),axis=0)
Lmodel_mean_interp_CL_3 = np.mean(np.array(Lmodel_interp_CL_3),axis=0)
Lmodel_mean_interp_CL = np.mean(np.array(Lmodel_interp_CL),axis=0)
Jmodel_mean_interp_CL = np.mean(np.array(Jmodel_interp_CL),axis=0)
Jmodel_mean_interp_CL_2 = np.mean(np.array(Jmodel_interp_CL_2),axis=0)
L_mean_interp_CL = np.asarray(L_mean_interp_CL, dtype=float)
L_mean_interp_CL_2 = np.asarray(L_mean_interp_CL_2, dtype=float)
Lmodel_mean_interp_CL_2 = np.asarray(Lmodel_mean_interp_CL_2, dtype=float)
Lmodel_mean_interp_CL_3 = np.asarray(Lmodel_mean_interp_CL_3, dtype=float)
Lmodel_mean_interp_CL = np.asarray(Lmodel_mean_interp_CL, dtype=float)
# std
ci95_CL_exp = 1.96 * np.std(np.asarray(L_interp_CL, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_exp_2 = 1.96 * np.std(np.asarray(L_interp_CL_2, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_exp_3 = 1.96 * np.std(np.asarray(L_interp_CL_3, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CLmodel_exp_3 = 1.96 * np.std(np.asarray(Lmodel_interp_CL_3, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CLmodel_exp_2 = 1.96 * np.std(np.asarray(Lmodel_interp_CL_2, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CLmodel_exp = 1.96 * np.std(np.asarray(Lmodel_interp_CL, dtype=float), axis=0) / np.sqrt(nrepeat)

## Reference lift
t_ref = np.linspace(0,tf,1000)
Lref = []
for ti in t_ref:
    Lref.append(L_ref_np(ti))

############################ Plot ######################################
plt.close('all')



fig, axs = plt.subplots(4, 2, figsize=(6, 10), constrained_layout=True)
axs = axs.flatten()
for i in range(8):
  axs[i].plot(X_CL[i,:], 'o-k',label='raw data')
  axs[i].plot(X_CL_2[i,:], 'o-b',label='raw data')
  axs[i].set_title(f"{hx_labels[i]}")
  axs[i].set_ylabel("Raw LC signal")
  axs[i].set_xlabel("Sample number")
  axs[i].grid(True)
  axs[i].legend()
  
# print('--',len(t_CL[-1]),len(X_CL[i,:]),X_CL.shape)


# plt.figure()
# for i in range(nrepeat):
#     plt.plot(t_CL[i],dhat_CL[i], label=f'run CL {i}',linewidth=1)
# plt.ylabel('dhat (g)')
# plt.xlabel('t (s)')
    
# plt.figure()
# for i in range(nrepeat):
#     plt.plot(t_CL[i],e_CL[i], label=f'run CL {i}',linewidth=1)
# plt.ylabel('e (g)')
# plt.xlabel('t (s)')


L_mean_CL = [np.mean(np.asarray(L_run), axis=1) for L_run in L_raw_CL]

L_mean_CL = np.array(L_mean_CL,dtype=object)


L_interp_raw_CL, alpha_interp_CL, alpha_interp_CL_2, alpha_interp_CL_3, duty_interp_CL, duty_interp_CL_2, duty_interp_CL_3 = [], [], [],[],[],[],[]
Udelay_interp_CL, Udelay_interp_CL_2, Udelay_interp_CL_3 = [], [], []
#L_interp_pred_CL = []
for i in range(nrepeat):
    #print(len(t_CL[i]),L_CL[i])
    L_interp_CL_i =interp1d(t_CL[i],L_mean_CL[i], kind='linear', fill_value="extrapolate")
    alpha_interp_CL_i =interp1d(t_CL[i],alpha_CL[i], kind='linear', fill_value="extrapolate")
    alpha_interp_CL_i_2 =interp1d(t_CL_2[i],alpha_CL_2[i], kind='linear', fill_value="extrapolate")
    alpha_interp_CL_i_3 =interp1d(t_CL_3[i],alpha_CL_3[i], kind='linear', fill_value="extrapolate")
    duty_interp_CL_i =interp1d(t_CL[i],np.array(u_CL[i])[:,1], kind='linear', fill_value="extrapolate")
    duty_interp_CL_i_2 =interp1d(t_CL_2[i],np.array(u_CL_2[i])[:,1], kind='linear', fill_value="extrapolate")
    duty_interp_CL_i_3 =interp1d(t_CL_3[i],np.array(u_CL_3[i])[:,1], kind='linear', fill_value="extrapolate")
    Udelay_interp_CL_i =interp1d(t_CL[i],np.array(Udelay_CL[i]), kind='linear', fill_value="extrapolate")
    Udelay_interp_CL_i_2 =interp1d(t_CL_2[i],np.array(Udelay_CL_2[i]), kind='linear', fill_value="extrapolate")
    Udelay_interp_CL_i_3 =interp1d(t_CL_3[i],np.array(Udelay_CL_3[i]), kind='linear', fill_value="extrapolate")
    #L_interp_pred_CL_i =interp1d(t_CL[i],Lpred_CL[i], kind='linear', fill_value="extrapolate")
    L_interp_raw_CL.append(L_interp_CL_i(t_interp_CL))
    alpha_interp_CL.append(alpha_interp_CL_i(t_interp_CL))
    alpha_interp_CL_2.append(alpha_interp_CL_i_2(t_interp_CL))
    alpha_interp_CL_3.append(alpha_interp_CL_i_3(t_interp_CL))
    duty_interp_CL.append(duty_interp_CL_i(t_interp_CL))
    duty_interp_CL_2.append(duty_interp_CL_i_2(t_interp_CL))
    duty_interp_CL_3.append(duty_interp_CL_i_3(t_interp_CL))
    Udelay_interp_CL.append(Udelay_interp_CL_i(t_interp_CL))
    Udelay_interp_CL_2.append(Udelay_interp_CL_i_2(t_interp_CL))
    Udelay_interp_CL_3.append(Udelay_interp_CL_i_3(t_interp_CL))
    #L_interp_pred_CL.append(L_interp_pred_CL_i(t_interp_CL))

L_interp_raw_mean_CL = np.mean(L_interp_raw_CL,axis=0)
alpha_interp_mean_CL = np.mean(alpha_interp_CL,axis=0)
alpha_interp_mean_CL_2 = np.mean(alpha_interp_CL_2,axis=0)
alpha_interp_mean_CL_3 = np.mean(alpha_interp_CL_3,axis=0)
duty_interp_mean_CL = np.mean(duty_interp_CL,axis=0)
duty_interp_mean_CL_2 = np.mean(duty_interp_CL_2,axis=0)
duty_interp_mean_CL_3 = np.mean(duty_interp_CL_3,axis=0)
Udelay_interp_mean_CL = np.mean(Udelay_interp_CL,axis=0)
Udelay_interp_mean_CL_2 = np.mean(Udelay_interp_CL_2,axis=0)
Udelay_interp_mean_CL_3 = np.mean(Udelay_interp_CL_3,axis=0)

ci95_CL_raw_exp = 1.96 * np.std(np.asarray(L_interp_raw_CL, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_alpha = 1.96 * np.std(np.asarray(alpha_interp_CL, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_alpha_2 = 1.96 * np.std(np.asarray(alpha_interp_CL_2, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_alpha_3 = 1.96 * np.std(np.asarray(alpha_interp_CL_3, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_duty = 1.96 * np.std(np.asarray(duty_interp_CL, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_duty_2 = 1.96 * np.std(np.asarray(duty_interp_CL_2, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_duty_3 = 1.96 * np.std(np.asarray(duty_interp_CL_3, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_Udelay = 1.96 * np.std(np.asarray(Udelay_interp_CL, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_Udelay_2 = 1.96 * np.std(np.asarray(Udelay_interp_CL_2, dtype=float), axis=0) / np.sqrt(nrepeat)
ci95_CL_raw_exp_Udelay_3 = 1.96 * np.std(np.asarray(Udelay_interp_CL_3, dtype=float), axis=0) / np.sqrt(nrepeat)


#%% Lift
plt.close('all')
#### Measurement
plt.figure()
plt.plot(t_ref, Lref, '--k', label='Reference')
# for i in range(nrepeat):
#     plt.plot(t_CL[i],L_CL[i],linewidth=1)# label=f'run CL {i}')
plt.plot(t_interp_CL, L_mean_interp_CL, 'b',linewidth=3.5, label='MPC CL model, tau=1.6, th=0.5, lbfgsb, ap = 0.05, tref delay, nMPC=60')
plt.plot(t_interp_CL, L_mean_interp_CL_2, 'r',linewidth=3.5, label='MPC CL model, tau=1.6, th=1.5, lbfgsb, ap = 0.05, tref delay, nMPC=60')
plt.plot(t_interp_CL, L_mean_interp_CL_3, 'm',linewidth=3.5, label='MPC CL model, tau=1.6, th=2.5, lbfgsb, ap = 0.05, tref delay, nMPC=60')
#plt.plot(t_interp_CL, L_interp_raw_mean_CL, 'r',linewidth=3.5, label='MPC CL raw')
plt.fill_between(t_interp_CL,L_mean_interp_CL - ci95_CL_exp,L_mean_interp_CL + ci95_CL_exp,color='b',alpha=0.5,label='95% CI')
plt.fill_between(t_interp_CL,L_mean_interp_CL_2 - ci95_CL_exp_2,L_mean_interp_CL_2 + ci95_CL_exp_2,color='r',alpha=0.5,label='95% CI')
plt.fill_between(t_interp_CL,L_mean_interp_CL_3 - ci95_CL_exp_3,L_mean_interp_CL_3 + ci95_CL_exp_3,color='m',alpha=0.5,label='95% CI')
#plt.fill_between(t_interp_CL,L_interp_raw_mean_CL - ci95_CL_raw_exp,L_interp_raw_mean_CL + ci95_CL_raw_exp,color='r',alpha=0.5,label='95% CI')

# ~ for i in range(nrepeat):
    # ~ plt.plot(t_CL[i],Lpred_CL[i], '--',label=f'run CL {i}',linewidth=1)
plt.grid()
plt.ylim([np.min(Lref)-30,np.max(Lref)+30])
plt.ylabel('L (g)')
plt.xlabel('t (s)')
plt.legend()

#### Model
plt.figure()
plt.plot(t_ref, Lref, '--k', label='Reference')
plt.plot(t_interp_CL, Lmodel_mean_interp_CL, 'b',linewidth=3.5, label='MPC CL model, tau=1.6, th=0.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, Lmodel_mean_interp_CL_2, 'r',linewidth=3.5, label='MPC CL model, tau=1.6 th=1.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, Lmodel_mean_interp_CL_3, 'm',linewidth=3.5, label='MPC CL model, tau=1.6, th=2.5, lbfgsb, ap = 0.05, tref delay')
plt.fill_between(t_interp_CL,Lmodel_mean_interp_CL - ci95_CLmodel_exp,Lmodel_mean_interp_CL + ci95_CLmodel_exp,color='b',alpha=0.5,label='95% CI')
plt.fill_between(t_interp_CL,Lmodel_mean_interp_CL_2 - ci95_CLmodel_exp_2,Lmodel_mean_interp_CL_2 + ci95_CLmodel_exp_2,color='r',alpha=0.5,label='95% CI')
plt.fill_between(t_interp_CL,Lmodel_mean_interp_CL_3 - ci95_CLmodel_exp_3,Lmodel_mean_interp_CL_3 + ci95_CLmodel_exp_3,color='m',alpha=0.5,label='95% CI')
plt.grid()
plt.ylim([np.min(Lref)-30,np.max(Lref)+30])
plt.ylabel('L model (g)')
plt.xlabel('t (s)')
plt.legend()

#### Cost
plt.figure()
plt.plot(t_interp_CL,Jmodel_mean_interp_CL,'b',label='th=0.5')
plt.plot(t_interp_CL,Jmodel_mean_interp_CL_2,'r',label='th=1.5')
plt.ylabel('cost')
plt.xlabel('t (s)')
plt.legend()
plt.grid()

plt.figure()
plt.plot(t_interp_CL, alpha_interp_mean_CL, 'b',linewidth=3.5,  label='MPC CL model, tau=0.6, th=1.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, alpha_interp_mean_CL_2, 'r',linewidth=3.5,  label='MPC CL model, tau=1.6, th=1.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, alpha_interp_mean_CL_3, 'm',linewidth=3.5,  label='MPC CL model, tau=2.6, th=1.5, lbfgsb, ap = 0.05, tref delay')
plt.fill_between(t_interp_CL,alpha_interp_mean_CL - ci95_CL_raw_exp_alpha,alpha_interp_mean_CL + ci95_CL_raw_exp_alpha,color='b',alpha=0.5,label='95% CI')
plt.fill_between(t_interp_CL,alpha_interp_mean_CL_2 - ci95_CL_raw_exp_alpha_2,alpha_interp_mean_CL_2 + ci95_CL_raw_exp_alpha_2,color='r',alpha=0.5,label='95% CI')
plt.fill_between(t_interp_CL,alpha_interp_mean_CL_3 - ci95_CL_raw_exp_alpha_3,alpha_interp_mean_CL_3 + ci95_CL_raw_exp_alpha_3,color='m',alpha=0.5,label='95% CI')
plt.grid()
plt.ylabel('alpha (deg)')
plt.xlabel('t (s)')
plt.legend()

plt.figure()
plt.plot(t_interp_CL, duty_interp_mean_CL, 'b',linewidth=3.5, label='MPC CL model, tau=1.6, th=0.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, Udelay_interp_mean_CL, '--b',linewidth=3.5, label='ud, MPC CL model, tau=1.6, th=0.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, duty_interp_mean_CL_2, 'r',linewidth=3.5, label='MPC CL model, tau=1.6, th=1.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, Udelay_interp_mean_CL_2, '--r',linewidth=3.5, label='ud, MPC CL model, tau=1.6, th=1.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, duty_interp_mean_CL_3, 'm',linewidth=3.5, label='MPC CL model, tau=1.6, th=2.5, lbfgsb, ap = 0.05, tref delay')
plt.plot(t_interp_CL, Udelay_interp_mean_CL_3, '--m',linewidth=3.5, label='ud, MPC CL model, tau=1.6, th=2.5, lbfgsb, ap = 0.05, tref delay')
plt.fill_between(t_interp_CL, duty_interp_mean_CL - ci95_CL_raw_exp_duty, duty_interp_mean_CL + ci95_CL_raw_exp_duty,color='b',alpha=0.5,label='95% CI')
plt.fill_between(t_interp_CL, duty_interp_mean_CL_2 - ci95_CL_raw_exp_duty_2, duty_interp_mean_CL_2 + ci95_CL_raw_exp_duty_2,color='r',alpha=0.5,label='95% CI')
plt.fill_between(t_interp_CL, duty_interp_mean_CL_3 - ci95_CL_raw_exp_duty_3, duty_interp_mean_CL_3 + ci95_CL_raw_exp_duty_3,color='m',alpha=0.5,label='95% CI')
plt.grid()
plt.ylabel('duty (%)')
plt.xlabel('t (s)')
plt.legend()

i=4
plt.figure(); 
plt.plot(t_CL[i],MPCit_CL[i],'b', label='MPC CL model, tau=0.6, th=1.5, lbfgsb, ap = 0.05, tref delay, nMPC=60')
plt.plot(t_CL_2[i],MPCit_CL_2[i],'r', label='MPC CL model, tau=1.6, th=1.5, lbfgsb, ap = 0.05, tref delay, nMPC=60')
plt.plot(t_CL_3[i],MPCit_CL_3[i],'m', label='MPC CL model, tau=2.6, th=1.5, lbfgsb, ap = 0.05, tref delay, nMPC=60')
plt.grid()
plt.ylabel('MPC it')
plt.xlabel('t (s)')
plt.legend()

### tau
plt.figure(); 
for i in range(len(tau_twin_CL_2)):
    plt.plot(t_CL_2[i],tau_twin_CL_2[i])
plt.ylabel('tau (s)')
plt.xlabel('t (s)')  

plt.figure(); 
for i in range(len(tau_twin_CL)):
    plt.plot(t_CL[i],tau_twin_CL[i])
plt.ylabel('tau (s)')
plt.xlabel('t (s)')   
 

#### Measurement
plt.figure()
plt.plot(t_ref, Lref, '--k', label='Reference')
for i in range(nrepeat):
    plt.plot(t_CL_3[i],L_CL_3[i],linewidth=1)# label=f'run CL {i}')
plt.ylabel('L (g)')
plt.xlabel('t (s)')    
#%% Normalised lift


#### normalisation
fontsize = 22
# Reference evaluated at measurement times
L_ref_interp = L_ref_np(t_interp_CL)

# Keep only finite data
valid_mask = (
    np.isfinite(t_interp_CL)
    & np.isfinite(L_mean_interp_CL)
    & np.isfinite(L_ref_interp)
)

# Find the scale and offset
A = np.column_stack([
    L_mean_interp_CL[valid_mask],
    np.ones(np.count_nonzero(valid_mask))
])

scale, offset = np.linalg.lstsq(
    A,
    L_ref_interp[valid_mask],
    rcond=None
)[0]

# Normalize the measurement and confidence interval
L_meas_normalised = scale * L_mean_interp_CL + offset
ci95_normalised = abs(scale) * ci95_CL_exp

# Continuous reference for plotting
t_ref_plot = np.linspace(
    np.nanmin(t_interp_CL),
    np.nanmax(t_interp_CL),
    1000
)

fig, ax = plt.subplots()

ax.plot(
    t_interp_CL,
    L_meas_normalised,
    color="m",
    linewidth=3.5,
    label="Normalized measurement"
)

ax.fill_between(
    t_interp_CL,
    L_meas_normalised - ci95_normalised,
    L_meas_normalised + ci95_normalised,
    color="m",
    alpha=0.5,
    label="95\% CI"
)

ax.plot(
    t_ref_plot,
    L_ref_np(t_ref_plot),
    "--k",
    label="reference"
)

ax.grid()
ax.set_ylabel("L (g)",fontsize=fontsize)
ax.set_xlabel("t (s)",fontsize=fontsize)
ax.legend(fontsize=18)

y_min = min(
    np.nanmin(L_meas_normalised - ci95_normalised),
    np.nanmin(L_ref_np(t_ref_plot))
)
y_max = max(
    np.nanmax(L_meas_normalised + ci95_normalised),
    np.nanmax(L_ref_np(t_ref_plot))
)

ax.set_ylim(y_min - 5, y_max + 5)

plt.show()


#%% Filter effect



######Lift, filter effect
# selected_run = -1
# plt.figure()
# plt.plot(t_ref, Lref, '--k', label='Reference')
# plt.plot(t_CL[selected_run],L_CL[selected_run], 'b',label=f'CL, LPF + outlier filter, run {selected_run}')
# plt.plot(t_CL[selected_run],L_noFilter_CL[selected_run], 'r',label=f'CL, outlier filter, run {selected_run}')
# #plt.plot(t_CL[selected_run],L_noFilter2_CL[selected_run], 'm',label=f'thread CL, outlier filter, run {selected_run}')
# plt.grid()
# plt.ylabel('L (g)')
# plt.xlabel('t (s)')
# plt.legend()


# #### Lift succesive meas during one run
selected_run = 0
plt.figure()
plt.plot(t_ref, Lref, '--k', label='Reference')
plt.plot(t_interp_CL,L_interp_raw_mean_CL)
plt.plot(t_CL[selected_run],L_raw_CL[selected_run][:,0], 'b',label=f'CL raw, run {selected_run}, 0')
plt.plot(t_CL[selected_run],L_raw_CL[selected_run][:,1], 'r',label=f'CL raw, run {selected_run}, 1')
plt.plot(t_CL[selected_run],L_raw_CL[selected_run][:,2], 'limegreen',label=f'CL raw, run {selected_run}, 2')
# ~ plt.plot(t_CL[selected_run],L_noFilter_CL[selected_run], 'r',label=f'CL, outlier filter, run {selected_run}')
plt.grid()
plt.ylabel('L (g)')
plt.xlabel('t (s)')
plt.legend()

# #### Raw succesive meas during one run
# n_sample = 5
# fig, axs = plt.subplots(4, 2, figsize=(6, 10), constrained_layout=True)
# axs = axs.flatten()
# len_run_Xi = len(t_CL[selected_run])
# print(X_CL.shape,len_run_Xi)
# for i in range(8):
#   axs[i].plot(t_CL[selected_run],X_CL[i,0:n_sample*len_run_Xi:n_sample], 'k',label='raw data')
#   axs[i].plot(t_CL[selected_run],X_CL[i,n_sample*len_run_Xi:n_sample*len_run_Xi*2:n_sample], 'b',label='raw data')
#   axs[i].plot(t_CL[selected_run],X_CL[i,n_sample*len_run_Xi*2:n_sample*len_run_Xi*3:n_sample], 'r',label='raw data')
#   axs[i].set_title(f"{hx_labels[i]}")
#   axs[i].set_ylabel("Raw LC signal")
#   axs[i].set_xlabel("Sample number")
#   axs[i].grid(True)
#   axs[i].legend()
  


# for i in range(len(L_raw_CL)):
# 	
# 	flag_order = (
# 		((L_raw_CL[i][:, 0] < L_raw_CL[i][:, 1]) &
# 		(L_raw_CL[i][:, 1] < L_raw_CL[i][:, 2]) ) |
# 		((L_raw_CL[i][:, 0] > L_raw_CL[i][:, 1]) &
# 		(L_raw_CL[i][:, 1] > L_raw_CL[i][:, 2]) ) 
# 	)
# 	print('Ordering percentage {}%'.format(np.sum(flag_order.astype(int))/len(flag_order)*100))

# for i, arr in enumerate(L_raw_CL):
#     flag_order = (
#         np.all(np.diff(arr, axis=1) > 0, axis=1) |
#         np.all(np.diff(arr, axis=1) < 0, axis=1)
#     )

#     print(f'Ordering percentage v2 {flag_order.mean() * 100:.2f}%')
    
    
# ~ plt.figure()
# ~ plt.plot(t_CL[selected_run],flag_order)



#%% Comparison lift and alpha
plt.figure()
plt.plot(t_ref, (Lref-np.min(Lref))/(np.max(Lref)-np.min(Lref)), '--k', label='lift reference')
i = 4
plt.plot(np.roll(t_CL[i],-1),(alpha_CL[i] - np.min(alpha_CL[i]))/(np.max(alpha_CL[i])-np.min(alpha_CL[i])),'b', label=f'alpha  run{i} min max')
#plt.plot(np.roll(t_CL[i],-1),(L_CL[i] - np.min(L_CL[i]))/(np.max(L_CL[i])-np.min(L_CL[i])),'m', label=f'lift run{i} min max')
plt.plot(t_CL[i],(Lmodel_CL[i] - np.min(Lmodel_CL[i]))/(np.max(Lmodel_CL[i])-np.min(Lmodel_CL[i])),'m', label=f'lift model run{i} min max')
#plt.plot(t_interp_CL,(L_interp_raw_mean_CL-np.min(L_interp_raw_mean_CL))/(np.max(L_interp_raw_mean_CL)-np.min(L_interp_raw_mean_CL)),'m', label='lift min max')
plt.xlabel('t (s)')
plt.legend()
plt.grid()



u_CL_i = np.array(u_CL_2[i])
plt.figure()
plt.plot(t_CL_2[i],u_CL_i[:,0], '.-',label=f'run CL {i}')


plt.figure()
plt.plot(t_ref, (Lref-np.min(Lref))/(np.max(Lref)-np.min(Lref)), '--k', label='lift reference')
for i in range(len(t_CL)):
    plt.plot(t_CL[i],(L_CL[i] - np.min(L_CL[i]))/(np.max(L_CL[i])-np.min(L_CL[i])),'m', label=f'lift model run{i} min max')
#plt.plot(t_interp_CL,(L_interp_raw_mean_CL-np.min(L_interp_raw_mean_CL))/(np.max(L_interp_raw_mean_CL)-np.min(L_interp_raw_mean_CL)),'m', label='lift min max')
plt.xlabel('t (s)')
plt.legend()
plt.grid()

plt.figure()
plt.plot(t_ref, (Lref-np.min(Lref))/(np.max(Lref)-np.min(Lref)), '--k', label='lift reference')
for i in range(len(t_CL)):
    plt.plot(t_CL_3[i],(L_CL_3[i] - np.min(L_CL_3[i]))/(np.max(L_CL_3[i])-np.min(L_CL_3[i])),'m', label=f'lift model run{i} min max')
#plt.plot(t_interp_CL,(L_interp_raw_mean_CL-np.min(L_interp_raw_mean_CL))/(np.max(L_interp_raw_mean_CL)-np.min(L_interp_raw_mean_CL)),'m', label='lift min max')
plt.xlabel('t (s)')
plt.legend()
plt.grid()




## Alpha
plt.figure()
for i in range(nrepeat):
    plt.plot(t_CL[i],alpha_CL[i],'m', label=f'run CL{i}')
plt.grid()
plt.ylabel('alpha (deg)')
plt.xlabel('t (s)')
plt.legend()

#### Step control actions
selected_run = 0
u_test = []
for i in range(len(u_CL[selected_run])):
   u_test.append(u_CL[selected_run][i][0])

plt.figure()
plt.plot(t_CL[selected_run],u_test) #np.array(u_CL[selected_run])[:,0])
plt.ylabel('step ')
plt.xlabel('t (s)')


selected_run = 1
plt.figure()
plt.plot(t_CL[selected_run],alpha_CL[selected_run],'b', label=f'alpha CL, run {selected_run}')
plt.plot(t_CL[selected_run],alpha_dot_CL[selected_run],'r', label=f'alpha dot CL, run{selected_run}')
# ~ plt.plot(t_CL[selected_run],alpha_mot_CL[selected_run],'m', label=f'alpha_mot CL{selected_run}')
plt.grid()
plt.ylabel('alpha (deg)')
plt.xlabel('t (s)')
plt.legend()



# Actions
# ~ plt.figure()
# ~ plt.plot(tc_OL_exp[0],u_OL_exp[0],'.-',label='OL exp')
# ~ plt.plot(t_OL_sim,u_OL_sim[:,0],'.-',label='OL sim')
# ~ for i in range(1,nrepeat):
    # ~ plt.plot(t_CL[i],u_CL[i], label=f'run CL {i}')
# ~ plt.legend()

print(u_CL[0])
plt.figure()
for i in range(nrepeat):
    arr = np.array([[x[0][0], x[1]] for x in u_CL[i]])
    #arr = np.array(u_CL[i])
    plt.plot(t_CL[i],arr[:,1], label=f'run CL {i}')
plt.legend()
plt.ylabel('Fan duty (%)')
plt.xlabel('t (s)')

#plt.show()

### Comparison between the model and the measurement during MPC experiment


#%% Lift polar
# =========================
CALIBRATION_NUM_weight = 37
CALIBRATION_NUM_polar  = 37


folder_polar = '../DIOGENIS/polar_{}/'.format(CALIBRATION_NUM_polar)
folder_weight = '../Post processing/weight_output/CALIBRATION_{}/'.format(CALIBRATION_NUM_weight)


duty_cycle_list = [0, 30, 40, 50]
duty_cycle_list_noZero = np.array(duty_cycle_list[1:])

nRepeat_Wind = 2
removeOulier = True

basis_type = 'lc'
folder_weight   = folder_weight #+ 'reduced_minmax_alpha1/'

ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
ridge_model_mom = joblib.load(folder_weight + "ridge_model_mom.joblib")

scaler     = joblib.load(folder_weight + "x_scaler.joblib")
scaler_mom = joblib.load(folder_weight + "x_scaler_mom.joblib")

ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}



pitch_list, X_pitch_flow, Y_pitch_flow, L_interp_noFlow, D_interp_noFlow = loadPolarData(
    duty_cycle_list,
    nRepeat_Wind,
    ridge_dict,
    removeOulier=removeOulier,
    folder_polar=folder_polar
)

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


def fast_interp_jax(U, theta, U_grid, theta_grid, values):
    """
    Bilinear interpolation on regular grid with clipping.
    """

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
    
    

duty_fan_step = [10,20]
tau_fan_duty_step =[1.6,1.9]
tau_fan_interp = interp1d(duty_fan_step, tau_fan_duty_step, kind='linear', fill_value="extrapolate")


tau_poly_coeff   = np.polyfit(duty_fan_step, tau_fan_duty_step, deg=1)
tau_poly_coeff_j = jnp.array(tau_poly_coeff)
n_delay = 0
def tau_fan_jax(U):
    # a_, b_, c_ = tau_poly_coeff_j
    # return a_ * U * U + b_ * U + c_
    b_, c_ = tau_poly_coeff_j
    return  b_ * U + c_

def step_first_order_fan_python(t_now, u, y_prev, buffer,dt_control):
    tau = 2.6
    y = dt_control * (u - y_prev) / tau + y_prev
    return y

######## Force modelled/exp comparison using experimental input ########
selected_run = -1
U_min = 40

buffer_fan = deque([U_min] * max(2, 1), maxlen=max(2, 1))



U_delay_curr = U_min
t_prev = t_CL_3[selected_run][0]
L_est_CL = []
for i in range(1,len(t_CL_3[selected_run])):
	t_i = t_CL_3[selected_run][i] 
	alpha_i = alpha_CL_3[selected_run][i] 
	dt_control = t_i - t_prev
	t_prev = t_i
	U_delay_curr = Udelay_CL_3[selected_run][i]
	L_est_CL.append(float(fast_interp_jax(U_delay_curr,np.deg2rad(alpha_i), U_grid_jax, theta_grid_jax, Lift_table_jax)))

plt.figure()
plt.plot(t_CL_3[selected_run][1:],L_est_CL)	
plt.plot(t_CL_3[selected_run],Lmodel_CL_3[selected_run])	

print(np.diff(t_CL[selected_run]))
print(np.mean(np.diff(t_CL[selected_run]))/0.2)

L_lpf = [L_est_CL[0]]
alpha = 0.2
for i in range(1,len(L_est_CL)):

   L_lpf.append(L_lpf[-1] +  alpha * (L_est_CL[i] - L_lpf[-1]))

plt.figure()
plt.plot(t_ref, Lref, '--k', label='Reference')
plt.plot(t_CL[selected_run][1:],L_est_CL,label=f'model run {selected_run}')
plt.plot(t_CL[selected_run][1:],L_lpf,label=f'model run {selected_run} lpf')
plt.plot(t_CL[selected_run],np.array(L_CL[selected_run]),label=f'meas run {selected_run}')
plt.plot(t_interp_CL, L_mean_interp_CL, 'm',linewidth=3.5, label='MPC CL mean exp')
plt.ylabel('L (g)')
plt.xlabel('t (s)')
plt.legend()
plt.grid()


plt.figure()
plt.plot(t_CL[selected_run],alpha_CL[selected_run],label=f'model run {selected_run}')
plt.ylabel('alpha (deg)')
plt.xlabel('t (s)')
plt.legend()
plt.grid()

plt.figure()
plt.plot(t_CL[selected_run],u_CL_sel[:,1],label=f'model run {selected_run}')
plt.ylabel('u (%)')
plt.xlabel('t (s)')
plt.legend()
plt.grid()



######## Dynamics modelled/exp comparison using experimental input ########
dt_control = 0.005
zeta_opt = 0.029
wn_opt = 109.44
b1_opt = -5.12

a1 = 2 * zeta_opt * wn_opt
a0 = wn_opt ** 2
b1 = b1_opt
b0 = wn_opt ** 2
dt = 0.005
dt_control = dt
delta_theta = np.deg2rad(0.225)
a1_j = jnp.array(a1)
a0_j = jnp.array(a0)
b1_j = jnp.array(b1)
b0_j = jnp.array(b0)
dt_j = jnp.array(dt)
dt_control_j = jnp.array(dt_control)
delta_theta_j = jnp.array(delta_theta)
def predict_dynamics_jax(state, u):
    theta_w, theta_w_dot, theta_m = state

    theta_m_next = theta_m + u * delta_theta_j
    theta_m_dot = (theta_m_next - theta_m) / dt_j

    theta_w_ddot = (
        -a1_j * theta_w_dot
        -a0_j * theta_w
        + b1_j * theta_m_dot
        + b0_j * theta_m_next
    )

    theta_w_dot_next = theta_w_dot + theta_w_ddot * dt_j
    theta_w_next = theta_w + theta_w_dot_next * dt_j

    return jnp.array([theta_w_next, theta_w_dot_next, theta_m_next])
    
theta_w_model_list = []
state = [0,0,0]
for i in range(len(u_CL_sel[:,0])):
    u = -u_CL_sel[i,0]
    state_next = predict_dynamics_jax(state,u)
    state = state_next 
    theta_w_model_list.append(np.rad2deg(state_next[0]))


plt.figure()
plt.plot(t_CL[selected_run],theta_w_model_list,label=f'model run {selected_run}')
plt.plot(t_CL[selected_run],np.array(alpha_CL[selected_run]),label=f'meas run {selected_run}')
plt.ylabel('alpha (deg)')
plt.xlabel('t (s)')
plt.legend()
plt.grid()


# ~ X_CL = X_CL.T
# ~ n = int(X_CL.shape[0]/nrepeat/3)
# ~ print(X_CL.shape)
# ~ print(n)

nmeas = 5

X_CL = X_CL.T
n =len(t_CL[0])
print(X_CL.shape)

print('---',scaler)

X_list = []
LD_list = []
for i in range(nmeas):
   X_list.append(X_CL[i:n*nmeas:nmeas,:])
   LD_i = rawToForce(np.atleast_2d(X_list[i]).T, ridge_model,scaler=scaler,basis_type=basis_type)
   LD_list.append(LD_i[0,:] - L_interp_noFlow(alpha_CL[0]))


plt.figure()
plt.plot(t_CL[1],L_interp_noFlow(alpha_CL[1]),'k')
plt.ylabel('L (g)')
plt.xlabel('alpha (deg)')
plt.grid()

color_list = ['b','r','m','limegreen','gray']
label_list = ['1','2','3','4','5']
fig, axs = plt.subplots(4, 2, figsize=(6, 10), constrained_layout=True)
axs = axs.flatten()
for i in range(X_list[0].shape[1]):
  for j in range(nmeas):
    axs[i].plot(t_CL[0],X_list[j].T[i,:], color = color_list[j],label=label_list[j])
  axs[i].set_title(f"{hx_labels[i]}")
  axs[i].set_ylabel("Raw LC signal")
  axs[i].set_xlabel("Sample number")
  axs[i].grid(True)
  axs[i].legend()

plt.figure()
plt.plot(t_ref, Lref, '--k', label='Reference')
for j in range(nmeas):
  plt.plot(t_CL[0],LD_list[j], color = color_list[j],label=label_list[j])
plt.ylabel('L (g)')
plt.xlabel('t (s)')
plt.legend()
plt.grid()
plt.show()

