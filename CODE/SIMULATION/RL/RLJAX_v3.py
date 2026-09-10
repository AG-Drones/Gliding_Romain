import os
import sys
from collections import deque

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

import jax
import jax.numpy as jnp

import copy


import torch


from buffer import ReplayBuffer
from qagent import DQNAgent

from jaxopt import LBFGS, ScipyMinimize, ProjectedGradient

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))
from UTILS.utils import (
    av_mat,
    rawToForce,
    plotPolarsData,
    computeCoeffPolar,
    removeOutlierFilter,
    loadPolarData,
)

# ============================================================
# JAX setup
# ============================================================
jax.config.update("jax_enable_x64", True)
#jax.config.update("jax_disable_jit", True)

"""
JAX-based rewrite of the MPC core.

Main changes vs original:
- Replaces scipy.optimize.minimize(SLSQP) with projected gradient descent in JAX
- Replaces Python-loop MPC rollout with jax.lax.scan
- Replaces deque-based fan delay inside MPC rollout with a fixed-size JAX buffer
- Keeps loading / plotting / offline model code in NumPy / SciPy / joblib

Notes:
- First MPC call will compile and be slower; later calls should be much faster.
- The optimizer here is intentionally simple and robust.
- If you want even more speed, solve MPC every few simulation steps instead of every dt.
"""

#%% Simulation parameters
# =========================
Tf = 15.0
dt_control = 0.005
dT_sampling = 0.01

t = np.linspace(0, Tf, int(Tf / dt_control))

u_min, u_max = -1.0, 1.0
U_min, U_max = 30.0, 50.0

w_alpha = 0 #0.1
w_U = 0.0
w_smooth_cost_step = 0 #1
w_smooth_cost_duty = 0 #0.1




#%% Lift polar
# =========================
CALIBRATION_NUM_w = 37
CALIBRATION_NUM_p = 37


folder_polar = '../../calibration_data/polar_{}/'.format(CALIBRATION_NUM_p)
folder_weight = '../../calibration_data/weight_output/CALIBRATION_{}/'.format(CALIBRATION_NUM_w)

duty_cycle_list = [0, 30, 40, 50]
duty_cycle_list_noZero = np.array(duty_cycle_list[1:], dtype=np.float64)

nRepeat_Wind = 2
removeOulier = True

basis_type = 'lc'

ridge_model = joblib.load(folder_weight + "ridge_model.joblib")
ridge_model_mom = joblib.load(folder_weight + "ridge_model_mom.joblib")

scaler = joblib.load(folder_weight + "x_scaler.joblib")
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

Lift_list = []
for j in range(len(duty_cycle_list_noZero)):
    Lift_list.append(Y_pitch_flow[j][0, :] - L_interp_noFlow(pitch_list[j]))

Lift_list = np.array(Lift_list, dtype=np.float64)
Lift_list = Lift_list.reshape(len(duty_cycle_list_noZero), len(pitchAngle))

pitchAngle_rad = np.deg2rad(pitchAngle)



# Convert interpolation data to JAX arrays once
U_grid_jax = jnp.array(duty_cycle_list_noZero)
theta_grid_jax = jnp.array(pitchAngle_rad)
Lift_table_jax = jnp.array(Lift_list)

#%% Dynamic parameters
# =========================
zeta_opt = 0.029
wn_opt   = 109.44
b1_opt   = -5.12

a1 = 2 * zeta_opt * wn_opt
a0 = wn_opt ** 2
b1 = b1_opt
b0 = wn_opt ** 2

delta_theta = np.deg2rad(0.225)

# JAX constants
a1_j = jnp.array(a1)
a0_j = jnp.array(a0)
b1_j = jnp.array(b1)
b0_j = jnp.array(b0)
dt_j = jnp.array(dt_control)
dt_control_j = jnp.array(dt_control)
delta_theta_j = jnp.array(delta_theta)


#%% Fan delay
# =========================

#### Load tau
#folder_tau_fan = './fan_npy/'
#tau_fan_duty = np.load(folder_tau_fan + 'tau_fan_red.npy')
# duty_fan = np.array([30, 40, 50], dtype=np.float64)

# tau_fan_interp = interp1d(duty_fan, tau_fan_duty, kind='quadratic', fill_value="extrapolate")

duty_fan_step     = [10,20]
tau_fan_duty_step = [2.6,2.6]
tau_fan_interp    = interp1d(duty_fan_step, tau_fan_duty_step, kind='linear', fill_value="extrapolate")


# duty_test = np.linspace(30, 50, 100)
# # plt.figure()
# # plt.plot(duty_fan, tau_fan_duty, 'k.-', label='tau-model from exp')
# # plt.plot(duty_test, tau_fan_interp(duty_test), label='interp')
# # plt.legend()

#### Fan dead time
td = 0 #2.4 #2.4
n_delay = int(np.round(td / dt_control))
# tau_ref = 1.3
# tau_ref_jnp = jnp.array(tau_ref)

# Python buffers for real simulation loop
#buffer_fan = deque([U_min] * max(n_delay, 1), maxlen=max(n_delay, 1))
buffer_fan = deque([U_min] * max(2, 1), maxlen=max(2, 1))

# JAX tau fit: use quadratic poly to avoid scipy interp inside jit
tau_poly_coeff   = np.polyfit(duty_fan_step, tau_fan_duty_step, deg=1)
tau_poly_coeff_j = jnp.array(tau_poly_coeff)

def tau_fan_jax(U):
    a_, b_, c_ = tau_poly_coeff_j
    return a_ * U * U + b_ * U + c_

def step_first_order_fan_python(t_now, u, y_prev, buffer):
    buffer.append(float(u))
    if n_delay > 0:
        # buffer.append(float(u))
        if t_now > td:
            u_del = buffer[0]
        else:
            u_del = U_min
    else:
        u_del = float(u)
    
    tau = float(tau_fan_interp(np.abs(u_del - buffer[-2]))) # tau_ref
    y = dt_control * (u_del - y_prev) / tau + y_prev
    return y

#%% MPC parameters
# =========================
f_sc    = 20
dT_sc   = 1 / f_sc
dT_meas = 0 #0.1

#### Safety margin, apply control every dT_sc_control
safety_margin = 10
dT_sc_control = 0.002 #dt_control * safety_margin


# JAX constants
dT_sc_j = jnp.array(dT_sc)
dT_meas_j       = jnp.array(dT_meas)
dT_sc_control_j = jnp.array(dT_sc_control)
td_j = jnp.array(td)
n_delay_j = n_delay


#%% Reference lift
# =========================
f_ref = 0.5

t_step_0 = 5.0
t_step_1 = 10.0

t_steps = [t_step_0, t_step_1]

L_step_0 = 20.0 #20: MPC trained
L_step_1 = 70.0 #70: MPC trained

L_sin_off = 30.0
L_sin_amp = 30.0
t_off_sin = np.max(t_steps)

def L_ref_np(t_in):
    return np.piecewise(
        t_in,
        [t_in < t_step_0, (t_in >= t_step_0) & (t_in < t_step_1), t_in >= t_step_1],
        [
            L_step_0,
            L_step_1,
            lambda x: L_sin_off + L_sin_amp * np.sin(2 * np.pi * f_ref * (x - t_off_sin))
        ]
    )

def L_ref_jax(t_in):
    return jnp.where(
        t_in < t_step_0,
        L_step_0,
        jnp.where(
            t_in < t_step_1,
            L_step_1,
            L_sin_off + L_sin_amp * jnp.sin(2.0 * jnp.pi * f_ref * (t_in - t_off_sin))
        )
    )

#%% JAX model functions
# =========================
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

def cost_aero_jax(L, L_ref_val, alpha, U, track_separated_cost=False):
    c1 = (L - L_ref_val) ** 2
    c2 = w_alpha * alpha ** 2
    c3 = w_U * U ** 2

    if track_separated_cost:
        return c1, c2, c3
    return c1 + c2 + c3



#%% DQN 
# =========================

#### Hyper parameters
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DQN_LOAD_AGENT = False
folder_agent = './saved_RL_agent/'

DQN_OBS_DIM = 3
DQN_ACT_DIM = 1

DQN_GAMMA       = 0.99
DQN_tau         = 0.005 # soft update
DQN_BATCH_SIZE  = 64
DQN_BUFFER_SIZE = 30000 #2500 #5000


# Reward weights. Tune these experimentally.
DQN_W_ERR            = 1.0
DQN_W_DS             = 5
DQN_W_DU             = 0 #0.5
DQN_W_THETABOUND     = 0 #5000# 150000 #1000 #1000


EPSILON_REF = 0  #.4

n_train_per_ep = 60 # number of q updates after each episode

LR_Q = 1e-3 # adam learning rate

#### NB of CONTROL ACTIONS
NB_CONTROL_ACTIONS = 2

# State scaling
OBS_MIN  = np.array([0.0, 30.0, np.deg2rad(-15)])
OBS_MAX  = np.array([100.0, 50.0, np.deg2rad(15)])

#### Action Table
ACTION_TABLE = [
    (-1, 10),
    (-1, 7),
    (-1, 5),
    (-1, 2),
    (0, 0),
    (+1, 2),
    (+1, 5),
    (+1, 7),
    (+1, 10)
]


if NB_CONTROL_ACTIONS == 2:
    FAN_ACTIONS = list(range(30, 51, 2))  # 30, 32, ..., 50

    ACTION_TABLE = [
        (step, duration, fan_pwm)
        for step, duration in ACTION_TABLE
        for fan_pwm in FAN_ACTIONS
    ]
    
#### Running hyperparameters
n_ep         = 200       # number of episodes

EXPLORATION_EVERY       =  2
END_EXPLORATIONONLY_INIT = 5
END_EXPLORATION          = 15
DQN_START_TRAINING_AFTER = 5 # in terms of ep

ABORT_IF_OOB = True # stop simulation if oob
ADAPTATIVE_EXPLORATION = False

theta_w_max = np.deg2rad(15)
print_every = 10000



REW_SCALE = 1000
#%%% Scaling functions
def unscale_obs(obs_sc,obs_min,obs_max):
    return obs_sc* (obs_max - obs_min) + obs_min

def scale_obs(obs,obs_min,obs_max):
    return (obs - obs_min) / (obs_max - obs_min)

def make_ddpg_obs(L_meas, L_ref_val, U_mpc, theta_w):
    error = float(L_meas - L_ref_val)
    #derror = float((error - prev_error) / dt)
    # obs = np.array([
    #     error, derror, float(L_meas), float(L_ref_val),
    #     float(U_mpc), float(U_eff), float(theta_w),
    # ], dtype=np.float32)
    obs = np.array([
        error, float(U_mpc), float(theta_w),
    ], dtype=np.float32)
    return scale_obs(obs,OBS_MIN,OBS_MAX)

#%% Agent init

dqn_agent  = DQNAgent(DQN_OBS_DIM,len(ACTION_TABLE), LR_Q, DQN_GAMMA, DQN_tau, EPSILON_REF)
dqn_replay = ReplayBuffer(DQN_OBS_DIM, DQN_ACT_DIM, DQN_BUFFER_SIZE, DQN_BATCH_SIZE)


#%% Run
# =========================


#### Init
U_ref      = 40
U_step_ref = 30
best_R = -1e6
t_r_prev_sim = 0.0
n_steps      = len(t)    # number of Euler steps per episode
t_curr       = 0
U_delay      = U_min
init_U_cmd   = U_delay


#### Bookeeping
theta_w_hist_hist, theta_w_dot_hist, theta_m_hist = [], [], []
rew_history, cost_alpha_history, cost_U_history = [], [], []
u_delay_list = []
ddpg_deltaU_history, ddpg_reward_history = [], []
ddpg_actor_loss_history, ddpg_critic_loss_history = [], []
loss_cost_list    = []
cum_rew_list      = []
delta_s_list_list = []

u_list_hist,t_list_hist,L_list_list_log = [], [], []
u_delay_list_list = []
error_list_list   = []
tf_list_list =[]
duration_list_list = []

rew_1_list,rew_2_list,rew_3_list,rew_4_list = [],[],[],[]

dqn_debug = []
    


#### Load agent
if DQN_LOAD_AGENT:
    print('--------- \n Loading agent \n ----------')
    dqn_agent.q.load_state_dict(torch.load(folder_agent + "dqn_q.pt", map_location=DEVICE))
    dqn_agent.q_target.load_state_dict(torch.load(folder_agent + "dqn_q_target.pt", map_location=DEVICE))



for i in range(n_ep):
    print('ep',i,'/',n_ep)
    
    U_delay_next,theta_w_next = 0,0
    tk,t_r_prev = 0,0
    
    dqn_step  = 0 # start saving in the buffer when dqn_step>1
    reward    = 0
    error_now = 0
    cum_rew   = 0
    obs_ddpg_prev = [0,0,0] # init value doesn't matter
    delta_s,delta_U   = 0,0
    delta_s_prev, delta_U_prev = 0,0
    duration = -10
    steps_since_lc = 0
    action_idx_prev = 0
    L_meas_k = 0
    
    #### State init
    theta_w_curr = 0.0
    theta_w_dot  = 0.0
    theta_m_curr = 0.0

    
    U_delay    = U_min
    U_step_ref = U_min
    U_step_ref_rev = U_min
    
    # init fan buffer
    buffer_fan = deque([U_min] * max(2, 1), maxlen=max(2, 1))
    
    # Bookeeping init
    u_hist, t_hist, L_list_log = [], [], []
    delta_s_list = []
    theta_w_hist = []
    u_delay_list = []
    error_list = []
    tf_list = []
    duration_list = []
    
    rew_1,rew_2,rew_3,rew_4 = [],[],[],[]
       
    ##### Exploration/exploitation
    # if (i % EXPLORATION_EVERY == 0 or i >= END_EXPLORATION) and i>END_EXPLORATIONONLY_INIT:
    #     dqn_agent.epsilon = 0
    #     print('ep', i,'exploitation')
    # else:
    #     dqn_agent.epsilon = EPSILON_REF
    #     print('ep', i,'exploration',dqn_agent.epsilon)
    
    #### Adaptative lr
    # if i>10:
    #     new_lr =LR_Q*2
    # elif i>20:
    #     new_lr =LR_Q*10
    
    key = jax.random.PRNGKey(0)
    
    if ADAPTATIVE_EXPLORATION:
        for param_group in dqn_agent.opt.param_groups:
            param_group['lr'] = LR_Q * ((-np.exp(-0.2*i) +1)*20 + 1 )
            print('LR = {}'.format(param_group['lr']))
        
    tk = dT_sc - dt_control
    it_number = 0
    tk_prev = -100
    while tk < Tf: # episode duration

        it_number += 1
        
        #### Shortcut
        if NB_CONTROL_ACTIONS == 1:
            U_step_ref = U_ref 
        
        #### Check timing
        t_r               = jnp.mod(tk, dT_sc)
        nolc_window       = t_r < (dT_sc_j - dT_meas_j)
        enough_time       = (t_r - t_r_prev) >= dT_sc_control_j
        #apply_new_control = nolc_window & enough_time
        apply_new_control =  enough_time

        #print(tk,tk_prev)
        lc_window_ended   = (tk - tk_prev) >= (dT_sc_j*0.9)
        tk_prev = tk
        
        # print(nolc_window,enough_time,lc_window_ended)
        # print(t_r)
        
        t_r_prev_next = jnp.where(apply_new_control, t_r, t_r_prev)
        
        #### t
        if lc_window_ended:
            
            #print('-------- LC time', tk)
            steps_since_lc = 0  
            
            key, subkey = jax.random.split(key)

            noise = jax.random.uniform(
                subkey,
                minval=-20.0,
                maxval=20.0
            )
            
            # Fake measure
            L_meas_k = fast_interp_jax(U_delay, theta_w_curr, U_grid_jax, theta_grid_jax, Lift_table_jax) + noise
            # Ref
            L_ref_k = L_ref_jax(tk)
            
            # Format measure into obs: error, float(U_mpc), float(theta_w)
            obs_ddpg = make_ddpg_obs(L_meas    = L_meas_k,L_ref_val = L_ref_k, U_mpc     = U_delay,theta_w   = theta_w_curr)
            
            
            action_idx = dqn_agent.act(obs_ddpg)
            
            ##### Exploration/Exploitation
            if (i % EXPLORATION_EVERY == 0 ) or (i< END_EXPLORATIONONLY_INIT):
                action_idx = np.random.randint(len(ACTION_TABLE))
            else: 
                print(i,'exploitation',action_idx)
            
            if i >= END_EXPLORATION:
                EXPLORATION_EVERY = 15
                
            action_idx = np.clip(action_idx, 0, len(ACTION_TABLE)-1)
           # print(action_idx, obs_ddpg)
           
            if NB_CONTROL_ACTIONS == 2:
                s_value, duration, U_step_ref = ACTION_TABLE[action_idx]
            else:
                s_value, duration = ACTION_TABLE[action_idx]


            theta_violation =  theta_w_curr 

            error_now = float(L_meas_k - L_ref_k)
            reward = (
                -DQN_W_ERR * error_now ** 2
                -DQN_W_DS * delta_s_prev ** 2
                -DQN_W_DU * delta_U_prev ** 2
                -DQN_W_THETABOUND * theta_violation **2
            )/REW_SCALE
                        
            rew_1.append(DQN_W_ERR * error_now ** 2)
            rew_2.append(DQN_W_DS * delta_s_prev ** 2)
            rew_3.append(DQN_W_DU * delta_U_prev ** 2)
            rew_4.append(DQN_W_THETABOUND * theta_violation **2)
            
            # Abort and add in buffer
            if (obs_ddpg_prev[-1]>1 or obs_ddpg_prev[-1]<0) and ABORT_IF_OOB:
                #reward = reward - 1e6
                dqn_replay.add(
                    obs_ddpg_prev,
                    np.array([action_idx_prev]),
                    np.array([reward]),
                    obs_ddpg,
                    np.array([1])
                )
                print('alpha oob: exiting')
                break

            # Add in buffer
            if dqn_step>0:
                if NB_CONTROL_ACTIONS == 2:
                    s_value_prev, duration_rev, U_step_ref_rev = ACTION_TABLE[action_idx_prev]
                delta_U = (U_step_ref - U_step_ref_rev)
                delta_s = (s_value - s_value_prev)
                dqn_replay.add(
                    obs_ddpg_prev,
                    np.array([action_idx_prev]),
                    np.array([reward]),
                    obs_ddpg,
                    np.array([0.0])
                )
            
            dqn_step       += 1
            obs_ddpg_prev   = obs_ddpg
            delta_s_prev    = delta_s
            delta_U_prev    = delta_U
            action_idx_prev = action_idx
            
            t_r_prev = 0
            
            cum_rew += reward
            
            
            # Free dynamics due to Lc measurement in the experiment
            for ii in range(int(dT_sc_j/dt_control)):
                #print(ii)
                #### State update
                state_np   = np.array([theta_w_curr, theta_w_dot, theta_m_curr], dtype=np.float64)
                state_next = np.array(predict_dynamics_jax(jnp.array(state_np), jnp.array(float(0))))
                theta_w_curr, theta_w_dot, theta_m_curr = state_next
            
                # Apply fan delay in real sim loop using Python helper
                U_delay = step_first_order_fan_python(tk, U_step_ref_rev, U_delay, buffer_fan)
                
                tk += dt_control
 
        # Apply control 
        for ii in range(duration):
            #print(ii,duration)
            s = s_value
            u_apply = int(np.clip(np.round(s), -1, 1))   
        
            #### State update
            state_np   = np.array([theta_w_curr, theta_w_dot, theta_m_curr], dtype=np.float64)
            state_next = np.array(predict_dynamics_jax(jnp.array(state_np), jnp.array(float(u_apply))))
            theta_w_curr, theta_w_dot, theta_m_curr = state_next
    
            # Apply fan delay in real sim loop using Python helper
            U_delay = step_first_order_fan_python(tk, U_step_ref, U_delay, buffer_fan)
    
            tk += dt_control
        
            rew_history.append(float(reward))
        
            # Log
            theta_w_hist.append(theta_w_curr)
            theta_w_dot_hist.append(theta_w_dot)
            theta_m_hist.append(theta_m_curr)
            u_hist.append([u_apply, U_step_ref])
            t_hist.append(tk)
            u_delay_list.append(U_delay)
            L_list_log.append(L_meas_k)
            delta_s_list.append(delta_s)
            error_list.append(error_now)
            duration_list.append(duration)
       
        
    #dqn_debug.append(copy.deepcopy(dqn_agent))

    if i > DQN_START_TRAINING_AFTER:
        for i_train in range(n_train_per_ep):
            loss_cost_list.append(dqn_agent.train_step(dqn_replay))
        print('Q net loss', loss_cost_list[-1])
    print('Cummulative reward', cum_rew)
    
    if cum_rew > best_R and tk>=0.9*Tf:
        print(' ----- \n Best reward \n -----')
        best_R  = cum_rew
        torch.save(dqn_agent.q.state_dict(), "dqn_q.pt")
        torch.save(dqn_agent.q_target.state_dict(), "dqn_q_target.pt")
    
    error_list_list.append(error_list)
    cum_rew_list.append(cum_rew)
    theta_w_hist_hist.append(theta_w_hist)
    theta_w_dot_hist.append(theta_w_dot)
    theta_m_hist.append(theta_m_curr)
    u_list_hist.append(u_hist)
    t_list_hist.append(t_hist)
    L_list_list_log.append(L_list_log)
    delta_s_list_list.append(delta_s_list)
    u_delay_list_list.append(u_delay_list)
    rew_1_list.append(rew_1)
    rew_2_list.append(rew_2)
    rew_3_list.append(rew_3)
    rew_4_list.append(rew_4)
    tf_list_list.append(tk)
    duration_list_list.append(duration_list)

#%% Debug plot

plt.close('all')

cumMax = -1e6
for i in range(len(cum_rew_list)):
    print(i,len(L_list_list_log[i]),cum_rew_list[i])
    if tf_list_list[i] >= (Tf*0.9):
        j = np.argmax([cumMax,cum_rew_list[i]])
        #cumMax = [cumMax,cum_rew_list[i]][j]
        if j >0:
            print('new best')
            ibest = i
            cumMax = cum_rew_list[i]

print('Best results was found at ep {} with cummulative reward = {}'.format(ibest,cumMax))            
#ibest = np.argmax(cum_rew_list)

# ibest = np.argmax(cum_rew_list)

theta_list_best   = theta_w_hist_hist[ibest]
u_delay_list_best = u_delay_list_list[ibest]

#%% Understand variability
#ibest = ibest
plt.figure()
plt.plot(dqn_debug[ibest-1].q.state_dict()['fc3.bias'])
plt.plot(dqn_debug[ibest].q.state_dict()['fc3.bias'])
plt.plot(dqn_debug[ibest+1].q.state_dict()['fc3.bias'])

plt.figure()
plt.plot(dqn_debug[ibest-1].q.state_dict()['fc3.weight'][64,:])
plt.plot(dqn_debug[ibest].q.state_dict()['fc3.weight'][64,:])
plt.plot(dqn_debug[ibest+1].q.state_dict()['fc3.weight'][64,:])


plt.figure()
plt.plot(dqn_debug[ibest-1].q.state_dict()['fc2.bias'])
plt.plot(dqn_debug[ibest].q.state_dict()['fc2.bias'])
plt.plot(dqn_debug[ibest+1].q.state_dict()['fc2.bias'])

plt.figure()
plt.plot(dqn_debug[ibest-1].q.state_dict()['fc2.weight'][64,:])
plt.plot(dqn_debug[ibest].q.state_dict()['fc2.weight'][64,:])
plt.plot(dqn_debug[ibest+1].q.state_dict()['fc2.weight'][64,:])


t_i0,theta_w_i0,u_i0,L_i0,a_0 = ep_replay(dqn_debug[ibest-1])
t_i1,theta_w_i1,u_i1,L_i1,a_1 = ep_replay(dqn_debug[ibest])
t_i2,theta_w_i2,u_i2,L_i2,a_2 = ep_replay(dqn_debug[ibest+1])

t_ref = np.linspace(0,15,100)
plt.figure()
plt.plot(t_i0,L_i0,c='b',label='before best')
plt.plot(t_i1,L_i1,c='r',label='best')
plt.plot(t_i2,L_i2,c='m',label='after best')
plt.plot(t_ref,L_ref_np(np.array(t_ref)),'--k',label='ref')
plt.legend()

plt.figure()
plt.plot(a_0,c='b',label='before best')
plt.plot(a_1,c='r',label='best')
plt.plot(a_2,c='m',label='after best')
plt.legend()


#%% Episode replay function

### Episode replay:
def ep_replay(dqn_agent_test_state): 
    print('Episode replay...')
    L_meas_k = 0
    duration = -10
    steps_since_lc = 0
    t_r, t_r_prev = 0,0
    delta_s, delta_U = 0,0
    delta_s_prev, delta_U_prev =0,0
    obs_ddpg_prev = [0,0,0] # init value doesn't matter
    cum_rew = 0
    theta_w_curr, theta_w_dot, theta_m_curr = 0,0,0
    U_delay      = U_min
    tk = 0
    U_step_ref = U_min
    
    buffer_fan = deque([U_min] * max(2, 1), maxlen=max(2, 1))
    
    u_hist, t_hist, L_list_log = [], [], []
    delta_s_list = []
    theta_w_hist = []
    u_delay_list = []
    error_list = []
    action_idx_list = []
    rew_1,rew_2,rew_3,rew_4 = [],[],[],[]
    
    tk_prev = -100
    
    
    dqn_test = DQNAgent(DQN_OBS_DIM,len(ACTION_TABLE), LR_Q, DQN_GAMMA, DQN_tau, EPSILON_REF)

    dqn_test.q.load_state_dict(dqn_agent_test_state)



    while tk < Tf: # episode duration
        
        #### Shortcut
        if NB_CONTROL_ACTIONS == 1:
            U_step_ref = U_ref 
        
        #### Check timing
        t_r               = jnp.mod(tk, dT_sc)
        nolc_window       = t_r < (dT_sc_j - dT_meas_j)
        enough_time       = (t_r - t_r_prev) >= dT_sc_control_j
        apply_new_control = nolc_window & enough_time
        
        lc_window_ended   = (tk - tk_prev) >= (dT_sc_j*0.9)
        tk_prev = tk
        print(tk)
        #### DDPG on step
        if lc_window_ended:
            
            #print('-------- LC time', tk)
            steps_since_lc = 0  
            
            # Fake measure
            L_meas_k = fast_interp_jax(U_delay, theta_w_curr, U_grid_jax, theta_grid_jax, Lift_table_jax) 
            # Ref
            L_ref_k = L_ref_jax(tk)
            
            # Format measure into obs: error, float(U_mpc), float(theta_w)
            obs_ddpg = make_ddpg_obs(L_meas    = L_meas_k,L_ref_val = L_ref_k, U_mpc     = U_delay,theta_w   = theta_w_curr)
            
            #### State to action
            #action_idx = dqn_agent_test.act(obs_ddpg)
            
            x = torch.tensor(obs_ddpg, dtype=torch.float32)

            with torch.no_grad():
                q_values = dqn_test.q(x)
    
            action_idx = torch.argmax(q_values).item()


            action_idx = np.clip(action_idx, 0, len(ACTION_TABLE)-1)
            
            action_idx_list.append(action_idx)
            
           
            if NB_CONTROL_ACTIONS == 2:
                s_value, duration, U_step_ref = ACTION_TABLE[action_idx]
            else:
                s_value, duration = ACTION_TABLE[action_idx]
    
    
            theta_violation =  theta_w_curr 
    
            error_now = float(L_meas_k - L_ref_k)
            reward = (
                -DQN_W_ERR * error_now ** 2
                -DQN_W_DS * delta_s_prev ** 2
                -DQN_W_DU * delta_U_prev ** 2
                -DQN_W_THETABOUND * theta_violation **2
            )/REW_SCALE
            
            rew_1.append(DQN_W_ERR * error_now ** 2)
            rew_2.append(DQN_W_DS * delta_s_prev ** 2)
            rew_3.append(DQN_W_DU * delta_U_prev ** 2)
            rew_4.append(DQN_W_THETABOUND * theta_violation **2)
                        
            # Abort and add in buffer
            # if (obs_ddpg_prev[-1]>1 or obs_ddpg_prev[-1]<0) and ABORT_IF_OOB:
            #     #reward = reward - 1e6
            
            #     print('alpha oob: exiting')
            #     break
            
            obs_ddpg_prev   = obs_ddpg
            delta_s_prev    = delta_s
            delta_U_prev    = delta_U
            
            t_r_prev = 0
            
            cum_rew += reward
            
            
            # Free dynamics due to Lc measurement in the experiment
            for ii in range(int(dT_sc_j/dt_control)):
                #print(ii)
                #### State update
                state_np   = np.array([theta_w_curr, theta_w_dot, theta_m_curr], dtype=np.float64)
                state_next = np.array(predict_dynamics_jax(jnp.array(state_np), jnp.array(float(0))))
                theta_w_curr, theta_w_dot, theta_m_curr = state_next
            
                # Apply fan delay in real sim loop using Python helper
                U_delay = step_first_order_fan_python(tk, U_step_ref_rev, U_delay, buffer_fan)
                
                tk += dt_control
            
        #print(apply_new_control,nolc_window,enough_time,t_r,t_r_prev)
        # Apply control 
        for ii in range(duration):
            print(ii,duration)
            s = s_value
            u_apply = int(np.clip(np.round(s), -1, 1))   
        
            #### State update
            state_np   = np.array([theta_w_curr, theta_w_dot, theta_m_curr], dtype=np.float64)
            state_next = np.array(predict_dynamics_jax(jnp.array(state_np), jnp.array(float(u_apply))))
            theta_w_curr, theta_w_dot, theta_m_curr = state_next
    
            # Apply fan delay in real sim loop using Python helper
            U_delay = step_first_order_fan_python(tk, U_step_ref, U_delay, buffer_fan)
    
            tk += dt_control
    
            # Log
            theta_w_hist.append(theta_w_curr)
            u_hist.append([u_apply, U_step_ref])
            t_hist.append(tk)
            L_list_log.append(L_meas_k)
        # u_delay_list.append(U_delay)
        # delta_s_list.append(delta_s)
        # error_list.append(error_now)  
    print('Done {}'.format(cum_rew))   
    return t_hist,theta_w_hist,u_hist,L_list_log,action_idx_list


#%% Episode replay test

dqn_test_state = torch.load("./dqn_q.pt")
t_i0,theta_w_i0,u_i0,L_i0,a_0  = ep_replay(dqn_test_state)

t_ref = np.linspace(0,15,100)
plt.figure()
plt.plot(t_ref,L_ref_np(np.array(t_ref)),'--k',label='ref')
plt.plot(t_i0,L_i0,label='best replay')
plt.ylabel('Lift (g)')
plt.xlabel('t (s)')
plt.legend()

plt.figure()
plt.plot(t_i0,np.rad2deg(theta_w_i0))

#%% Q map
import matplotlib.colors as mcolors
#### Test q net
dummy_flag = False
test_flag = True
i_test = ibest
dqn_agent_init = DQNAgent(DQN_OBS_DIM,len(ACTION_TABLE), LR_Q, DQN_GAMMA, DQN_tau, EPSILON_REF)


N = 100
error_test = np.linspace(0,1,N)
Umpc_test  = [0,0.5,1]
alpha_test = np.linspace(0,1,N)

E, A = np.meshgrid(error_test, alpha_test)

Q_list = []

for umpc in Umpc_test:
    Q_map = np.zeros((N, N))
    for i in range(N):
        print(i, end = '\r')
        for j in range(N):
            obs = torch.tensor([[E[i, j], umpc, A[i, j]]], dtype=torch.float32)
            
            with torch.no_grad():
                if dummy_flag:
                    q_values = dqn_agent_init.q(obs)
                if test_flag:
                    q_values = dqn_debug[i_test].q(obs)
                else:
                    q_values    = dqn_agent.q(obs)
                action_idx  = torch.argmax(q_values).item()
                Q_map[i, j] =  action_idx #[-1, 0, 1][action_idx] 
                
    Q_list.append(Q_map)
                


# Define 3 discrete colors (you can change them)
cmap = mcolors.ListedColormap(
    ['black', 'yellow', 'green', 'blue', 'white', 'red', 'purple']
)
# Define boundaries between values
bounds =np.arange(-0.5, 7.5, 1) # [0,1,2,3,4,5,6]
norm = mcolors.BoundaryNorm(bounds, cmap.N)

fig,axs = plt.subplots(1,3,figsize=(6, 5))
for i in range(len(Umpc_test)):
    im = axs[i].pcolormesh(error_test, alpha_test, Q_list[i],
                   cmap=cmap, norm=norm, shading='auto')
    axs[i].set_xlabel('Lift error')
    axs[i].set_title(f'Umpc = {Umpc_test[i]}')

# Only left subplot gets ylabel (cleaner)
axs[0].set_ylabel('Alpha (rad)')

# One shared colorbar
cbar = fig.colorbar(im, ax=axs, ticks=np.arange(7) )
cbar.set_label('Action index')
plt.show()

#%% Debug plot
plt.close('all')
#### Q loss
plt.figure()
plt.plot(loss_cost_list)
plt.ylabel('Q loss')

#### Q and Q target
# for i in range(len(q_list)):
#     q_list[i] = q_list[i].detach().numpy()
#     target_q_list[i] = target_q_list[i].detach().numpy()
plt.figure()
plt.plot(dqn_agent.q_list,'b',label='q')
plt.plot(dqn_agent.target_q_list,'r',label='q target')
plt.ylabel('Q mean')
plt.legend()

#### Reward
i_ep = ibest
plt.figure()
plt.plot(rew_1_list[i_ep],'k',label='rew err')
plt.plot(rew_2_list[i_ep],'r',label='rew delta s')
plt.plot(rew_3_list[i_ep],'b',label='rew delta U')
plt.plot(rew_4_list[i_ep],'m',label='rew th oob')
plt.legend()
plt.ylabel('Rew')

#### Cummulative reward
i_ok_list,cumrew_ok_list = [],[]
for i in range(len(L_list_list_log)):
    if tf_list_list[i] >= 0.9*Tf:
        i_ok_list.append(i)
        cumrew_ok_list.append(cum_rew_list[i])
        
plt.figure()
plt.plot(cum_rew_list,'k')
plt.scatter(ibest,cum_rew_list[ibest],c='r',s=50)
plt.ylabel('Cummulative reward')
plt.xlabel('ep')
plt.tight_layout()


plt.figure()
plt.plot(i_ok_list,cumrew_ok_list,'k')
plt.scatter(ibest,cum_rew_list[ibest],c='r',s=50)
plt.ylabel('Cummulative reward')
plt.xlabel('ep')
plt.tight_layout()



####  L hist
plt.figure()
for i in range(len(L_list_list_log)):
    plt.plot(t_list_hist[i],L_list_list_log[i],label='run {}'.format(i))
plt.ylabel('Measured lift')
plt.legend()

i_run = ibest
plt.figure()
#plt.plot(t_list_hist[0],np.array(u_list_hist[0])[:,0],'--k',label='MPC run')
plt.plot(t_list_hist[i_run],np.array(u_list_hist[i_run])[:,0],label='best run')
plt.ylabel('Motor step input')
plt.xlabel('t (s)')
plt.legend()

t_ref = np.linspace(0,15,100)
plt.figure()
#plt.plot(t_list_hist[0],L_list_list_log[0],label='run 0')
plt.plot(t_ref,L_ref_np(np.array(t_ref)),'--k',label='ref')
plt.plot(t_list_hist[i_run],L_list_list_log[i_run],label='best RL run, ep {}'.format(i_run))
plt.ylabel('Lift (g)')
plt.xlabel('t (s)')
plt.legend()

i_run = ibest
plt.figure()
plt.plot(t_list_hist[i_run],np.array(u_list_hist[i_run])[:, 0])
plt.ylabel('s')
plt.xlabel('t (s)')

plt.figure()
plt.plot(t_list_hist[i_run],duration_list_list[i_run])
plt.ylabel('duration')
plt.xlabel('t (s)')



#### ds
i_run = ibest
plt.figure()
plt.plot(delta_s_list_list[i_run])
plt.ylabel('ds')
plt.xlabel('t (s)')

plt.figure()
plt.plot(rew_1_list[ibest],label='rew lift error')
plt.plot(rew_2_list[ibest],label='rew delta s')
plt.plot(rew_3_list[ibest],label='rew delta U')
plt.plot(rew_4_list[ibest],label='rew theta')
plt.legend()



#### u step comp
fig, axs = plt.subplots(2, 1, figsize=(10, 4), sharey=True)

i_run = 0
axs[0].plot(t_list_hist[i_run], np.array(u_list_hist[i_run])[:, 0],'k')
axs[0].set_ylabel('Motor step input')
axs[0].set_title('RL run {}'.format(i_run))

i_run = ibest
axs[1].plot(t_list_hist[i_run], np.array(u_list_hist[i_run])[:, 0], 'k')
axs[1].set_title('RL run {}'.format(i_run))


#### Alpha w comp

fig, ax = plt.subplots(figsize=(10,10))
i0, i1 = 0, ibest
ax.plot(t_list_hist[i0], np.rad2deg(theta_w_hist_hist[i0]), 'k', label=f'run {i0}')
ax.plot(t_list_hist[i1], np.rad2deg(theta_w_hist_hist[i1]), 'r', label=f'run {i1} (best)')
ax.set(ylabel='alpha (deg)', xlabel='t (s)', title='RL runs comparison')
ax.legend()
plt.show()

fig, ax = plt.subplots(figsize=(10,10))
i0, i1 = 0, ibest
ax.plot(t_list_hist[i0], u_delay_list_list[i0], 'k', label=f'run {i0}')
ax.plot(t_list_hist[i1], u_delay_list_list[i1], 'r', label=f'run {i1} (best)')
ax.set(ylabel='U delay (%)', xlabel='t (s)', title='RL runs comparison')
ax.legend()
plt.show()

# fig, axs = plt.subplots(2, 1, figsize=(10, 4), sharey=True)

# i_run = 0
# axs[0].plot(t_list_hist[i_run], np.rad2deg(theta_w_hist_hist[i_run]),'k')
# axs[0].set_ylabel('alpha w')
# axs[0].set_title('RL run {}'.format(i_run))

# i_run = np.argmax(cum_rew_list)
# axs[1].plot(t_list_hist[i_run], np.rad2deg(theta_w_hist_hist[i_run]), 'k')
# axs[1].set_title('RL run {}'.format(i_run))

#### Lift comp
# fig, axs = plt.subplots(2, 1, figsize=(10, 4), sharey=True)

# i_run = 0
# axs[0].plot(t_list_hist[i_run],L_list_list_log[i_run],'b')
# axs[0].plot(t_list_hist[0],L_ref_np(np.array(t_list_hist[0])),'--k',label='ref')
# axs[0].set_ylabel('lift')
# axs[0].set_title('RL run {}'.format(i_run))

# i_run = np.argmax(cum_rew_list)
# axs[1].plot(t_list_hist[i_run],L_list_list_log[i_run],'k')
# axs[1].plot(t_list_hist[0],L_ref_np(np.array(t_list_hist[0])),'--k',label='ref')
# axs[1].set_title('RL run {}'.format(i_run))


itest  = ibest
i_run_0, i_run_1, i_run_2 = itest, itest+1, itest-1
plt.figure()
plt.plot(t_list_hist[i_run_0],np.array(np.rad2deg(theta_w_hist_hist[i_run_0])),label='run {}'.format(i_run_0))
plt.plot(t_list_hist[i_run_1],np.array(np.rad2deg(theta_w_hist_hist[i_run_1])),label='run {}'.format(i_run_1))
plt.plot(t_list_hist[i_run_2],np.array(np.rad2deg(theta_w_hist_hist[i_run_2])),label='run {}'.format(i_run_2))
plt.ylabel('Angle (deg)')
plt.xlabel('t (s)')
plt.legend()


plt.figure()
plt.plot(t_list_hist[i_run_0],np.array((u_delay_list_list[i_run_0])),label='run {}'.format(i_run_0))
plt.plot(t_list_hist[i_run_1],np.array((u_delay_list_list[i_run_1])),label='run {}'.format(i_run_1))
plt.plot(t_list_hist[i_run_2],np.array((u_delay_list_list[i_run_2])),label='run {}'.format(i_run_2))
plt.ylabel('Udelay')
plt.xlabel('t (s)')
plt.legend()






mean_diff_u = []
for i in range(1,len(u_list_hist)-2):
    mean_diff_u.append(np.mean(np.array(u_list_hist[i])[:,0] - np.array(u_list_hist[i-1])[:,0]))
plt.figure()
plt.plot(mean_diff_u)




# if DDPG_ON and DDPG_SAVE_WEIGHTS:
#     ddpg_agent.save(DDPG_WEIGHTS_PATH)
#     print(f"Saved DDPG weights to {DDPG_WEIGHTS_PATH}")

#%% Plot
# =========================
t_hist = np.array(t_hist)
theta_w_hist = np.array(theta_w_hist)
theta_m_hist = np.array(theta_m_hist)
u_hist = np.array(u_hist)
L_list_log = np.array(L_list_log)

plt.close('all')

plt.figure(figsize=(10, 8))

plt.subplot(4, 1, 1)
plt.plot(t_hist, L_ref_np(t_hist), label='L_ref')
plt.plot(t_hist, L_list_log, label='L_meas')
plt.ylabel('Lift (g)')
plt.legend()
plt.grid(True)

plt.subplot(4, 1, 2)
plt.plot(t_hist, L_ref_np(t_hist) - L_list_log)
plt.ylabel('Tracking error (g)')
plt.grid(True)

plt.subplot(4, 1, 3)
plt.step(t_hist, u_hist[:, 0], where='post')
plt.ylabel('u')
plt.xlabel('Time (s)')
plt.grid(True)

plt.subplot(4, 1, 4)
plt.plot(t_hist, u_hist[:, 1])
plt.ylabel('U')
plt.xlabel('Time [s]')
plt.grid(True)

plt.tight_layout()
plt.show()


plt.figure()
plt.plot(t_hist, np.rad2deg(theta_w_hist))
plt.ylabel('alpha_w (deg)')
plt.xlabel('t (s)')

plt.figure()
plt.plot(t_hist, u_hist[:, 1], label='ref')
plt.plot(t_hist, u_delay_list, label='delay')
plt.xlabel('t (s)')
plt.ylabel('duty (%)')
plt.legend()

#%% Optional timing / experiment code kept from original
# ============================================================
# You can keep the rest of your experimental comparison section below if needed.
# I left it out of the hot-path rewrite because it does not affect MPC speed.

if DDPG_ON and len(ddpg_deltaU_history) > 0:
    plt.figure(figsize=(10, 7))
    plt.subplot(3, 1, 1)
    plt.plot(t_hist[:len(ddpg_deltaU_history)], ddpg_deltaU_history)
    plt.ylabel('DDPG delta_U [%]')
    plt.grid(True)
    plt.subplot(3, 1, 2)
    plt.plot(t_hist[:len(ddpg_reward_history)], ddpg_reward_history)
    plt.ylabel('DDPG reward')
    plt.grid(True)
    plt.subplot(3, 1, 3)
    plt.plot(ddpg_actor_loss_history, label='actor')
    plt.plot(ddpg_critic_loss_history, label='critic')
    plt.ylabel('loss')
    plt.xlabel('training step')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
