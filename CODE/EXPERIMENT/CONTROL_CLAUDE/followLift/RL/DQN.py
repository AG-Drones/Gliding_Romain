# -*- coding: utf-8 -*-
"""
Created on Mon Jun  8 16:39:47 2026

@author: poletti
"""

import serial
import time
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


from ENCODER.encoder import *
from STEP_MOTOR.motor import *
from LOAD_CELLS.calibration import *
from FAN_ARRAY.fan import *

from FUNCTIONS.functionBank import *
from MPC.UTILS.utils import *

##### COM SETTING
# ENCODER
PORT = "/dev/ttyUSB0"
ser_encoder = serial.Serial(PORT, 115200, timeout=1)
# FAN
PORT = "/dev/ttyUSB1"
ser_fan = serial.Serial(PORT, 115200, timeout=1)

##### CALIBRATION NUMBER
calibration_number = 37


#### FOLDER
folder_out              = './data_control/dqn/'
folder_regression_model = './LOAD_CELLS/REGRESSION_MODEL/CALIBRATION_4/'
folder_polar            = './DIOGENIS/polar_{}/'.format(calibration_number)
folder_weight           = './Post processing/weight_output/CALIBRATION_{}/'.format(calibration_number) + 'lc_reduced/'
fodler_zeroEncoder      = './ZERO_ENCODER/'
folder_controlActions   = './CONTROL_ACTIONS/'
folder_agent            = './saved_RL_agent/'

#### Name
testName                = 'RL' #'uUMPC_test_fanDelay'
#polarCoeffsName        =  'polar_40_pitch'
polarCoeffsName         =  'coeffs_U_alpha10'
controlActionName       = 'new_nodeadZone'


#### Basis type
basis_type = 'lc_reduced'

#### Load ridge model 
print('Reading calibration models')
ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
ridge_model_mom = joblib.load(folder_weight + "ridge_model_mom.joblib")


scaler     = joblib.load(folder_weight + "x_scaler.joblib")
scaler_mom = joblib.load(folder_weight  + "x_scaler_mom.joblib")

ridge_dict = {'model':ridge_model, 'scaler':scaler,'basis_type': basis_type}

u_min, u_max = -1, 1
U_min, U_max = 30,50

#%% Reference lift
# =========================
f_ref = 0.3

t_step_0 = 5.0
t_step_1 = 10.0

t_steps = [t_step_0, t_step_1]

L_step_0 = 40.0 #20: MPC trained
L_step_1 = 90.0 #70: MPC trained

L_sin_off = 60.0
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

#%% DQN
DQN_ON           = True
DQN_TRAIN        = True
DQN_LOAD_WEIGHTS = False
DQN_SAVE_WEIGHTS = True
DQN_WEIGHTS_PATH = "ddpg_residual_fan_actor_critic.pt"

DQN_OBS_DIM = 3
DQN_ACT_DIM = 1

DQN_GAMMA = 0.99 # reward discount factor
DQN_TAU = 0.005
DQN_BATCH_SIZE = 64 # one ep ~ 70 lift sample
DQN_BUFFER_SIZE = 700


#### Reward weights
DDPG_W_ERR = 1.0
DDPG_W_DS = 0# 5
DDPG_W_DU = 0# 0.5
DDPG_W_THETABOUND = 10000 #5000
DDPG_W_ACTIONDIFF = 0

# Not used
EPSILON_REF = 0  #.4

#### number of q updates per episode
n_train_per_ep = 70

#### Learning rate
LR_Q = 1e-4

# 1e-4 w/ntrainperep70, and rwscale =  5000, and DDPG_W_THETABOUND = 10k. Doesn't work
# Same with rwscale = 1k,work +/-, at least once
# 1e-3 w/ntrainperep20, and rwscale =  1000, and DDPG_W_THETABOUND = 10k. Doesn't work

#### NB of CONTROL ACTIONS
NB_CONTROL_ACTIONS = 2


OBS_MIN   = np.array([0.0, 30.0, np.deg2rad(-15)])
OBS_MAX = np.array([100.0, 50.0, np.deg2rad(15)])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

target_q_list = []
q_list = []

#### Action Table
ACTION_TABLE = [
    (-1, 10),
    (-1, 7),
    (-1, 5),
    (0, 0),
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

class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity):
        self.capacity = int(capacity)
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.capacity, 1), dtype=np.int64)
        self.rew = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)

    def add(self, obs, act, rew, next_obs, done):
        self.obs[self.ptr] = obs
        self.act[self.ptr] = act
        self.rew[self.ptr] = rew
        self.next_obs[self.ptr] = next_obs
        self.done[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=DEVICE),
            torch.as_tensor(self.act[idx], device=DEVICE),
            torch.as_tensor(self.rew[idx], device=DEVICE),
            torch.as_tensor(self.next_obs[idx], device=DEVICE),
            torch.as_tensor(self.done[idx], device=DEVICE),
        )

#### step
class QNetwork(nn.Module):
    # def __init__(self, obs_dim):
    #     super().__init__()
    #     self.net = nn.Sequential(
    #         nn.Linear(obs_dim, 128), nn.ReLU(),
    #         nn.Linear(128, 128), nn.ReLU(),
    #         nn.Linear(128, 3)  # Q-values for [-1,0,1]
    #     )
    
    def __init__(self, obs_dim):
        super().__init__()
    
        self.fc1 = nn.Linear(obs_dim, 128)
        self.fc2 = nn.Linear(128,128)
        self.fc3 = nn.Linear(128, len(ACTION_TABLE))
    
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

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
    

def soft_update(target, source, tau):
    with torch.no_grad():
        for p_targ, p in zip(target.parameters(), source.parameters()):
            p_targ.data.mul_(1.0 - tau)
            p_targ.data.add_(tau * p.data)

class DQNAgent:
    def __init__(self):
        self.q = QNetwork(DQN_OBS_DIM).to(DEVICE)
        self.q_target = QNetwork(DQN_OBS_DIM).to(DEVICE)
        self.q_target.load_state_dict(self.q.state_dict())

        self.opt = torch.optim.Adam(self.q.parameters(), lr=LR_Q)

        self.epsilon =  np.copy(EPSILON_REF)  # exploration

    def act(self, obs):
        if np.random.rand() < self.epsilon:
            return np.random.randint(len(ACTION_TABLE))
    
        obs_t = torch.as_tensor(obs[None, :], dtype=torch.float32, device=DEVICE)
    
        with torch.no_grad():
            q_values = self.q(obs_t)
    
        return torch.argmax(q_values).item()


    def train_step(self, replay):
        obs, act, rew, next_obs, done = replay.sample(DQN_BATCH_SIZE)
    
        # act is now already an index: shape (batch, 1)
        act_idx = act.long()
        
        q_values = self.q(obs)
        q_selected = q_values.gather(1, act_idx)
    
        with torch.no_grad():
            next_q = self.q_target(next_obs)
            next_q_max = next_q.max(dim=1, keepdim=True)[0]
    
            target = rew + DQN_GAMMA  * next_q_max # * (1 - done)
    
        loss = F.mse_loss(q_selected, target)
        
        q_list.append(torch.mean(q_selected).detach().numpy())
        target_q_list.append(torch.mean(target).detach().numpy())
    
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
    
        # soft target update
        tau = 0.005
        for p, p_targ in zip(self.q.parameters(), self.q_target.parameters()):
            p_targ.data.mul_(1.0 - tau)
            p_targ.data.add_(tau * p.data)
                    
        return float(loss.item())



# if DQN_LOAD_WEIGHTS and os.path.exists(DQN_WEIGHTS_PATH):
#     ddpg_agent.load(DQN_WEIGHTS_PATH)
#     print(f"Loaded DQN weights from {DQN_WEIGHTS_PATH}")


#%%

# Read zero from encoder
nameZero      = 'zeroEncoder.npy'
zeroPitch     = np.load(fodler_zeroEncoder + nameZero,allow_pickle=True)

nRepeat_Wind = 2
removeOulier = True # True to remove outlier from data

duty_cycle_list = [0,30,40,50] #  duty cycle of the fan
duty_cycle_list_noZero = duty_cycle_list[1:]

pitch_list, X_pitch_flow, Y_pitch_flow, L_interp_noFlow, D_interp_noFlow = loadPolarData(duty_cycle_list,nRepeat_Wind,ridge_dict,
                                                                                                             removeOulier = removeOulier,folder_polar=folder_polar)   


#### MOTOR SETTING
DELAY_MOTOR = 1000 # us
RESOLUTION = 1600
TOL_ANGLE  = 360/RESOLUTION
NTOL 	   = 1
sleepMethod = 'elapse'
TOLERANCE_MOTOR = NTOL*TOL_ANGLE

print('==================\n Motor delay is {} \n=================='.format(DELAY_MOTOR))

#### LC SETTING
NLC     = 8
channel = 'A'
gain    =  128
# sampling rate
samples_per_weight= 1 
times_per_sample = 2

#### FAN SETTING
curr_vel = 0 # duty cycle
duty_min = 30

#### Bookeeping
angleList = []
t_list,t_list_tmp = [],[]
dt_LC, dt_Step, dt_Fan = [],[],[]

#### Timing
# Waiting time after one control task
t_wait = 1
# Measurement time
t_meas = 10




#### Bookeeping
angleList = []
t_list,t_list_tmp = [],[]
indexTest_list = []

theta_w_hist_hist, theta_w_dot_hist, theta_m_hist = [], [], []
rew_history, cost_alpha_history, cost_U_history = [], [], []
u_delay_list = []
ddpg_deltaU_history, ddpg_reward_history = [], []
ddpg_actor_loss_history, ddpg_critic_loss_history = [], []
loss_cost_list = []
cum_rew_list   = []
delta_s_list_list = []

u_list_hist,t_list_hist = [], []
u_delay_list_list = []
error_list_list = []


rew_1_list = []
rew_2_list = []
rew_3_list = []

dqn_debug = []
    
    
#### Init DQN and Buffer
dqn_agent = DQNAgent()
dqn_replay = ReplayBuffer(DQN_OBS_DIM, DQN_ACT_DIM, DQN_BUFFER_SIZE)


t_r_prev_sim = 0.0
n_ep         = 60       # number of episodes
t_f          = 15        # episode duration (s)
t_curr       = 0
U_delay      = U_min
init_U_cmd   = U_delay

#### Exploration - Exploitation
EXPLOITATION_EVERY       = 2
END_EXPLORATIONONLY_INIT = 5
END_EXPLORATION          = 15
DQN_START_TRAINING_AFTER = 1 # 1 ep = 30

# Stop episode if control actions go oob
ABORT_IF_OOB = True

theta_w_max = np.deg2rad(15)
print_every = 10000

U_ref = 40
U_step_ref = 30

# init
best_R = -1e6

##### Reward scaling
REW_SCALE = 1000

#### Stop if lift measured outside these bounds
Lmin, Lmax = -100, 200


try:

	stop_flag = False
	
	#### LC
	print("Init LC ...")
	hx_list = setup_and_reset_balance(channel=channel,gain=gain)
	
	# Test
	angle_mes = get_positionDegree(ser_encoder)
	angle_mes = get_positionDegree(ser_encoder)
	
	
	# ~ #Tolerance motor
	print("Setting the pitch angle tolerance for the motor")
	setToleranceMotor_arduino(ser_encoder, TOLERANCE_MOTOR)
	
	# ~ #Delay motor
	print("Setting the delay between motor pulses")
	setDelayMotor_arduino(ser_encoder, 10000)
	
	# Go to 0
	print('We are at {} deg'.format(get_positionDegree(ser_encoder)))
	print('Going to zero deg',zeroPitch)
	time.sleep(1)
	gotoPitchAngle_arduino(ser_encoder, zeroPitch) # this also reset the zero position to 0
	print('We are now at {} deg'.format(get_positionDegree(ser_encoder)-zeroPitch))
	#print('--',newZero) 
	time.sleep(1)
	
	setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)

	
	#### Switching on the fans
	set_allfans(ser_fan,30,sleepTime=0.1)
	print('Fans are on')
	
	# Take some rest
	nsec = 2
	print('Sleep for {} s'.format(nsec))
	time.sleep(nsec)
	
    
	angle_list_list         = []
	t_list_list             = []
	L_list_list             = []
	angle_list_list_control = []
	u_list_list_control     = []
	t_list_list_control     = []  
	
	rew_1_list = []
	rew_2_list = []
	rew_3_list = []
	rew_4_list = []
	
	#### Sampling rates
	t_meas_approx = 0.1
	f_sc  = 5
	dT_sc = 1/f_sc - t_meas_approx
	
	
	dt_control = 0.01
	ind_lift = 0
	
	LOAD_AGENT = False
	


	#### Load agent
	if LOAD_AGENT:
	    print('---------//// Loading agent //////////----------')
	    dqn_agent.q.load_state_dict(torch.load(folder_controlActions + folder_agent + "dqn_q.pt", map_location=DEVICE))
	    dqn_agent.q_target.load_state_dict(torch.load(folder_controlActions + folder_agent + "dqn_q_target.pt", map_location=DEVICE))

	
	
	for i in range(n_ep):
		anle_meas_test = .0
		if stop_flag:
			print('Exiting the loops')
			break
			
		n = 1
		itest = 0
		print('  ======\n||Ep {}/{}||\n  =======\n'.format(i,n_ep))
		tcurr_bounded = 0
		tcurr_prev = 0
		
		#### Bookeeping
		angleList = []
		t_list    = []
		indexTest_list = []
		applied_step, applied_duty, applied_time = [], [], []
		X_test_mat = np.zeros((8,))
		
		# ~ setDelayMotor_arduino(ser_encoder, 10000)
		# ~ angle_0 = controlActions[0,0]
		# ~ gotoPitchAngle_arduino(ser_encoder, angle_0)
		# ~ setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)
		
		# ~ duty_0 = controlActions[0,1]
		# ~ set_allfans_noSleep(ser_fan, duty_0)
		
		print('Init to the default value of the control actions')
		
		set_allfans_noSleep(ser_fan, duty_min) 
		
		
		setDelayMotor_arduino(ser_encoder, 10000)
		gotoPitchAngle_arduino(ser_encoder, zeroPitch)
		setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)
		
		
		# Take some rest
		nsec = 2
		print('Sleep for {} s'.format(nsec))
		time.sleep(nsec);
		
		##### Reset time
		tcurr = 0
		t_meas_0 = -18000


		U_delay_next,theta_w_next = 0,0
		t_r_prev = 0

		dqn_step  = 0 # start saving in the buffer when dqn_step>1
		delta_s, delta_s_prev   = 0,0
		delta_U, delta_U_prev   = 0,0
		reward,reward_prev    = 0,0
		error_now = 0
		cum_rew   = 0
		obs_ddpg_prev = [0,0,0] # init value doesn't matter
		delta_s_prev = 0
		duration = -10
		steps_since_lc = 0
		action_idx_prev = 0
		L_meas_k = 0
		U_step_ref_prev,s_value_prev = 0,0
		
		duty_prev = -18000


		U_delay = U_min

		# init fan buffer
		#buffer_fan = deque([U_min] * max(2, 1), maxlen=max(2, 1))

		# bookeeping init
		u_hist, t_hist, L_list_log = [], [], []
		delta_s_list = []
		theta_w_hist = []
		u_delay_list = []
		error_list = []

		rew_1 = []
		rew_2 = []
		rew_3 = []
		rew_4 = []
		
		angle_list = []
		t_list = []
		L_list = []
		
		angle_list_control = []
		u_list_control = []
		t_list_control = []

		t0 = time.perf_counter()
		
		#### Loop inside the ep
		while tcurr  < t_f and not stop_flag: #tcurr_bounded < max_time:

		#### Trick to make it work w/ only alpha as control variable
			if NB_CONTROL_ACTIONS == 1:
				U_step_ref = U_ref 

			# Measure current time
			tcurr = time.perf_counter() - t0
			t_r   = tcurr % (dT_sc+t_meas_approx)


			#### MEASURE AND SAVE DATA IN BUFFER
			noMeasure_time = (tcurr - t_meas_0) < 0.2	
			if t_r > dT_sc and not noMeasure_time:
				steps_since_lc = 0  
				
				#### Current pitch angle
				theta_w_curr = np.deg2rad(substract_zeroPitch(get_positionDegree(ser_encoder),zeroPitch))
				
				# MEASURE
				X_test = np.zeros(NLC)
				t_meas_0 = time.perf_counter() - t0
				for j in range(NLC):
					X_test[j] = read_raw_average(hx_list[j], samples=samples_per_weight,times_per_sample=times_per_sample)	
				#X_test_mat = np.vstack((X_test_mat,X_test))
				
				LD_i = rawToForce(np.atleast_2d(X_test).T, ridge_model,scaler=scaler, basis_type=basis_type)
				
				L_meas_k = LD_i[ind_lift] - L_interp_noFlow(np.rad2deg(theta_w_curr))
				L_meas_k = L_meas_k[0]
				
				# ~ print(X_test)
				# ~ print(L_meas_k)
				
				# REF
				L_ref_k = L_ref_jax(tcurr)
				
				# Format measure into obs: error, float(U_mpc), float(theta_w)
				obs_ddpg = make_ddpg_obs(L_meas    = L_meas_k,L_ref_val = L_ref_k, U_mpc     = U_step_ref,theta_w   = theta_w_curr)
				
				action_idx = dqn_agent.act(obs_ddpg)
				
				##### Exploration/Exploitation
				# ~ if i ==0:
					# ~ print('exploitation')
				if (i % EXPLOITATION_EVERY == 0 and i<= END_EXPLORATION) or (i< END_EXPLORATIONONLY_INIT):
					# Perturbation strategy
					#action_idx += int(np.round(np.random.uniform(-2, 2)))
					# No bias strategy
					theta_pred =100
					while np.abs(theta_pred) > np.rad2deg(theta_w_max):
						action_idx = np.random.randint(len(ACTION_TABLE))
						if NB_CONTROL_ACTIONS == 2:
							s_value, duration, U_step_ref = ACTION_TABLE[action_idx]
						else:
							s_value, duration = ACTION_TABLE[action_idx]
						theta_pred = np.rad2deg(theta_w_curr) + duration*s_value*TOLERANCE_MOTOR
						if np.abs(theta_pred) > np.rad2deg(theta_w_max):
							print('theta_pred {}'.format(theta_pred))
					
					#print(i,'exploration',action_idx)
				elif i % EXPLOITATION_EVERY == 0 and i>=END_EXPLORATION:
					action_idx += int(np.round(np.random.uniform(-int(len(ACTION_TABLE))/4, int(len(ACTION_TABLE))/4)))
				else: 
					print(i,'exploitation',action_idx)
				
				if i >= 15:
				     EXPLOITATION_EVERY = 10
				
				action_idx = np.clip(action_idx, 0, len(ACTION_TABLE)-1)
			       # print(action_idx, obs_ddpg)
			       
				if NB_CONTROL_ACTIONS == 2:
				    s_value, duration, U_step_ref = ACTION_TABLE[action_idx]
				else:
				    s_value, duration = ACTION_TABLE[action_idx]


				theta_violation =  theta_w_curr 

				error_now = float(L_meas_k - L_ref_k)
				reward = (
				    -DDPG_W_ERR * error_now ** 2
				    -DDPG_W_DS * delta_s_prev ** 2
				    -DDPG_W_DU * delta_U_prev ** 2
				    -DDPG_W_THETABOUND * theta_violation **2
				)/REW_SCALE
				#				    -DDPG_W_ACTIONDIFF * (action_idx -action_idx_prev)**2
				
				rew_1.append(DDPG_W_ERR * error_now ** 2)
				rew_2.append(DDPG_W_DS * delta_s_prev ** 2)
				rew_3.append(DDPG_W_DU * delta_U_prev ** 2)
				rew_4.append(DDPG_W_THETABOUND * theta_violation **2)
				#rew_4.append(DDPG_W_ACTIONDIFF * (action_idx -action_idx_prev)**2)	
				
				# ~ print('L_ref = {}, L_meas = {}'.format(L_ref_k,L_meas_k))
				# ~ print('rew:',rew_1[-1],rew_2[-1],rew_3[-1])
				
				# Abort and add in buffer
				if (obs_ddpg_prev[-1]>1 or obs_ddpg_prev[-1]<0) and ABORT_IF_OOB:
					
					#avoid saving outlier
					if L_meas_k<Lmax and L_meas_k>Lmin:
						dqn_replay.add(
						    obs_ddpg_prev,
						    np.array([action_idx_prev]),
						    np.array([reward]),
						    obs_ddpg,
						    np.array([1])
						)
				
					print('alpha oob: exiting with L={}'.format(L_meas_k))
					break

				# Add in buffer
				if dqn_step>0 and (L_meas_k<Lmax and L_meas_k>Lmin):
				    s_value_prev, duration_prev, U_step_ref_prev = ACTION_TABLE[action_idx_prev]
				    delta_U = U_step_ref - U_step_ref_prev
				    delta_s = s_value - s_value_prev
				    dqn_replay.add(
					obs_ddpg_prev,
					np.array([action_idx_prev]),
					np.array([reward]),
					obs_ddpg,
					np.array([0.0])
				    )
				    
				if  L_meas_k>Lmax or L_meas_k<Lmin:
					print('Lift outlier detected (L={}): not saved in replay buffer'.format(L_meas_k))
					print('Adding last rew in cumrew to compensate')
					cum_rew += reward_prev
				else:
					cum_rew += reward
				
				dqn_step       += 1
				obs_ddpg_prev   = obs_ddpg
				delta_s_prev    = delta_s
				delta_U_prev    = delta_U
				action_idx_prev = action_idx
				
				
				reward_prev = reward
				
				angle_list.append(np.rad2deg(theta_w_curr))
				t_list.append(tcurr) # saving time just before LC measurement
				L_list.append(L_meas_k)


			##### Control time
			if (tcurr-tcurr_prev) >= dt_control:
			
				if steps_since_lc < duration:
				    s = s_value
				    steps_since_lc += 1
				else:
				    s = 0
				    
				    
				u_apply = int(np.clip(np.round(s), -1, 1))
				
				#print(u_apply, duration, steps_since_lc)
				

				### Select action 
				step = -u_apply
				duty =  U_step_ref
				
				applied_step.append(step)
				applied_duty.append(duty)
				applied_time.append(tcurr)
				
				### Reset previous time
				tcurr_prev = tcurr


				#### Change the wing position
				if step != 0:
					moveOneStep_arduino(ser_encoder, step)
				
				anle_meas_test = get_positionDegree(ser_encoder)
				#print(tcurr, substract_zeroPitch(anle_meas_test,zeroPitch))
				
				### Change the fan rotation speed
				if duty != duty_prev:
					t_tmp = time.perf_counter()
					set_allfans_fast(ser_fan, duty)
					dt_Fan.append(time.perf_counter()-t_tmp)
				duty_prev = duty
				# Log
				angle_list_control.append(substract_zeroPitch(anle_meas_test,zeroPitch))
				u_list_control.append([u_apply, U_step_ref])
				t_list_control.append(tcurr)


			##### Safety
			if np.abs(substract_zeroPitch(anle_meas_test,zeroPitch)) > 17 or U_step_ref>50:
				print('STOPPING',U_step_ref,anle_meas_test)
				break; 
				#stop_flag = True 
			
			#### Update time
			tcurr = time.perf_counter() - t0
		# Bookeeping
		angle_list_list.append(angle_list)
		t_list_list.append(t_list)
		L_list_list.append(L_list)
		angle_list_list_control.append(angle_list_control)
		u_list_list_control.append(u_list_control)
		t_list_list_control.append(t_list_control)
		cum_rew_list.append(cum_rew)
		rew_1_list.append(rew_1)
		rew_2_list.append(rew_2)
		rew_3_list.append(rew_3)
		rew_4_list.append(rew_4)

		##### Q-training
		if i > DQN_START_TRAINING_AFTER:
			for i_train in range(n_train_per_ep):
				loss_cost_list.append(dqn_agent.train_step(dqn_replay))
			print('Q net loss', loss_cost_list[-1])
		print('Cummulative reward', cum_rew)

		dqn_debug.append(copy.deepcopy(dqn_agent))

		if cum_rew > best_R and not (obs_ddpg_prev[-1]>1 or obs_ddpg_prev[-1]<0):
			print(' ----- \n Best reward \n -----')
			best_R  = cum_rew
			torch.save(dqn_agent.q.state_dict(), "dqn_q.pt")
			torch.save(dqn_agent.q_target.state_dict(), "dqn_q_target.pt")


except KeyboardInterrupt:
	print('Switching off smoothly the fans')	
	stop_smoothfan(ser_fan, curr_vel)
	print("Interrupted by user (Ctrl+C). Saving what we have...")

except Exception as e:
	print('Switching off smoothly the fans')	
	stop_smoothfan(ser_fan, curr_vel)
	print(f"Exception occurred: {e}. Saving what we have...")
	raise  # optional: re-raise so you still see the traceback


finally:
	
	#### Fans
	print('Making sure the fans are off ...')	
	stop_smoothfan(ser_fan,curr_vel)
	stop_fan(ser_fan)
	
	
	#### To allow sacing inhomogeneous list
	angle_list_list = np.array(angle_list_list,dtype=object)
	angle_list_list_control = np.array(angle_list_list_control,dtype=object)
	t_list_list = np.array(t_list_list,dtype=object)
	t_list_list_control = np.array(t_list_list_control,dtype=object)
	L_list_list = np.array(L_list_list,dtype=object)
	u_list_list_control = np.array(u_list_list_control,dtype=object)
	dqn_debug = np.array(dqn_debug,dtype=object)
	rew_1_list = np.array(rew_1_list,dtype=object)
	rew_2_list = np.array(rew_2_list,dtype=object)
	rew_3_list = np.array(rew_3_list,dtype=object)
	rew_4_list = np.array(rew_4_list,dtype=object)
	
	#### Saving
	np.save(folder_out+'aLC_{}.npy'.format(testName),angle_list_list)
	np.save(folder_out+'acontrol_{}.npy'.format(testName),angle_list_list_control)
	np.save(folder_out+'tLC_{}.npy'.format(testName),t_list_list)
	np.save(folder_out+'tcontrol_{}.npy'.format(testName),t_list_list_control)
	np.save(folder_out+'LLC_{}.npy'.format(testName),L_list_list)
	np.save(folder_out+'ucontrol_{}.npy'.format(testName),u_list_list_control)
	np.save(folder_out+'cumrew_{}.npy'.format(testName),cum_rew_list)
	np.save(folder_out+'q_{}.npy'.format(testName),q_list)
	np.save(folder_out+'targetq_{}.npy'.format(testName),target_q_list)
	np.save(folder_out+'loss_cost_{}.npy'.format(testName),loss_cost_list)
	np.save(folder_out+'dqncontrol_{}.npy'.format(testName),dqn_debug)
	np.save(folder_out+'rew1_{}.npy'.format(testName),rew_1_list)
	np.save(folder_out+'rew2_{}.npy'.format(testName),rew_2_list)
	np.save(folder_out+'rew3_{}.npy'.format(testName),rew_3_list)
	np.save(folder_out+'rew4_{}.npy'.format(testName),rew_4_list)



	### Ploting
	plt.figure('Cummulative rew vs ep');
	plt.plot(cum_rew_list)
	plt.ylabel('Cum rew')
	plt.xlabel('ep')
	plt.show()

	#### Q and Q target
	plt.figure()
	plt.plot(q_list,'b',label='q')
	plt.plot(target_q_list,'r',label='q target')
	plt.ylabel('Q mean')
	plt.legend()

	cumMax = -1e6
	for i in range(len(cum_rew_list)):
		print(i,len(L_list_list[i]),cum_rew_list[i])
		if len(L_list_list[i]) > 20:
			j = np.argmax([cumMax,cum_rew_list[i]])
		#cumMax = [cumMax,cum_rew_list[i]][j]
			if j >0:
				print('new best')
				ibest = i
				cumMax = cum_rew_list[i]

	print('Best results was found at ep {} with cummulative reward = {}'.format(ibest,cumMax))  

	i_run = ibest

	plt.figure()
	plt.plot(t_list_list_control[i_run],np.array(u_list_list_control[i_run])[:,0],label='best run')
	plt.ylabel('Motor step input')
	plt.xlabel('t (s)')
	plt.legend()

	plt.figure()
	plt.plot(t_list_list_control[i_run],np.array(angle_list_list_control[i_run]),label='best run')
	plt.ylabel('Motor step input')
	plt.xlabel('t (s)')
	plt.legend()

	plt.figure()
	plt.plot(t_list_list_control[i_run],np.array(u_list_list_control[i_run])[:,1],label='best run')
	plt.ylabel('Fan PWM (%)')
	plt.xlabel('t (s)')
	plt.legend()

	t_ref = np.linspace(0,15,100)
	plt.figure()
	plt.plot(t_ref,L_ref_np(np.array(t_ref)),'--k',label='ref')
	plt.plot(t_list_list[i_run],L_list_list[i_run],label='best RL run')
	plt.ylabel('Lift (g)')
	plt.xlabel('t (s)')
	plt.legend()

	plt.figure()
	plt.plot(t_list_list_control[i_run],np.array(u_list_list_control[i_run])[:,1],label='best run')
	plt.ylabel('Fan PWM (%)')
	plt.xlabel('t (s)')
	plt.legend()


	print('Ended')
	GPIO.cleanup()
