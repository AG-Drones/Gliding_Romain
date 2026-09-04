# -*- coding: utf-8 -*-
"""
Created on Mon Jun  8 16:39:47 2026

@author: poletti

Lift tracking on the rig: RL controls pitch; prescribed fan duty supplies
disturbances. Set NB_CONTROL_ACTIONS = 2 to restore joint pitch/fan control.
This script does not run an MPC solver.
"""

import serial
import time
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

from collections import deque
from concurrent.futures import ThreadPoolExecutor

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

from MPC.reference_lift import L_ref_np, L_ref_jax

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
folder_weight           = './Post processing/weight_output/CALIBRATION_{}/'.format(calibration_number)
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
folder_weight += basis_type + '/'

ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
scaler     = joblib.load(folder_weight + "x_scaler.joblib")

ridge_dict = {'model':ridge_model, 'scaler':scaler,'basis_type': basis_type}

u_min, u_max = -1, 1
U_min, U_max = 40,50


#%% DQN
DQN_ON           = True
DQN_TRAIN        = True
DQN_LOAD_WEIGHTS = False
DQN_SAVE_WEIGHTS = True
DQN_WEIGHTS_PATH = "ddpg_residual_fan_actor_critic.pt"

DQN_OBS_DIM = 4
DQN_ACT_DIM = 1

DQN_GAMMA = 0.99 # reward discount factor
DQN_TAU = 0.005
DQN_BATCH_SIZE = 64 # one ep ~ 70 lift sample
DQN_BUFFER_SIZE = 1000


#### Reward weights
DDPG_W_ERR = 1.0
DDPG_W_DS = 0.05 # 5
DDPG_W_DU = 0.05# 0.5
DDPG_W_THETABOUND = 3 #50000 #1000
DDPG_W_ACTIONDIFF = 0

# Not used
EPSILON_REF = 0  #.4

#### number of q updates per episode
n_train_per_ep = 150

#### Learning rate
LR_Q = 1e-4

# 1e-4 w/ntrainperep70, and rwscale =  5000, and DDPG_W_THETABOUND = 10k. Doesn't work
# Same with rwscale = 1k,work +/-, at least once
# 1e-3 w/ntrainperep20, and rwscale =  1000, and DDPG_W_THETABOUND = 10k. Doesn't work

#### Controlled actuators (choose before creating/loading the agent)
# 1: pitch only; fan duty follows the prescribed disturbance below.
# 2: pitch and fan duty; restore the original joint action table.
# Changing this setting changes the Q-network output size: retrain the agent.
NB_CONTROL_ACTIONS = 1
if NB_CONTROL_ACTIONS not in (1, 2):
    raise ValueError("NB_CONTROL_ACTIONS must be 1 (pitch) or 2 (pitch + fan)")

# Repeatable fan disturbances, independent of the RL action, in pitch-only mode.
# Entries are (episode time in seconds, offset in PWM percentage points).
# Default: 40 -> 45 -> 40 -> 50 -> 40%. Use ((0.0, 0.0),) for constant flow.
U_ref = 40
FAN_DISTURBANCE_PROFILE = (
    (0.0, 0.0),
    (3.0, 5.0),
    (6.0, 0.0),
    (9.0, 10.0),
    (12.0, 0.0),
)


OBS_MIN = np.array([
    -70,
    U_min,
    np.deg2rad(-15.0),
    np.deg2rad(-50.0),
])
OBS_MAX = np.array([
    70.0,
    U_max,
    np.deg2rad(15.0),
    np.deg2rad(50.0),
])
OBS_THETA_INDEX = 2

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
    FAN_ACTIONS = list(range(U_min, U_max, 2))  # Original levels: 40, 42, ..., 48

    ACTION_TABLE = [
        (step, duration, fan_pwm)
        for step, duration in ACTION_TABLE
        for fan_pwm in FAN_ACTIONS
    ]


def prescribed_fan_duty(episode_time):
    """Bounded fan command; independent of both policy and exploration."""
    offset = 0.0
    for start_time, disturbance in FAN_DISTURBANCE_PROFILE:
        if episode_time < start_time:
            break
        offset = disturbance
    return int(np.clip(np.rint(U_ref + offset), U_min, U_max))


def decode_action(action_idx, current_fan_duty):
    """Always return (direction, pulse count, fan duty), in either mode."""
    if NB_CONTROL_ACTIONS == 2:
        return ACTION_TABLE[action_idx]
    direction, pulse_count = ACTION_TABLE[action_idx]
    return direction, pulse_count, current_fan_duty


def action_change_costs(delta_direction, delta_fan):
    """Symmetric penalties; imposed fan disturbances are never agent effort."""
    pitch_cost = DDPG_W_DS * (delta_direction / 2.0) ** 2
    fan_cost = (
        DDPG_W_DU * (delta_fan / (U_max - U_min)) ** 2
        if NB_CONTROL_ACTIONS == 2 else 0.0
    )
    return pitch_cost, fan_cost


def unscale_obs(obs_sc,obs_min,obs_max):
    return obs_sc* (obs_max - obs_min) + obs_min

def scale_obs(obs,obs_min,obs_max):
    return (obs - obs_min) / (obs_max - obs_min)

def make_dqn_obs(L_meas, L_ref_val, fan_duty, theta_w, theta_w_dot):
    """Lift error, applied fan PWM (not measured airspeed), pitch and pitch rate."""
    error = float(L_meas - L_ref_val)
    obs = np.array([
        error, float(fan_duty), float(theta_w), float(theta_w_dot),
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
    
        self.fc1 = nn.Linear(obs_dim, 64)
        self.fc2 = nn.Linear(64,64)
        self.fc3 = nn.Linear(64, len(ACTION_TABLE))
    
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
    
            target = rew + DQN_GAMMA * (1.0 - done) * next_q_max
    
        loss = F.mse_loss(q_selected, target)
        
        q_list.append(torch.mean(q_selected).detach().item())
        target_q_list.append(torch.mean(target).detach().item())
    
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
times_per_sample = 5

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
END_EXPLORATIONONLY_INIT = 3
END_EXPLORATION          = 15
DQN_START_TRAINING_AFTER = END_EXPLORATIONONLY_INIT # 1 ep = 30

# Stop episode if control actions go oob
ABORT_IF_OOB = True

theta_w_max = np.deg2rad(15)
print_every = 10000

U_step_ref = U_ref

# init
best_R = -1e6

##### Reward scaling
#REW_SCALE = 5000
scale_rew_error = 40 # approximated maximum lift error

#### Stop if lift measured outside these bounds
Lmin, Lmax = -100, 250

#### Number of times each test must be repeated
nmean = 1 


theta_soft = np.deg2rad(12.0)
theta_max = np.deg2rad(15.0)

def read_one(hx):
	"""Return the raw samples from one load cell."""
	return hx.get_raw_data(times=times_per_sample)


def mean_common_prefix(runs):
	"""Average repeated-run logs over their shared number of samples."""
	valid_runs = [np.asarray(run, dtype=float) for run in runs if len(run) > 0]
	if not valid_runs:
		return np.array([], dtype=float)
	common_length = min(run.shape[0] for run in valid_runs)
	return np.mean(
		np.stack([run[:common_length] for run in valid_runs], axis=0),
		axis=0,
	)


lc_pool = None
try:

	stop_flag = False
	
	#### LC
	print("Init LC ...")
	hx_list = setup_and_reset_balance(channel=channel,gain=gain)
	lc_pool = ThreadPoolExecutor(max_workers=len(hx_list))

	# Raw load-cell outlier filtering, matching the MPC acquisition path.
	remove_outlier_raw = True
	remove_outlier_RT = True
	alpha_lift = 1.0
	threshold_outlier = np.full(NLC, 1.8, dtype=float)
	threshold_outlier[3] = 50.0
	n_look_before_outlier = 10
	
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
	f_sc = 4
	decision_period = 1.0 / f_sc
	
	
	dt_control = 0.002
	ind_lift = 0
	
	LOAD_AGENT = False

	#### Load agent
	if LOAD_AGENT:
	    print('---------//// Loading agent //////////----------')
	    dqn_agent.q.load_state_dict(torch.load(folder_controlActions + folder_agent + "dqn_q.pt", map_location=DEVICE))
	    dqn_agent.q_target.load_state_dict(torch.load(folder_controlActions + folder_agent + "dqn_q_target.pt", map_location=DEVICE))

	
	index_replay=0
	
	X_test_mat = np.empty((0, NLC))
	X_test_mat_no_outlier = np.empty((0, NLC))

	for i in range(n_ep):
		action_replay = [] # saved action from ep to be replayed
		episode_aborted = False
		angle_runs, L_runs, time_runs = [], [], []
		rew_1_runs, rew_2_runs, rew_3_runs, rew_4_runs = [], [], [], []
		cum_rew_tmp = []
		
		for ii in range(nmean): # each episode is done repeated nmean-1 times
			# Each rerun is a separate physical trajectory. Its transitions are
			# stored individually in replay; these lists are averaged only for logs.
			angle_list, L_list, t_list = [], [], []
			angle_list_control, u_list_control, t_list_control = [], [], []
			rew_1, rew_2, rew_3, rew_4 = [], [], [], []
			
			# ~ print(action_replay)
			# ~ print(index_replay)
			
			anle_meas_test = .0
			if stop_flag:
				print('Exiting the loops')
				break
				
			n = 1
			itest = 0
			print('  ======\n||Ep {}/{}, repetition {}||\n  =======\n'.format(i,n_ep,ii))
			tcurr_bounded = 0
			tcurr_prev = 0
			
			#### Bookeeping
			indexTest_list = []
			applied_step, applied_duty, applied_time = [], [], []

			L_filtered = 0.0
			filter_initialized = False
			previous_theta_w = None
			previous_theta_time = None
			theta_w_dot_filtered = 0.0
			alpha_theta_dot = 0.3
			
			# ~ setDelayMotor_arduino(ser_encoder, 10000)
			# ~ angle_0 = controlActions[0,0]
			# ~ gotoPitchAngle_arduino(ser_encoder, angle_0)
			# ~ setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)
			
			# ~ duty_0 = controlActions[0,1]
			# ~ set_allfans_noSleep(ser_fan, duty_0)
			
			print('Init to the default value of the control actions')
			
			U_step_ref = prescribed_fan_duty(0.0) if NB_CONTROL_ACTIONS == 1 else duty_min
			set_allfans_noSleep(ser_fan, U_step_ref)
			curr_vel = U_step_ref
			
			
			setDelayMotor_arduino(ser_encoder, 10000)
			gotoPitchAngle_arduino(ser_encoder, zeroPitch)
			setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)
			
			
			# Take some rest
			nsec = 2
			print('Sleep for {} s'.format(nsec))
			time.sleep(nsec);
			
			##### Reset time
			tcurr = 0
			next_measurement_time = 0.0


			U_delay_next,theta_w_next = 0,0
			t_r_prev = 0

			dqn_step  = 0 # start saving in the buffer when dqn_step>1
			delta_s, delta_s_prev   = 0,0
			delta_U, delta_U_prev   = 0,0
			reward,reward_prev    = 0,0
			error_now = 0
			cum_rew   = 0
			obs_ddpg_prev = np.zeros(DQN_OBS_DIM, dtype=np.float32) # init value doesn't matter
			delta_s_prev = 0
			duration = -10
			steps_since_lc = 0
			action_idx_prev = 0
			L_meas_k = 0
			U_step_ref_prev, s_value_prev = U_step_ref, 0
			
			duty_prev = U_step_ref


			U_delay = U_min

			# init fan buffer
			#buffer_fan = deque([U_min] * max(2, 1), maxlen=max(2, 1))

			# bookeeping init
			u_hist, t_hist, L_list_log = [], [], []
			delta_s_list = []
			theta_w_hist = []
			u_delay_list = []
			error_list = []

			print('Initial angle',substract_zeroPitch(get_positionDegree(ser_encoder),zeroPitch))

			index_replay = 0 # to replay ep

			step_count_sanity_check = 0 # only used for print purposes, contain the number steps sent to the motor
			tcurr_prev_test = 0
			
			#### Loop inside the ep
			kk, kk_control = 0,0	
			
			dummy_lift = L_ref_jax(0) # dummy evaluation, allows the first true evaluation to go much faster for unknown reasons (yet :))
			t0 = time.perf_counter()
			while (tcurr < t_f or (ii > 0 and index_replay < len(action_replay))) and not stop_flag:

				# Measure current time
				tcurr = time.perf_counter() - t0

				# Fan forcing is prescribed in pitch-only mode and cannot be
				# changed by the selected/replayed action. Hold it during LC reads.
				if NB_CONTROL_ACTIONS == 1:
					U_step_ref = prescribed_fan_duty(tcurr)
					if U_step_ref != duty_prev:
						set_allfans_fast(ser_fan, U_step_ref)
						duty_prev = U_step_ref
						curr_vel = U_step_ref
				
				# ~ if (tcurr - tcurr_prev_test)>0.05:
					# ~ tcurr_prev_test = tcurr
					# ~ print('--',tcurr)
					
				#### MEASURE AND SAVE DATA IN BUFFER
				if tcurr >= next_measurement_time:
					# Advance the fixed start-to-start deadline before entering the
					# blocking load-cell acquisition window.
					next_measurement_time += decision_period
					print(tcurr, steps_since_lc, duration)
					steps_since_lc = 0  
					
					
					
					# MEASURE
					#print('--start',time.perf_counter() - t0)
					t_tmp = time.perf_counter()
					# Each HX711 is read by its own worker. executor.map preserves
					# channel order; column_stack preserves every raw sample.
					results = list(lc_pool.map(read_one, hx_list))
					X_test = np.column_stack(results)
					X_test_mat = np.vstack((X_test_mat, X_test))
					print('LC {}'.format(time.perf_counter()-t_tmp))

					# Read the encoder immediately after the load-cell window. Motor
					# commands remain frozen while the blocking acquisition is active.
					theta_measurement_time = time.perf_counter()
					theta_w_curr = np.deg2rad(
						substract_zeroPitch(
							get_positionDegree(ser_encoder), zeroPitch
						)
					)
					if previous_theta_time is None:
						theta_w_dot = 0.0
					else:
						theta_dt = theta_measurement_time - previous_theta_time
						if theta_dt > 0.0:
							theta_w_dot_raw = (
								theta_w_curr - previous_theta_w
							) / theta_dt
							theta_w_dot_filtered += alpha_theta_dot * (
								theta_w_dot_raw - theta_w_dot_filtered
							)
						theta_w_dot = theta_w_dot_filtered
					previous_theta_w = theta_w_curr
					previous_theta_time = theta_measurement_time
					tcurr = theta_measurement_time - t0

					if remove_outlier_raw:
						if X_test_mat_no_outlier.shape[0] > 0:
							n_history = min(
								n_look_before_outlier,
								X_test_mat_no_outlier.shape[0],
							)
							X_ref = X_test_mat_no_outlier[-n_history:, :]
						else:
							X_ref = X_test.copy()

						X_med = np.median(X_ref, axis=0)
						X_lower = np.minimum(
							X_med * threshold_outlier,
							X_med / threshold_outlier,
						)
						X_upper = np.maximum(
							X_med * threshold_outlier,
							X_med / threshold_outlier,
						)

						# Channel 3 changes sign, so use symmetric limits around zero.
						channel_index = 3
						typical_abs = max(
							np.median(np.abs(X_ref[:, channel_index])),
							np.finfo(float).eps,
						)
						half_width = (
							typical_abs * threshold_outlier[channel_index] / 2.0
						)
						X_lower[channel_index] = -half_width
						X_upper[channel_index] = half_width

						valid = (
							(X_test >= X_lower[None, :])
							& (X_test <= X_upper[None, :])
						)
						for channel_index in range(NLC):
							channel_valid = valid[:, channel_index]
							replacement = (
								np.median(X_test[channel_valid, channel_index])
								if np.any(channel_valid)
								else X_med[channel_index]
							)
							X_test[~channel_valid, channel_index] = replacement

					X_test_mat_no_outlier = np.vstack(
						(X_test_mat_no_outlier, X_test)
					)
					#X_test_mat = np.vstack((X_test_mat,X_test))

					LD_i = rawToForce(
						np.atleast_2d(X_test).T,
						ridge_model,
						basis_type=basis_type,
						scaler=scaler,
					)
					
					L_meas_k = LD_i[ind_lift] - L_interp_noFlow(np.rad2deg(theta_w_curr))
					if remove_outlier_RT:
						L_meas_k = float(np.median(L_meas_k))
					else:
						L_meas_k = float(np.mean(L_meas_k))
					
					if not filter_initialized:
						L_filtered = L_meas_k
						filter_initialized = True
					else:
						L_filtered += alpha_lift * (L_meas_k - L_filtered)
					L_meas_k = L_filtered
					
					#print('--After lc',time.perf_counter() - t0)
					# ~ print(X_test)
					# ~ print(L_meas_k)
					
					# REF
					L_ref_k = L_ref_jax(tcurr)
					#print(L_meas_k-L_ref_k,theta_w_dot)
					#print('--afterJax',time.perf_counter() - t0)
					
					# Observe the fan command actually applied during acquisition.
					obs_ddpg = make_dqn_obs(
						L_meas=L_meas_k,
						L_ref_val=L_ref_k,
						fan_duty=U_step_ref,
						theta_w=theta_w_curr,
						theta_w_dot=theta_w_dot,
					)
					
					if ii ==0: # first it of ep: using policy
						action_idx = dqn_agent.act(obs_ddpg)
						##### Exploration/Exploitation
						# ~ if i ==0:
							# ~ print('exploitation')
						if (i % EXPLOITATION_EVERY == 0) or (i< END_EXPLORATIONONLY_INIT):
							# Perturbation strategy
							#action_idx += int(np.round(np.random.uniform(-2, 2)))
							# No bias strategy
							theta_pred =100
							action_idx = np.random.randint(len(ACTION_TABLE))
							
								
							# ~ while np.abs(theta_pred) > np.rad2deg(theta_w_max):
								# ~ action_idx = np.random.randint(len(ACTION_TABLE))
								# ~ if NB_CONTROL_ACTIONS == 2:
									# ~ s_value, duration, U_step_ref = ACTION_TABLE[action_idx]
								# ~ else:
									# ~ s_value, duration = ACTION_TABLE[action_idx]
								# ~ theta_pred = np.rad2deg(theta_w_curr) + duration*s_value*TOLERANCE_MOTOR
								# ~ if np.abs(theta_pred) > np.rad2deg(theta_w_max):
									# ~ print('theta_pred {}'.format(theta_pred))
							
							#print(i,'exploration',action_idx)
						# ~ elif i % EXPLOITATION_EVERY == 0 and i>=END_EXPLORATION:
							# ~ action_idx += int(np.round(np.random.uniform(-int(len(ACTION_TABLE))/4, int(len(ACTION_TABLE))/4)))
						else: 
							print(i,'exploitation',action_idx)
						
						if i >= END_EXPLORATION:
						     EXPLOITATION_EVERY = 10
						
						action_idx = np.clip(action_idx, 0, len(ACTION_TABLE)-1)
						action_replay.append(action_idx)
						#print(action_idx,tcurr,substract_zeroPitch(get_positionDegree(ser_encoder),zeroPitch))
					else: # replay first it of ep
						if index_replay>(len(action_replay)-1):
							print('Reached the end of the replay action vector')
							break
						action_idx = action_replay[index_replay]
						#print(action_idx,tcurr,substract_zeroPitch(get_positionDegree(ser_encoder),zeroPitch))
						index_replay += 1
				       # print(action_idx, obs_ddpg)
					#print('--afterActionSelection',time.perf_counter() - t0)
					
					s_value, duration, U_step_ref = decode_action(action_idx, U_step_ref)
					    
					
					kk += 1 # print counter
				

					theta_violation =  theta_w_curr 
					boundary_cost = (np.maximum(0.0, np.abs(theta_w_curr) - theta_soft)/ (theta_max - theta_soft)) ** 2

					error_now = float(L_meas_k - L_ref_k)
					pitch_change_cost, fan_change_cost = action_change_costs(
						delta_s_prev, delta_U_prev
					)
					reward = (
					    -DDPG_W_ERR * (error_now/scale_rew_error) ** 2
					    -pitch_change_cost
					    -fan_change_cost
					    -DDPG_W_THETABOUND * boundary_cost
					)
					#				    -DDPG_W_ACTIONDIFF * (action_idx -action_idx_prev)**2
					
					rew_1.append(DDPG_W_ERR * (error_now/scale_rew_error) ** 2)
					rew_2.append(pitch_change_cost)
					rew_3.append(fan_change_cost)
					rew_4.append(DDPG_W_THETABOUND * boundary_cost)
					#rew_4.append(DDPG_W_ACTIONDIFF * (action_idx -action_idx_prev)**2)	
					
					# ~ print('L_ref = {}, L_meas = {}'.format(L_ref_k,L_meas_k))
					# ~ print('rew:',rew_1[-1],rew_2[-1],rew_3[-1])
					
					angle_list.append(np.rad2deg(theta_w_curr))
					t_list.append(tcurr) # encoder timestamp immediately after LC measurement
					L_list.append(L_meas_k)

					# Abort and add in buffer
					if (obs_ddpg[OBS_THETA_INDEX]>1 or obs_ddpg[OBS_THETA_INDEX]<0) and ABORT_IF_OOB:
						episode_aborted = True
						
						#avoid saving outlier
						if dqn_step > 0 and L_meas_k<Lmax and L_meas_k>Lmin:
							dqn_replay.add(
							    obs_ddpg_prev,
							    np.array([action_idx_prev]),
							    np.array([reward]),
							    obs_ddpg,
							    np.array([1])
							)
					
						print('alpha oob: exiting with L={}'.format(L_meas_k))
						cum_rew += reward
						break

					# Add in buffer
					if dqn_step>0 and (L_meas_k<Lmax and L_meas_k>Lmin):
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
					# Charge the new action's change at its NEXT observation,
					# where its lift response is stored in the same transition.
					delta_s_prev    = s_value - s_value_prev
					delta_U_prev    = U_step_ref - U_step_ref_prev if NB_CONTROL_ACTIONS == 2 else 0.0
					s_value_prev    = s_value
					U_step_ref_prev = U_step_ref
					action_idx_prev = action_idx
					
					reward_prev = reward
					tcurr_prev = 0

					# If acquisition or inference ever exceeds one decision period,
					# skip expired deadlines instead of taking measurements back-to-back.
					tcurr = time.perf_counter() - t0
					# ~ if tcurr >= next_measurement_time:
						# ~ missed_deadlines = int(
							# ~ (tcurr - next_measurement_time) // decision_period
						# ~ ) + 1
						# ~ next_measurement_time += (
							# ~ missed_deadlines * decision_period
						# ~ )
						# ~ print(
							# ~ 'WARNING: skipped {} load-cell deadline(s)'.format(
								# ~ missed_deadlines
							# ~ )
						# ~ )
					#print('--end',time.perf_counter() - t0)



				##### Control time
				#if (tcurr-tcurr_prev) >= dt_control:
				# ~ if steps_since_lc < duration:
					# ~ s = s_value
					# ~ steps_since_lc += 1
					# ~ #print(steps_since_lc, duration,time.perf_counter() - t0)
					# ~ step_count_sanity_check += 1 
				# ~ else:
					# ~ s = 0
					
				s=s_value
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
				# ~ if step != 0:
					# ~ moveOneStep_arduino(ser_encoder, step)
				
				### Change the fan rotation speed
				if duty != duty_prev:
					set_allfans_fast(ser_fan, duty)
					curr_vel = duty
				duty_prev = duty
				
				for _ in range(duration):
					steps_since_lc += 1
					moveOneStepWait_arduino(ser_encoder, step)
				duration = 0 # reset
                
				anle_meas_test = get_positionDegree(ser_encoder)
				#print(tcurr, substract_zeroPitch(anle_meas_test,zeroPitch))
				

				# Log
				angle_list_control.append(substract_zeroPitch(anle_meas_test,zeroPitch))
				u_list_control.append([u_apply, U_step_ref])
				t_list_control.append(tcurr)
				
				kk_control += 1 


				##### Safety
				if np.abs(substract_zeroPitch(anle_meas_test,zeroPitch)) > 19 or U_step_ref>50:
					episode_aborted = True
					print('STOPPING',U_step_ref,anle_meas_test)
					break; 
					#stop_flag = True 
				
				#### Update time
				tcurr = time.perf_counter() - t0
				
				
			
			cum_rew_tmp.append(cum_rew)
			angle_runs.append(angle_list)
			L_runs.append(L_list)
			time_runs.append(t_list)
			rew_1_runs.append(rew_1)
			rew_2_runs.append(rew_2)
			rew_3_runs.append(rew_3)
			rew_4_runs.append(rew_4)
			print('LEN',len(angle_list))
			print(kk)
			print('LEN control',len(angle_list_control))
			print(kk_control)
			print('Final angle',substract_zeroPitch(get_positionDegree(ser_encoder),zeroPitch))
			print('Number of steps sent to the motor',step_count_sanity_check)
			
			if ii==0:
				angle_list_list_control.append(angle_list_control)
				u_list_list_control.append(u_list_control)
				t_list_list_control.append(t_list_control)
			
		# Bookeeping
		# Every lift measurement
		
		# To double check if the angles are the same btween the different repetitions
		# ~ angle_list_test = np.array(angle_list).reshape(nmean,int(len(angle_list)/nmean))
		# ~ t_list_test     =  np.array(t_list).reshape(nmean,int(len(t_list)/nmean))
		# ~ plt.figure()
		# ~ plt.plot(t_list_test[0,:],angle_list_test[0,:],label='run 1')
		# ~ plt.plot(t_list_test[1,:],angle_list_test[1,:],label='run 2')
		# ~ plt.plot(t_list_test[2,:],angle_list_test[2,:],label='run 3')
		# ~ plt.legend()
		# ~ plt.show()
		
		# Average only the common prefix for evaluation. Runs may legitimately
		# differ in length after a safety stop or a missed deadline.
		angle_list = mean_common_prefix(angle_runs)
		t_list = mean_common_prefix(time_runs)
		L_list = mean_common_prefix(L_runs)
		angle_list_list.append(angle_list)
		t_list_list.append(t_list)
		L_list_list.append(L_list)
		

		
		
		rew_1 = mean_common_prefix(rew_1_runs)
		rew_2 = mean_common_prefix(rew_2_runs)
		rew_3 = mean_common_prefix(rew_3_runs)
		rew_4 = mean_common_prefix(rew_4_runs)
		
		rew_1_list.append(rew_1)
		rew_2_list.append(rew_2)
		rew_3_list.append(rew_3)
		rew_4_list.append(rew_4)
		
		# ~ angle_list_control   =  np.mean(np.array(angle_list_control).reshape(nmean,int(len(angle_list_control)/nmean)),axis=0)
		# ~ u_list_list_control  =  np.mean(np.array(u_list_control).reshape(nmean,int(len(u_list_control)/nmean)),axis=0)
		# ~ t_list_list_control  =  np.mean(np.array(t_list_control).reshape(nmean,int(len(t_list_control)/nmean)),axis=0)
		

		
		cum_rew_list.append(np.mean(cum_rew_tmp))


		##### Q-training3
		if ii == (nmean-1):
			if DQN_TRAIN and i > DQN_START_TRAINING_AFTER and dqn_replay.size >= DQN_BATCH_SIZE:
				for i_train in range(n_train_per_ep):
					loss_cost_list.append(dqn_agent.train_step(dqn_replay))
				print('Q net loss', loss_cost_list[-1])
		print('Cummulative reward', cum_rew)

		dqn_debug.append(copy.deepcopy(dqn_agent))

		if DQN_SAVE_WEIGHTS and cum_rew > best_R and not episode_aborted:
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
	if lc_pool is not None:
		lc_pool.shutdown(wait=True)
	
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
	
	#### Load cell
	fig, axs = plt.subplots(4, 2, figsize=(6, 10), constrained_layout=True)
	axs = axs.flatten()
	for i in range(8):
		axs[i].plot(X_test_mat.T[i, :], 'o-k',label='raw data')
		axs[i].plot(X_test_mat_no_outlier.T[i, :], 'o-b',label='raw data w/o outlier')
		axs[i].set_title(f"{hx_labels[i]}")
		axs[i].set_ylabel("Raw LC signal")
		axs[i].set_xlabel("Sample number")
		axs[i].grid(True)
		axs[i].legend()
      
      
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
