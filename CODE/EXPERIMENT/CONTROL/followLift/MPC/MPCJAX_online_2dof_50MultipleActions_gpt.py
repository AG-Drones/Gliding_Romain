import os
import sys
import time
from collections import deque
from dataclasses import replace

import joblib
import matplotlib.pyplot as plt
import numpy as np
import serial
from scipy.interpolate import interp1d
from pathlib import Path

import jax
import jax.numpy as jnp

from functools import partial

from jaxopt import LBFGS, LBFGSB, ScipyMinimize, ProjectedGradient

from reference_lift import L_ref_np, L_ref_jax
from UTILS.utils import *

CODE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE_DIR))
print(CODE_DIR)
from TOOLBOX.ENCODER.encoder import *
from TOOLBOX.LOAD_CELLS.calibration import *
from TOOLBOX.FAN_ARRAY.fan import *
from TOOLBOX.FUNCTIONS.functionBank import *
from TOOLBOX.UTILS.utils import (
    av_mat,
    rawToForce,
    plotPolarsData,
    computeCoeffPolar,
    removeOutlierFilter,
    loadPolarData,
)

test_name                = 'MPC_CL_filter_stateAv_vel2' #'uUMPC_test_fanDelay'
cal_nb = 37
basis_type = 'lc_reduced'

# Path shortcuts
HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[2]

from models.fan import step_first_order_fan_python


action_dir = jnp.array([-1,-1,-1,-1,-1,-1,-1,0,1,1,1,1,1,1,1])
action_n   = jnp.array([20,15,10,7,5,2,1,0,1,2,5,7,10,15,20])

zero_ind_table = 3


jax.config.update("jax_enable_x64", False)
#jax.config.update("jax_disable_jit", True)


#%% Config
from config import HardwareConfig, MpcConfig, PathConfig, compute_bounds_mpc,compute_bounds_1D_mpc_CL

# Include Serial port, LC and stepper motor
times_per_sample = 5
hardware_config   = HardwareConfig(encoder_port="/dev/ttyUSB0",fan_port="/dev/ttyUSB1", times_per_sample = times_per_sample)

ser_encoder = serial.Serial(hardware_config.encoder_port, 115200, timeout=1)
ser_fan = serial.Serial(hardware_config.fan_port, 115200, timeout=1)

print(type(ser_encoder))

delta_theta = np.deg2rad(360/hardware_config.motor_resolution)
delta_theta_j = jnp.array(delta_theta)
tolerance_motor = hardware_config.motor_tolerance_steps*delta_theta
delay_motor = hardware_config.motor_delay_us


nlc = hardware_config.load_cell_count


# Include everything needed related to MPC sim
save_var      = True
horizon_time  = 1.5 # fan time constant is approximately 1.6--1.9 s
safety_margin = 60
tf            = 15
max_iter      = 60  # mpc solver
dT_sc_control = 0.2 # estimated control period (to be adapted based on the MPC and LC settings)
nrepeat       = 15  # number of time MPC exp is repeated
fan_min = 50
w_smooth_duty = 50
w_U = 100
w_alpha = 0
w_smooth_step = 0

sleep_after_control = False

umin = -np.max(action_n)
umax = np.max(action_n)
mpc_config  = MpcConfig(final_time = tf, dT_sc_control=dT_sc_control, max_iter = max_iter, repetitions=nrepeat,
fan_min=fan_min,w_smooth_duty=w_smooth_duty,w_U=w_U,w_alpha=w_alpha,w_smooth_step=w_smooth_step, motor_min = umin, motor_max = umax)
mpc_config = compute_bounds_1D_mpc_CL(horizon_time,mpc_config)

# Build horizons from integer counts. With a 1.5 s horizon and a 0.2 s
# control interval, ceil(1.5/0.2)=8 actions are required (the final action is
# active for the last 0.1 s). The previous floor operation produced 7 actions.
control_stride = int(round(mpc_config.dT_sc_control / mpc_config.model_dt))
if control_stride < 1:
    raise ValueError("dT_sc_control must be at least one model_dt")
if not np.isclose(control_stride * mpc_config.model_dt, mpc_config.dT_sc_control):
    raise ValueError("dT_sc_control must be an integer multiple of model_dt")

ncontrol_horizon = int(round(horizon_time / mpc_config.model_dt))
ncontrol_tick_horizon = int(np.ceil(ncontrol_horizon / control_stride))
mpc_config = replace(
    mpc_config,
    ncontrol_horizon=ncontrol_horizon,
    ncontrol_tick_horizon=ncontrol_tick_horizon,
    lower_bounds=jnp.full((ncontrol_tick_horizon,), umin),
    upper_bounds=jnp.full((ncontrol_tick_horizon,), umax),
)
print('Closed loop computation of time bound vector')
lu_bounds_j = jnp.array([mpc_config.lower_bounds, mpc_config.upper_bounds])


dt   = mpc_config.model_dt
dt_j = jnp.array(dt)
U_min = mpc_config.fan_min

q_solver = mpc_config.q_solver_name

ncontrol_tick_horizon = mpc_config.ncontrol_tick_horizon
ncontrol_horizon = mpc_config.ncontrol_horizon
print('============= \n T_f = {}, T_h = {} \n Estimated control every {} s \n ntick_control = {}, ntick = {} \n ============= '.format(tf,horizon_time,dT_sc_control,ncontrol_tick_horizon,ncontrol_horizon))

# Include the different paths
CALIBRATION_NUM_w = cal_nb
CALIBRATION_NUM_p = cal_nb
folder_out = str(HERE / 'output'  / time.strftime('%Y%m%d_%H%M%S'))
path_config = SimpleNamespace(
    folder_polar=str(CODE_ROOT /  'CALIBRATION/data/polar/' / f'polar_{CALIBRATION_NUM_p}') + '/',
    folder_weight=str(CODE_ROOT / 'CALIBRATION/data' / 'weight_output' / f'CALIBRATION_{CALIBRATION_NUM_w}') + '/',
    zero_encoder=str(CODE_ROOT / 'TOOLBOX/ZERO_ENCODER'))
folder_polar  = path_config.folder_polar
folder_weight = path_config.folder_weight  + basis_type + '/'


from models.parameters import DynamicsParams, FanParams, PolarData

# Coarsely identified from step responses
zeta_opt = 0.029
wn_opt = 109.44
b1_opt = -5.12
dynamics_config       = DynamicsParams.from_identification(zeta=zeta_opt, wn=wn_opt, b1=b1_opt, delta_theta = delta_theta_j, dt = dt_j)
print('-----',dynamics_config)
# Coarsely identified from step responses
duty_fan_step     = [10,20]
tau_fan_duty_step = [1.6,1.9]
tau_poly_coeff    = np.polyfit(duty_fan_step, tau_fan_duty_step, deg=1)
tau_poly_coeff_j  = jnp.array(tau_poly_coeff)
fan_config        = FanParams(tau_poly_coeff = tau_poly_coeff_j, tau_interp=interp1d(
                                    duty_fan_step,
                                    tau_fan_duty_step,
                                    kind="linear",
                                    fill_value="extrapolate",
                                ),fan_min  = jnp.array(mpc_config.fan_min),fan_max  = jnp.array(mpc_config.fan_max))

# Polar
#duty_cycle_list = [0, 30, 32.5, 35,37.5, 40,42.5, 45, 47.5, 50]
duty_cycle_list = [0, 30, 35, 40, 45, 50]
#duty_cycle_list = [0, 30, 40, 50]
duty_cycle_list_noZero = np.array(duty_cycle_list[1:])

nrepeat_wind         = 2
remove_outlier_polar = True



print(f'\n =========== \n Using {basis_type} \n=========== \n')

ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
scaler          = joblib.load(folder_weight + "x_scaler.joblib")
#ridge_model_mom = joblib.load(folder_weight + "ridge_model_mom.joblib")
# scaler_mom = joblib.load(folder_weight + "x_scaler_mom.joblib")

ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}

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

polar_config          = PolarData(U_grid = U_grid_jax, theta_grid = theta_grid_jax, lift_table = Lift_table_jax)

########### MPC lib ############################

def unpack_step_action(motor_cmd):
    direction = action_dir[motor_cmd]
    npulses   = action_n[motor_cmd]
    return direction, npulses

def cost_aero_jax(L, L_ref_val, alpha, U):
    c1 = (L - L_ref_val) ** 2
    c2 = mpc_config.w_alpha * alpha ** 2

    return c1 + c2 
    
def fast_interp_jax(U, theta):
    """
    Bilinear interpolation on regular grid with clipping.
    """
    U_grid     = polar_config.U_grid
    theta_grid = polar_config.theta_grid
    values     = polar_config.lift_table
    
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


def predict_dynamics(
    state,
    motor_step
):
    theta_w, theta_w_dot, theta_m = state
    dt = mpc_config.model_dt
    
    # motor_step is limited to [-1, 1]: one physical motor action per dt.
    theta_m_next = theta_m + motor_step * delta_theta_j
    theta_m_dot = (theta_m_next - theta_m) / dt

    theta_w_ddot = (
        -dynamics_config.a1 * theta_w_dot
        - dynamics_config.a0 * theta_w
        + dynamics_config.b1 * theta_m_dot
        + dynamics_config.b0 * theta_m_next
    )

    # Every call advances exactly one model interval.
    theta_w_dot_next = theta_w_dot + theta_w_ddot * dt
    theta_w_next = theta_w + theta_w_dot_next * dt

    return jnp.array(
        [theta_w_next, theta_w_dot_next, theta_m_next]
    )



    
def tau_fan_jax(U):
    # a_, b_, c_ = tau_poly_coeff_j
    # return a_ * U * U + b_ * U + c_
    b_, c_ = fan_config.tau_poly_coeff
    return  b_ * U + c_

def update_fan_delay_jax(t_now, U_cmd, U_delay_prev, fan_buffer):
    """
    fan_buffer: shape (n_delay,) containing oldest->newest delayed commands
    """
   
    n_delay = fan_config.n_delay
    U_min   = fan_config.fan_min
    td_j    = fan_config.td
    dt_control_j =  mpc_config.model_dt
    
    if n_delay > 0:
        fan_buffer_next = jnp.concatenate([fan_buffer[1:], jnp.array([U_cmd])])
        u_del = jnp.where(t_now > td_j, fan_buffer_next[0], U_min)
    else:
        fan_buffer_next = jnp.concatenate([fan_buffer[1:], jnp.array([U_cmd])])
        u_del = U_cmd
        
    tau = tau_fan_jax(jnp.abs(u_del-fan_buffer_next[-2])) # tau_ref_jnp
    U_delay_next = dt_control_j * (u_del - U_delay_prev) / tau + U_delay_prev
    return U_delay_next, fan_buffer_next


def unpack_controls(u_flat):
    u_motor = u_flat
    return u_motor

def mpc_cost_jax(u_flat, state0, t_curr, d_hat):
    u_motor_seq = unpack_controls(u_flat)

    def scan_step(carry, k):
        state, tk, pending_action = carry

        # One optimized pulse command is applied every dT_sc_control. Between
        # control ticks the motor reference is held and the wing still evolves.
        action_index = jnp.minimum(
            k // control_stride,
            mpc_config.ncontrol_tick_horizon - 1,
        )
        apply_new_control = (k % control_stride) == 0
        # A command such as +5 means five +1 motor actions. Load the new
        # command at a control tick, then consume at most one action per dt.
        pending_action = jnp.where(
            apply_new_control,
            u_motor_seq[action_index],
            pending_action,
        )
        motor_step = jnp.clip(pending_action, -1.0, 1.0)
        pending_action_next = pending_action - motor_step

        state_next = predict_dynamics(state, motor_step)
        tk_next = tk + mpc_config.model_dt

        theta_w_next = state_next[0]
        # Offset-free correction: d_hat estimates the slowly varying mismatch
        # between the polar model and the measured lift.
        L = fast_interp_jax(U_min, theta_w_next) #+ d_hat

        L_ref_k = L_ref_jax(tk_next)
        cost_k = cost_aero_jax(L, L_ref_k, theta_w_next, U_min)

        carry_next = (state_next, tk_next, pending_action_next)
        return carry_next, cost_k

    init_carry = (state0, t_curr, jnp.array(0.0, dtype=state0.dtype))

    _, costs = jax.lax.scan(
        scan_step,
        init_carry,
        jnp.arange(mpc_config.ncontrol_horizon, dtype=jnp.int32),
    )
    smooth_penalty = mpc_config.w_smooth_step * jnp.sum((u_flat[1:] - u_flat[:-1]) ** 2)
    return jnp.sum(costs) + smooth_penalty

mpc_cost_jit = jax.jit(mpc_cost_jax)
mpc_grad_jit = jax.jit(jax.grad(mpc_cost_jax))


####################################

lbfgs_solver = LBFGS(
    fun=mpc_cost_jit,
    maxiter=mpc_config.max_iter,
    tol = mpc_config.tolerance,
    jit=True,
)

lbfgsb_solver = LBFGSB(
    fun=mpc_cost_jit,
    maxiter=mpc_config.max_iter,
    tol=mpc_config.tolerance,   
    jit=True,
)


def LBFGS_solve(u0,lu_bounds, state0, t_curr,d_hat):
    
    lower_bounds = lu_bounds[0]
    upper_bounds = lu_bounds[1]
    
    u_init = jnp.clip(u0, lower_bounds, upper_bounds)
    
    sol = lbfgs_solver.run(
        u_init,
        state0=state0,
        t_curr=t_curr,
        d_hat=d_hat,
    )

    u = jnp.clip(sol.params, lower_bounds, upper_bounds)

    return u, sol.state.iter_num, sol.state.value

def LBFGSB_solve(u0, lu_bounds, state0, t_curr, d_hat):
    lower_bounds = lu_bounds[0]
    upper_bounds = lu_bounds[1]

    u_init = jnp.clip(u0, lower_bounds, upper_bounds)

    sol = lbfgsb_solver.run(
        u_init,
        bounds=(lower_bounds, upper_bounds),
        state0=state0,
        t_curr=t_curr,
        d_hat=d_hat,
    )

    u = jnp.clip(sol.params, lower_bounds, upper_bounds)

    return u, sol.state.iter_num, sol.state.value


lfbgs_solve_jit              = jax.jit(LBFGS_solve)
lfbgsb_solve_jit              = jax.jit(LBFGSB_solve)

#%% Other
nameZero      = 'zeroEncoder.npy'
zero_pitch     = np.load(path_config.zero_encoder + '/' +  nameZero,allow_pickle=True)

curr_vel = 0 # duty cycle
ind_lift = 0


#%% Run
# =========================
MPC_ON = True

NB_ACT_APPLIED = 1     # nb of MPC actions applied (used for speedup)

# Lift LPF filter init
L_filtered,theta_w_dot_curr_filtered = 0.0, 0.0
filter_initialized_orig = False
alpha = 1 #0.3   # smaller = smoother; try 0.1–0.25
remove_outlier_raw = True
remove_outlier_RT = True # switch on or off the median filter on the lift
alpha_theta_dot = 0.3

L_list_list,Lmodel_list_list,L_noFilter_list_list,L_raw_list_list, angle_list_list,t_list_list,u_list_list,angle_dot_list_list, angle_mot_list_list, d_hat_list_list, e_list_list = [],[],[],[],[],[], [],[],[],[], []
L_noFilter2_list_list = []
J_list_list = []
iter_num_list_list = []

from concurrent.futures import ThreadPoolExecutor
def read_one(hx):
    return hx.get_raw_data(times=times_per_sample)
    
def read_one_init(hx):
    return hx.get_raw_data(times=100)

lc_pool = None
try:
    t_r_prev_sim = 0.0

    u_guess = np.zeros(ncontrol_tick_horizon)

    # Buffer fan init
    buffer_fan = deque([U_min] * max(2, 1), maxlen=max(2, 1))
    U_delay = U_min
    u_debug_list = []

    last_u_seq = u_guess.copy()
    k = 0
    U_cmd_curr = U_min


    X_test_mat = np.empty((0, nlc))
    X_test_mat_2 = np.empty((0, nlc))
    X_test_mat_noOutlier = np.empty((0, nlc))
    
    #### INIT

    print("Init LC ...")
    hx_list = setup_and_reset_balance(channel=hardware_config.load_cell_channel,gain=hardware_config.load_cell_gain)
    lc_pool = ThreadPoolExecutor(max_workers=nlc)
    # Test
    angle_mes = get_positionDegree(ser_encoder)
    angle_mes = get_positionDegree(ser_encoder)

    #Tolerance motor
    print("Setting the pitch angle tolerance for the motor")
    setToleranceMotor_arduino(ser_encoder, tolerance_motor)

    #Delay motor
    print("Setting the delay between motor pulses")
    setDelayMotor_arduino(ser_encoder, 10000)

    # Go to 0
    print('We are at {} deg'.format(get_positionDegree(ser_encoder)))
    print('Going to zero deg',zero_pitch)
    time.sleep(1)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch) # this also reset the zero position to 0
    print('We are now at {} deg'.format(get_positionDegree(ser_encoder)-zero_pitch))
    #print('--',newZero) 
    time.sleep(1)

    setDelayMotor_arduino(ser_encoder, delay_motor)
    
    
    ##### Warm-up to reduce computation time of the first iteration in the loop
    print("Warming up MPC compilation...")

    state_warm = jnp.asarray([0, 0.0, 0],dtype=jnp.float32)
    t_warm = jnp.asarray(0.0, dtype=jnp.float32)
    U_delay_warm = jnp.asarray(U_delay, dtype=jnp.float32)
    fan_buffer_warm = jnp.asarray(buffer_fan, dtype=jnp.float32)
    u_warm = jnp.asarray(u_guess, dtype=jnp.float32)
    L_warm = jnp.asarray(0.0, dtype=jnp.float32)
    

    u_warm_result, _, _ = lfbgs_solve_jit(u_warm,lu_bounds_j,state_warm,t_warm,L_warm)
    # Ensure compilation and execution are both finished.
    u_warm_result.block_until_ready()
    print("MPC warm-up complete")
    
    
    # Preparation for X filtering
    thresold_outlier = 1.8
    thresold_outlier = np.ones(nlc)*thresold_outlier
    thresold_outlier[3] = 50
    n_lookBefore_outlier = 10
    # ~ with ThreadPoolExecutor(max_workers=nlc) as pool:
       # ~ results = list(pool.map(read_one_init, hx_list))
    # ~ X_test_med_0_mat = np.column_stack(results)
    # ~ X_test_med_0 = np.zeros((1,nlc))
    # ~ for i in range(X_test_med_0.shape[1]):
       # ~ X_test_med_0[0,i] = np.median(X_test_med_0_mat[:,i])
    # ~ thresold_outlier = 5
    # ~ X_U_med = X_test_med_0*thresold_outlier
    # ~ X_L_med = X_test_med_0/thresold_outlier
    
    # Angle measurement variables
    nmean_angle = 10
    
    #### Init time
    start_time = time.perf_counter() 
    t0 = np.copy(start_time)
    
    for ii in range(nrepeat):
        
        print('\n =============================================== Repetition {}/{} =============================================== \n'.format(ii+1,nrepeat))
        
        set_allfans(ser_fan,U_min,sleepTime=0.1)
        print('Fans are on at {}%'.format(U_min))
        
        print('We are at {} deg'.format(get_positionDegree(ser_encoder)-zero_pitch))
        setDelayMotor_arduino(ser_encoder, 100000)
        gotoPitchAngle_arduino(ser_encoder, zero_pitch)
        setDelayMotor_arduino(ser_encoder, delay_motor)

        # Take some rest
        nsec = 2
        print('Sleep for {} s'.format(nsec))
        time.sleep(nsec)
        
        theta_deg = get_positionDegree(ser_encoder)-zero_pitch
        print('We\'ll restart from {} deg'.format(theta_deg))
        
        #%% Plant state
        # =========================
        theta_w_curr = np.deg2rad(theta_deg)
        theta_w_dot  = 0.0
        theta_m_curr = np.deg2rad(theta_deg)
        
        # Reset bookeeping
        u_list, t_list, angle_list,angle_dot_list, angle_mot_list          = [], [], [], [], []
        iter_num_list,cost_list                            = [], []
        L_list, Lmodel_list, L_noFilter_list, L_raw_list, L_noFilter2_list = [],[],[],[],[]
        tau_list,d_hat_list, e_list = [],[],[]
        J_list = []
        
        # Buffer fan reset
        buffer_fan = deque([U_min] * max(2, 1), maxlen=max(2, 1))
        U_delay = U_min
        
        # Guess reset
        u_guess = np.zeros(ncontrol_tick_horizon)
        
        # LPF reset
        L_filtered, theta_w_dot_curr_filtered = 0.0, 0.0
        filter_initialized = np.copy(filter_initialized_orig)
        filter_thetaDot_initialized = np.copy(filter_initialized_orig)
        
        # Model correction
        d_hat = 0
        K = 0.1
        
        #### Init time
        tcurr = 0
        start_time = time.perf_counter() 
        t0 = np.copy(start_time)
        previous_angle_time = None

        while tcurr < tf:

            print(tcurr)
            iteration_start = time.perf_counter()
            t_lift_sample = time.perf_counter() - t0

            if MPC_ON:
                start_time_mpc = time.perf_counter() 
                #theta_w_dot = 0
                state0_j     = jnp.array([theta_w_curr, theta_w_dot, theta_m_curr], dtype=jnp.float32)
                t_curr_j     = jnp.array(tcurr, dtype=jnp.float32)
                U_delay_j    = jnp.array(U_delay, dtype=jnp.float32)
                fan_buffer_j = jnp.array(np.array(buffer_fan), dtype=jnp.float32)
                u0_j         = jnp.array(u_guess, dtype=jnp.float32)
                
                
                # Measure force : outlier filtering - multithreading
                start_time_lc = time.perf_counter() 
                results = list(lc_pool.map(read_one, hx_list))

                X_test = np.column_stack(results)
                X_test_mat = np.vstack((X_test_mat,X_test))
                #print(X_test)
                if remove_outlier_raw:
                    # Use only previously cleaned samples as the reference. On
                    # the first iteration, the current batch initializes it.
                    if X_test_mat_noOutlier.shape[0] > 0:
                        n_history = min(
                            n_lookBefore_outlier,
                            X_test_mat_noOutlier.shape[0],
                        )
                        X_ref = X_test_mat_noOutlier[-n_history:, :]
                    else:
                        X_ref = X_test.copy()

                    X_med = np.median(X_ref, axis=0)
                    X_L_med = np.minimum(
                        X_med * thresold_outlier,
                        X_med / thresold_outlier,
                    )
                    X_U_med = np.maximum(
                        X_med * thresold_outlier,
                        X_med / thresold_outlier,
                    )

                    # Multiplicative limits collapse near zero. Treat each
                    # sign-changing channel independently with symmetric limits.
                    channel_index = 3
                    ind_neg = X_ref[:, channel_index]<0
                    ind_pos = X_ref[:, channel_index]>0
                    if np.sum(ind_pos.astype(int))>0:
                       typical_abs = max(np.median(X_ref[ind_pos, channel_index]),np.median(np.abs(X_ref[ind_neg, channel_index])))
                    else:
                       typical_abs = np.median(np.abs(X_ref[ind_neg, channel_index]))
                    half_width = max(typical_abs, np.finfo(float).eps) * thresold_outlier[channel_index]/2

                    X_L_med[channel_index] = -half_width
                    X_U_med[channel_index] = half_width

                    valid = (
                        (X_test >= X_L_med[None, :])
                        & (X_test <= X_U_med[None, :])
                    )
                    for channel_index in range(nlc):
                        channel_valid = valid[:, channel_index]
                        replacement = (
                            np.median(X_test[channel_valid, channel_index])
                            if np.any(channel_valid)
                            else X_med[channel_index]
                        )
                        X_test[~channel_valid, channel_index] = replacement
                X_test_mat_noOutlier = np.vstack((X_test_mat_noOutlier,X_test)) 
                
                #X_test_mat = np.vstack((X_test_mat,X_test))
                #print('-- \n',X_test)
                LD_i = rawToForce(np.atleast_2d(X_test).T, ridge_model,basis_type=basis_type,scaler=scaler)
                L_meas_k = LD_i[ind_lift,:] - L_interp_noFlow(np.rad2deg(theta_w_curr))
                t_lift_sample = time.perf_counter() - t0
                print('LC thread dt',time.perf_counter() - start_time_lc)


                # Outlier filter
                L_raw_list.append(L_meas_k)
                print(L_meas_k)
                if remove_outlier_RT:
                    L_meas_k = np.median(L_meas_k)
                else:
                    L_meas_k = L_meas_k #np.mean(L_meas_k)
                L_noFilter_list.append(L_meas_k)
                # LPF
                if not filter_initialized:
                    L_filtered = L_meas_k
                    filter_initialized = True
                else:
                    L_filtered += alpha * (L_meas_k - L_filtered)
                L_meas_k = L_filtered
                L_model  = fast_interp_jax(U_delay, theta_w_curr)
                print('Meas:', L_meas_k,'Model:', L_model, 'Ref:', L_ref_jax(tcurr))
                e = L_meas_k - L_model
                d_hat = (1-K)*d_hat + K * e
                L_list.append(L_meas_k)
                Lmodel_list.append(L_model)
                d_hat_list.append(d_hat)
                e_list.append(e)
                
                L_ref_k = L_ref_np(tcurr)
                cost_k = cost_aero_jax(L_model, L_ref_k, theta_w_curr, U_min)
                J_list.append(cost_k)
                
                #L_list.append(L_meas_k)
                
                
                # ~ # L_meas_filtered_k = filterLiftMPC(L_meas_k, L_ref_jax(tcurr),th = 2.5) # remove outlier that are above (1+/-th)*Lref from the lift vector
                # ~ #L_meas_k = np.mean(L_meas_filtered_k)

                if q_solver == "lbfgs":
                    u_seq_j, n_iter_j, cost_j = lfbgs_solve_jit(
                        u0_j,
                        lu_bounds_j,
                        state0_j,
                        t_curr_j,
                        d_hat
                        )
                elif q_solver == "lbfgsd":
                    u_seq_j, n_iter_j, cost_j = lfbgsb_solve_jit(
                        u0_j,
                        lu_bounds_j,
                        state0_j,
                        t_curr_j,
                        d_hat,
                        )
                
                u_seq = np.array(u_seq_j)
                print('MPC dt',time.perf_counter() - start_time_mpc)
                last_u_seq = u_seq.copy()
                
                # convergence check
                n_iter = int(n_iter_j)
                iter_num_list.append(n_iter)
                print(
                    'MPC iterations at time step {}: {}'.format(
                        len(iter_num_list), n_iter
                    )
                )
                cost_list.append(cost_j)
            else:
                u_seq = last_u_seq.copy()

            u_step_ext = u_seq[:NB_ACT_APPLIED]
            
            # ~ u_apply = (np.round(u_step_ext)).astype(int)
            # ~ u_apply = -np.clip(u_apply, -1, 1)
            
            pulse_command = int(np.clip(np.round(u_step_ext[0]), umin, umax))

            direction = int(np.sign(pulse_command))
            npulses = abs(pulse_command)
            
            u_apply = npulses
            print(u_apply)
            
            t_before_pulses = time.perf_counter()
            for _ in range(npulses):
                moveOneStepWait_arduino(ser_encoder, -direction)
            
            
            theta_m_curr += npulses * direction * delta_theta

            
            t_after_pulses = time.perf_counter()
            # Avoid taking measurement while the motor(s) are moving
            if sleep_after_control and (t_after_pulses -t_before_pulses)<0.9*npulses*delay_motor*2/(10**6):
               dtsup = 0.5*(npulses*delay_motor*2/(10**6) - (t_after_pulses -t_before_pulses))
               print('\n Sleeping after sending action\n',npulses*delay_motor*2/(10**6) ,(t_after_pulses -t_before_pulses), dtsup)
               time.sleep(dtsup)
            
            #### Bookeeping
            # Preserve the sign of the motor command in the saved data.
            u_list.append([pulse_command, U_min])
            
             # State var
            a_tmp = np.zeros(nmean_angle) # nmean measurement of angle
            t_tmp = np.zeros_like(a_tmp)  # nmean measurement of time
            for i in range(nmean_angle):
                a_tmp[i] = substract_zeroPitch(get_positionDegree(ser_encoder),zero_pitch)
                t_tmp[i] = time.perf_counter() - t0
            angle_list.append(np.mean(a_tmp))
            # Lift was sampled before the motor action; use its actual timestamp.
            t_list.append(t_lift_sample)
            
            angle_mot_list.append(np.rad2deg(theta_m_curr))
            theta_w_curr = np.deg2rad(angle_list[-1]) # state[0] for next MPC computation
            
            #state_next = predict_dynamics(state0_j,-jnp.array(u_apply))
            #theta_w_curr, theta_w_dot, theta_m_curr = state_next
            #L_list.append(float(fast_interp_jax(U_delay, theta_w_curr[0])))
            #angle_list.append(np.rad2deg(theta_w_curr[0]))
            #angle_dot_list.append(np.rad2deg(theta_w_dot))
            #t_list.append(tcurr)

            ## vel computation: 
            # ~ # instantaneous fd: very noisy
            theta_w_dot = np.mean(np.diff(np.deg2rad(a_tmp))/np.diff(t_tmp))
            # ~ #2-step fd:
            angle_measurement_time = float(np.mean(t_tmp))
            if len(angle_list)>1 and previous_angle_time is not None:
                theta_w_dot = np.deg2rad(angle_list[-1] - angle_list[-2]) / (
                    angle_measurement_time - previous_angle_time
                )
            else:
                theta_w_dot = 0
            previous_angle_time = angle_measurement_time
            
            # LPF on theta_dot
            if not filter_thetaDot_initialized:
                theta_w_dot_curr_filtered = theta_w_dot
                filter_thetaDot_initialized = True
            else:
                theta_w_dot_curr_filtered += alpha_theta_dot * (theta_w_dot - theta_w_dot_curr_filtered)
            
            theta_w_dot = 	theta_w_dot_curr_filtered
            angle_dot_list.append(np.rad2deg(theta_w_dot))
            
            print(angle_list[-1],angle_dot_list[-1], np.rad2deg(theta_m_curr))


            if np.abs(angle_list[-1]) > 17:
                print('STOPPING',angle_list[-1])
                break; 

            #stop_flag = True 

            if MPC_ON:
                # One scalar motor action was applied.
                shift = NB_ACT_APPLIED
                u_guess[:-shift] = u_seq[shift:]
                u_guess[-shift:] = u_seq[-shift:]

            # Enforce the control period when computation is faster than the
            # configured 200 ms. If it overruns, continue immediately and report it.
            iteration_elapsed = time.perf_counter() - iteration_start
            remaining = mpc_config.dT_sc_control - iteration_elapsed
            if remaining > 0:
                time.sleep(remaining)
            else:
                print(
                    'WARNING: control-period overrun by {:.4f} s'.format(
                        -remaining
                    )
                )
            tcurr_prev = tcurr
            tcurr = time.perf_counter() - t0
        print('Tau used',tau_list)
        L_list_list.append(L_list)
        Lmodel_list_list.append(Lmodel_list)
        L_noFilter_list_list.append(L_noFilter_list)
        L_noFilter2_list_list.append(L_noFilter2_list)
        L_raw_list_list.append(np.array(L_raw_list))
        angle_list_list.append(angle_list)
        angle_mot_list_list.append(angle_mot_list)
        angle_dot_list_list.append(angle_dot_list)
        t_list_list.append(t_list)
        u_list_list.append(u_list)
        d_hat_list_list.append(d_hat_list)
        e_list_list.append(e_list)
        J_list_list.append(J_list)
        iter_num_list_list.append(iter_num_list)
        print("--- %s seconds ---" % (tcurr))

except KeyboardInterrupt:
    print('Switching off smoothly the fans')	
    stop_smoothfan(ser_fan, U_min)
    print("Interrupted by user (Ctrl+C). Saving what we have...")

except Exception as e:
    print('Switching off smoothly the fans')	
    stop_smoothfan(ser_fan, U_min)
    print(f"Exception occurred: {e}. Saving what we have...")
    raise  # optional: re-raise so you still see the traceback
    
finally:
    if lc_pool is not None:
        lc_pool.shutdown(wait=True)
    
    print('Switching off smoothly the fans')	
    stop_smoothfan(ser_fan, 0)
    stop_fan(ser_fan)
    time.sleep(1)
    
    u_list_list = np.array(u_list_list,dtype=object)
    angle_list_list = np.array(angle_list_list,dtype=object)
    angle_dot_list_list = np.array(angle_dot_list_list,dtype=object)
    angle_mot_list_list = np.array(angle_mot_list_list,dtype=object)
    t_list_list = np.array(t_list_list,dtype=object)
    L_list_list = np.array(L_list_list,dtype=object)
    Lmodel_list_list = np.array(Lmodel_list_list,dtype=object)
    L_noFilter_list_list = np.array(L_noFilter_list_list,dtype=object)
    L_noFilter2_list_list = np.array(L_noFilter2_list_list,dtype=object)
    L_raw_list_list = np.array(L_raw_list_list,dtype=object)
    d_hat_list_list = np.array(d_hat_list_list,dtype=object)
    e_list_list = np.array(e_list_list,dtype=object)
    J_list_list = np.array(J_list_list,dtype=object)
    iter_num_list_list = np.array(iter_num_list_list,dtype=object)

    print('the end')
    
    if save_var:
       np.save(folder_out+'L_n{}_{}.npy'.format(nrepeat,test_name),L_list_list)
       np.save(folder_out+'LnoFilter_n{}_{}.npy'.format(nrepeat,test_name),L_noFilter_list_list)
       np.save(folder_out+'LnoFilter2_n{}_{}.npy'.format(nrepeat,test_name),L_noFilter2_list_list)
       np.save(folder_out+'Lraw_n{}_{}.npy'.format(nrepeat,test_name),L_raw_list_list)
       np.save(folder_out+'Lmodel_n{}_{}.npy'.format(nrepeat,test_name),Lmodel_list_list)
       np.save(folder_out+'a_n{}_{}.npy'.format(nrepeat,test_name),angle_list_list)
       np.save(folder_out+'ad_n{}_{}.npy'.format(nrepeat,test_name),angle_dot_list_list)
       np.save(folder_out+'amot_n{}_{}.npy'.format(nrepeat,test_name),angle_mot_list_list)
       np.save(folder_out+'t_n{}_{}.npy'.format(nrepeat,test_name),t_list_list)
       np.save(folder_out+'u_n{}_{}.npy'.format(nrepeat,test_name),u_list_list)
       np.save(folder_out+'dhat_n{}_{}.npy'.format(nrepeat,test_name),d_hat_list_list)
       np.save(folder_out+'e_n{}_{}.npy'.format(nrepeat,test_name),e_list_list)
       np.save(folder_out+'X_n{}_{}.npy'.format(nrepeat,test_name),X_test_mat.T)
       np.save(folder_out+'Xno_n{}_{}.npy'.format(nrepeat,test_name),X_test_mat_noOutlier.T)
       np.save(folder_out+'J_n{}_{}.npy'.format(nrepeat,test_name),J_list_list)
       np.save(folder_out+'MPCiterations_n{}_{}.npy'.format(nrepeat,test_name),iter_num_list_list)
    
    #### Load cell
    fig, axs = plt.subplots(4, 2, figsize=(6, 10), constrained_layout=True)
    axs = axs.flatten()
    for i in range(nlc):
      axs[i].plot(X_test_mat.T[i, :], 'o-k',label='raw data')
      axs[i].plot(X_test_mat_noOutlier.T[i, :], 'o-b',label='raw data w/o outlier')
      axs[i].set_title(f"{hx_labels[i]}")
      axs[i].set_ylabel("Raw LC signal")
      axs[i].set_xlabel("Sample number")
      axs[i].grid(True)
      axs[i].legend()
    #### Lift history
    fig_runs, ax_runs = plt.subplots(figsize=(11, 6))
    measured_label_added = False
    for run_index, (t_run, L_run) in enumerate(
        zip(t_list_list, L_list_list)
    ):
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
            label='Measured runs' if not measured_label_added else None,
        )
        measured_label_added = True

    t_ref_plot = np.linspace(0.0, tf, 1000)
    ax_runs.plot(
        t_ref_plot,
        L_ref_np(t_ref_plot),
        '--k',
        linewidth=2.5,
        label='Reference lift',
    )
    ax_runs.set_xlabel('Time (s)')
    ax_runs.set_ylabel('Lift (g)')
    ax_runs.set_title('Lift tracking for all runs')
    ax_runs.grid(True)
    ax_runs.legend()
    fig_runs.tight_layout()
    
    # Measured pitch angle for every completed run.
    fig_angles, ax_angles = plt.subplots(figsize=(11, 6))
    angle_label_added = False
    for t_run, angle_run in zip(t_list_list, angle_list_list):
       t_run = np.asarray(t_run, dtype=float)
       angle_run = np.asarray(angle_run, dtype=float)
       n_run = min(t_run.size, angle_run.size)
       if n_run == 0:
           continue

       valid_run = (
           np.isfinite(t_run[:n_run])
           & np.isfinite(angle_run[:n_run])
       )
       ax_angles.plot(
           t_run[:n_run][valid_run],
           angle_run[:n_run][valid_run],
           linewidth=1.3,
           alpha=0.55,
           label='Measured angles' if not angle_label_added else None,
       )
       angle_label_added = True

    ax_angles.axhline(17.0, color='r', linestyle=':', linewidth=1.2, label='Safety limits')
    ax_angles.axhline(-17.0, color='r', linestyle=':', linewidth=1.2)
    ax_angles.set_xlabel('Time (s)')
    ax_angles.set_ylabel('Pitch angle (deg)')
    ax_angles.set_title('Measured pitch angle for all runs')
    ax_angles.grid(True)
    ax_angles.legend()
    fig_angles.tight_layout()

   # Signed motor action applied during every completed run. The first column
   # of u_list contains the signed pulse command in the range [-5, 5].
    fig_actions, ax_actions = plt.subplots(figsize=(11, 6))
    action_label_added = False
    for t_run, u_run in zip(t_list_list, u_list_list):
       t_run = np.asarray(t_run, dtype=float)
       u_run = np.asarray(u_run, dtype=float)
       if u_run.ndim != 2 or u_run.shape[1] == 0:
           continue

       action_run = u_run[:, 0]
       n_run = min(t_run.size, action_run.size)
       if n_run == 0:
           continue

       valid_run = (
           np.isfinite(t_run[:n_run])
           & np.isfinite(action_run[:n_run])
       )
       ax_actions.step(
           t_run[:n_run][valid_run],
           action_run[:n_run][valid_run],
           where='post',
           linewidth=1.2,
           alpha=0.55,
           label='Applied actions' if not action_label_added else None,
       )
       action_label_added = True

    ax_actions.axhline(0.0, color='k', linewidth=0.8)
    ax_actions.set_ylim(umin - 0.5, umax + 0.5)
    ax_actions.set_yticks(np.arange(umin, umax + 1, 1))
    ax_actions.set_xlabel('Time (s)')
    ax_actions.set_ylabel('Signed motor action')
    ax_actions.set_title('Applied motor actions for all runs')
    ax_actions.grid(True)
    ax_actions.legend()
    fig_actions.tight_layout()
    plt.show()

    #%% Plot
    # =========================
    t_list       = np.array(t_list)
    theta_w_hist = np.array(angle_list)
    #theta_m_hist = np.array(theta_m_hist)
    u_list       = np.array(u_list)
    L_list   = np.array(L_list)

    plt.figure(figsize=(10, 8))

    plt.subplot(4, 1, 1)
    plt.plot(t_list, L_ref_np(t_list), label='L_ref')
    plt.plot(t_list, L_list, label='L_meas')
    plt.ylabel('Lift (g)')
    plt.legend()
    plt.grid(True)

    plt.subplot(4, 1, 2)
    plt.plot(t_list, L_ref_np(t_list) - L_list)
    plt.ylabel('Tracking error (g)')
    plt.grid(True)

    plt.subplot(4, 1, 3)
    plt.step(t_list, u_list[:, 0], where='post')
    plt.ylabel('u')
    plt.xlabel('Time (s)')
    plt.grid(True)

    plt.subplot(4, 1, 4)
    plt.plot(t_list, u_list[:, 1])
    plt.ylabel('U')
    plt.xlabel('Time [s]')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    # ~ plt.figure(figsize=(7, 5))
    # ~ plt.subplot(3, 1, 1)
    # ~ plt.plot(cost_L_history, label="Lift cost")
    # ~ plt.legend()
    # ~ plt.ylabel("L")

    # ~ plt.subplot(3, 1, 2)
    # ~ plt.plot(cost_alpha_history)
    # ~ plt.ylabel("alpha cost")

    # ~ plt.subplot(3, 1, 3)
    # ~ plt.plot(cost_U_history)
    # ~ plt.ylabel("U cost")
    # ~ plt.xlabel("time step")

    # ~ plt.tight_layout()
    # ~ plt.show()

    plt.figure()
    plt.plot(t_list, theta_w_hist)
    plt.ylabel('alpha_w (deg)')
    plt.xlabel('t (s)')

    # ~ plt.figure()
    # ~ plt.plot(t_hist, u_hist[:, 1], label='ref')
    # ~ plt.plot(t_hist, u_delay_list, label='delay')
    # ~ plt.xlabel('t (s)')
    # ~ plt.ylabel('duty (%)')
    # ~ plt.legend()

#%% Optional timing / experiment code kept from original
# ============================================================
# You can keep the rest of your experimental comparison section below if needed.
# I left it out of the hot-path rewrite because it does not affect MPC speed.
