import os
import sys
import time
from collections import deque
from dataclasses import replace

import joblib
import matplotlib.pyplot as plt
import numpy as np
import serial
from scipy.interpolate import interp1d, RegularGridInterpolator
from scipy.optimize import least_squares

import jax
import jax.numpy as jnp

from functools import partial

from jaxopt import LBFGS, LBFGSB, ScipyMinimize, ProjectedGradient

from reference_lift import L_ref_np, L_ref_jax
from UTILS.utils import *

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from ENCODER.encoder import *
from STEP_MOTOR.motor import *
from LOAD_CELLS.calibration import *
from FAN_ARRAY.fan import *
from FUNCTIONS.functionBank import *

from models.fan import step_first_order_fan_python

test_name                = 'MPC_CL_filter_stateAv_vel2' #'uUMPC_test_fanDelay'


action_dir = jnp.array([-1,-1,-1,-1,-1,-1,-1,0,1,1,1,1,1,1,1])
action_n   = jnp.array([20,15,10,7,5,2,1,0,1,2,5,7,10,15,20])


zero_ind_table = 3

 
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from UTILS.utils import (
    av_mat,
    rawToForce,
    plotPolarsData,
    computeCoeffPolar,
    removeOutlierFilter,
    loadPolarData,
)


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
safety_margin = 20
tf            = 15
max_iter      = 60  # mpc solver
dT_sc_control = 0.2 # estimated control period (to be adapted based on the MPC and LC settings)
nrepeat       = 15  # number of time MPC exp is repeated
fan_min = 30.0
fan_max = 50.0
fan_initial = 40.0
fan_nominal = 40.0
w_smooth_duty = 0 #0.1
w_U = 0 #0.1
w_alpha = 0.5 #0.5: fan are at constant, maximum velocity
w_smooth_step = 0
lift_error_scaling = 30
alpha_min = np.deg2rad(-15)
alpha_max = np.deg2rad(15)

sleep_after_control = False

umin = 0 #-np.max(action_n)
umax = 0 #np.max(action_n)
mpc_config  = MpcConfig(final_time = tf, dT_sc_control=dT_sc_control, max_iter = max_iter, repetitions=nrepeat,
fan_min=fan_min,fan_max=fan_max,w_smooth_duty=w_smooth_duty,w_U=w_U,w_alpha=w_alpha,w_smooth_step=w_smooth_step, motor_min = umin, motor_max = umax)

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
    lower_bounds=jnp.asarray(np.tile([umin, fan_min], ncontrol_tick_horizon)),
    upper_bounds=jnp.asarray(np.tile([umax, fan_max], ncontrol_tick_horizon)),
)
print('Closed loop computation of time bound vector')
lu_bounds_j = jnp.array([mpc_config.lower_bounds, mpc_config.upper_bounds])


dt   = mpc_config.model_dt
dt_j = jnp.array(dt)
U_min = mpc_config.fan_min

q_solver = "lbfgsd"  # enforce motor and fan bounds during optimization

ncontrol_tick_horizon = mpc_config.ncontrol_tick_horizon
ncontrol_horizon = mpc_config.ncontrol_horizon
print('============= \n T_f = {}, T_h = {} \n Estimated control every {} s \n ntick_control = {}, ntick = {} \n ============= '.format(tf,horizon_time,dT_sc_control,ncontrol_tick_horizon,ncontrol_horizon))

# Include the different paths
CALIBRATION_NUM_w = 37
CALIBRATION_NUM_p = 37
folder_out = '../MPC/CL_data/'
path_config       = PathConfig(calibration_num_w = CALIBRATION_NUM_w, calibration_num_p = CALIBRATION_NUM_p,output=folder_out)
folder_polar  = path_config.folder_polar
folder_weight = path_config.folder_weight  + 'lc_reduced/'


from models.parameters import DynamicsParams, FanParams, PolarData

# Coarsely identified from step responses
zeta_opt = 0.029
wn_opt = 109.44
b1_opt = -5.12
dynamics_config       = DynamicsParams.from_identification(zeta=zeta_opt, wn=wn_opt, b1=b1_opt, delta_theta = delta_theta_j, dt = dt_j)
print('-----',dynamics_config)
# Coarsely identified from step responses
duty_fan_step     = [10,20]
tau_fan_duty_step = [1.1,1.3]
# Initial online-twin estimate. There is no ``tau_true`` on the rig: this value
# is updated from timestamped fan commands and measured lift before each MPC
# solve.
tau_twin_initial = 2.6
tau_min, tau_max = 0.15, 8.0
twin_window_time = 3.0
twin_min_samples = 5
twin_min_command_range = 0.5
twin_tau_regularization = 0.05
twin_tau_blend = 0.20
TWINNING_ON = True
tau_poly_coeff    = np.polyfit(duty_fan_step, tau_fan_duty_step, deg=1)
tau_poly_coeff_j  = jnp.array(tau_poly_coeff)
fan_dead_time = 0.0  # set to the identified pure fan delay [s], if any
fan_delay_steps = int(round(fan_dead_time / mpc_config.model_dt))
fan_buffer_length = max(fan_delay_steps + 1, 2)
fan_config        = FanParams(tau_poly_coeff = tau_poly_coeff_j, tau_interp=interp1d(
                                    duty_fan_step,
                                    tau_fan_duty_step,
                                    kind="linear",
                                    fill_value="extrapolate",
                                ),fan_min=jnp.array(mpc_config.fan_min),fan_max=jnp.array(mpc_config.fan_max),
                                td=fan_dead_time,n_delay=fan_delay_steps)

# Polar
#duty_cycle_list = [0, 30, 32.5, 35,37.5, 40,42.5, 45, 47.5, 50]
duty_cycle_list = [0, 30, 35, 40, 45, 50]
#duty_cycle_list = [0, 30, 40, 50]
duty_cycle_list_noZero = np.array(duty_cycle_list[1:])

nrepeat_wind         = 2
remove_outlier_polar = True

basis_type = 'lc_reduced'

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
lift_interp_numpy = RegularGridInterpolator(
    (np.asarray(duty_cycle_list_noZero, dtype=float), pitchAngle_rad),
    Lift_list_off,
    bounds_error=False,
    fill_value=None,
)

polar_config          = PolarData(U_grid = U_grid_jax, theta_grid = theta_grid_jax, lift_table = Lift_table_jax)


def advance_first_order_fan(U_state, U_command, elapsed, tau):
    """Exact propagation for a constant command over a wall-clock interval."""
    elapsed = max(0.0, float(elapsed))
    tau = max(float(tau), np.finfo(float).eps)
    return float(U_command) + (
        float(U_state) - float(U_command)
    ) * np.exp(-elapsed / tau)


def replay_fan_at_measurements(
    U_initial,
    tau,
    measurement_times,
    command_events,
):
    """
    Replay the twin from the known state at experiment t=0.

    ``command_events`` contains (application_time, commanded_duty) pairs.
    This handles nonuniform experimental sampling and control-period overruns.
    """
    measurement_times = np.asarray(measurement_times, dtype=float)
    states = np.empty(measurement_times.size, dtype=float)
    if measurement_times.size == 0:
        return states

    U_state = float(U_initial)
    state_time = 0.0
    event_index = 0
    U_command = float(U_initial)

    if command_events:
        U_command = float(command_events[0][1])
        event_index = 1

    for sample_index, sample_time in enumerate(measurement_times):
        sample_time = max(float(sample_time), state_time)

        while (
            event_index < len(command_events)
            and float(command_events[event_index][0]) <= sample_time
        ):
            event_time, event_command = command_events[event_index]
            event_time = max(float(event_time), state_time)
            U_state = advance_first_order_fan(
                U_state, U_command, event_time - state_time, tau
            )
            state_time = event_time
            U_command = float(event_command)
            event_index += 1

        U_state = advance_first_order_fan(
            U_state, U_command, sample_time - state_time, tau
        )
        state_time = sample_time
        states[sample_index] = U_state

    return states


def assimilate_tau_from_lift(
    measurements,
    command_events,
    tau_previous,
    U_initial,
):
    """Estimate only tau from recent lift errors and reconstruct fan state."""
    if not measurements:
        return float(tau_previous), float(U_initial), False, np.nan

    samples = np.asarray(measurements, dtype=float)
    sample_times = samples[:, 0]
    theta_measured = samples[:, 1]
    lift_measured = samples[:, 2]
    tau_previous = float(np.clip(tau_previous, tau_min, tau_max))

    states_previous = replay_fan_at_measurements(
        U_initial, tau_previous, sample_times, command_events
    )

    command_values = np.asarray(
        [event[1] for event in command_events], dtype=float
    )
    sufficiently_excited = (
        command_values.size > 1
        and np.ptp(command_values) >= twin_min_command_range
    )
    if len(measurements) < twin_min_samples or not sufficiently_excited:
        return tau_previous, float(states_previous[-1]), False, np.nan

    window_start_time = sample_times[-1] - twin_window_time
    window_start = int(np.searchsorted(
        sample_times, window_start_time, side="left"
    ))
    theta_window = theta_measured[window_start:]
    lift_window = lift_measured[window_start:]

    def residuals(parameters):
        tau_candidate = float(parameters[0])
        U_states = replay_fan_at_measurements(
            U_initial, tau_candidate, sample_times, command_events
        )[window_start:]
        interpolation_points = np.column_stack((
            np.clip(
                U_states,
                duty_cycle_list_noZero[0],
                duty_cycle_list_noZero[-1],
            ),
            np.clip(theta_window, pitchAngle_rad[0], pitchAngle_rad[-1]),
        ))
        lift_model = np.asarray(lift_interp_numpy(interpolation_points))

        # Remove a constant polar/load-cell offset from this window. Tau is
        # identified from transient shape, not from steady calibration bias.
        dynamic_error = lift_model - lift_window
        dynamic_error -= np.mean(dynamic_error)
        regularization = np.sqrt(twin_tau_regularization) * (
            tau_candidate - tau_previous
        )
        return np.concatenate((dynamic_error, [regularization]))

    fit = least_squares(
        residuals,
        x0=np.array([tau_previous]),
        bounds=(np.array([tau_min]), np.array([tau_max])),
        loss="soft_l1",
        f_scale=1.0,
        max_nfev=30,
    )

    tau_fitted = float(fit.x[0])
    tau_estimated = float(np.clip(
        tau_previous + twin_tau_blend * (tau_fitted - tau_previous),
        tau_min,
        tau_max,
    ))
    U_states = replay_fan_at_measurements(
        U_initial, tau_estimated, sample_times, command_events
    )
    fit_rmse = float(np.sqrt(np.mean(
        residuals(np.array([tau_estimated]))[:-1] ** 2
    )))
    return tau_estimated, float(U_states[-1]), bool(fit.success), fit_rmse

########### MPC lib ############################

def unpack_step_action(motor_cmd):
    direction = action_dir[motor_cmd]
    npulses   = action_n[motor_cmd]
    return direction, npulses

def cost_aero_jax(L, L_ref_val, alpha, U):
    c1 = ((L - L_ref_val)/lift_error_scaling) ** 2
    c2 = mpc_config.w_alpha * (alpha - alpha_min)/(alpha_max - alpha_min)
    U_scaled = (U - fan_min) / (fan_max - fan_min)
    c3 = mpc_config.w_U * U_scaled

    return c1 + c2 + c3
    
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

def update_fan_delay_jax(U_cmd, U_delay_prev, fan_buffer, tau_model):
    """
    fan_buffer: shape (n_delay,) containing oldest->newest delayed commands
    """
   
    dt_control_j =  mpc_config.model_dt
    fan_buffer_next = jnp.concatenate([fan_buffer[1:], jnp.array([U_cmd])])
    u_del = fan_buffer_next[0] if fan_delay_steps > 0 else U_cmd
        
    tau_model = jnp.maximum(tau_model, dt_control_j)
    U_delay_next = (
        dt_control_j * (u_del - U_delay_prev) / tau_model + U_delay_prev
    )
    U_delay_next = jnp.clip(U_delay_next, fan_min, fan_max)
    return U_delay_next, fan_buffer_next


def unpack_controls(u_flat):
    u_motor = u_flat[0::2]
    u_fan   = u_flat[1::2]
    return u_motor, u_fan

def mpc_cost_jax(
    u_flat,
    state0,
    t_curr,
    U_delay0,
    fan_buffer0,
    U_cmd0,
    motor_cmd0,
    d_hat,
    tau_model,
):
    """
    MPC cost with pitch and fan-duty control.

    Parameters
    ----------
    u_flat:
        Interleaved control sequence:
        [u_motor_0, U_fan_0, u_motor_1, U_fan_1, ...]

    state0:
        Current mechanical state.

    t_curr:
        Current experiment time.

    U_delay0:
        Current filtered/delayed fan duty.

    fan_buffer0:
        Current fan-command delay buffer.

    U_cmd0:
        Fan command currently applied to the hardware.

    motor_cmd0:
        Previously applied motor command.

    d_hat:
        Estimated additive lift-model error.
    """

    u_motor_seq, U_fan_seq = unpack_controls(u_flat)

    def scan_step(carry, k):

        (
            state,
            tk,
            pending_action,
            U_delay_curr,
            fan_buffer_curr,
            U_cmd_curr
        ) = carry

        action_index = jnp.minimum(
            k // control_stride,
            mpc_config.ncontrol_tick_horizon - 1
        )

        apply_new_control = (
            k % control_stride
        ) == 0

        # Load a new motor command at every control instant.
        pending_action = jnp.where(
            apply_new_control,
            u_motor_seq[action_index],
            pending_action
        )

        # Execute at most one motor pulse during one model_dt.
        motor_step = jnp.clip(
            pending_action,
            -1.0,
            1.0
        )

        pending_action_next = (
            pending_action - motor_step
        )

        # Hold fan duty between control instants.
        U_cmd_next = jnp.where(
            apply_new_control,
            U_fan_seq[action_index],
            U_cmd_curr
        )

        # Mechanical state update.
        state_next = predict_dynamics(
            state,
            motor_step
        )

        tk_next = (
            tk + mpc_config.model_dt
        )

        # Fan delay and first-order dynamics.
        U_delay_next, fan_buffer_next = (
            update_fan_delay_jax(
                U_cmd_next,
                U_delay_curr,
                fan_buffer_curr,
                tau_model,
            )
        )

        theta_w_next = state_next[0]

        # The aerodynamic model must use the predicted delayed fan duty,
        # not the constant minimum fan duty.
        L_model = fast_interp_jax(
            U_delay_next,
            theta_w_next
        )

        L = L_model # + d_hat

        L_ref_k = L_ref_jax(
            tk_next
        )

        # Use U_cmd_next if this term represents electrical/control effort.
        # Use U_delay_next instead if it represents actual aerodynamic effort.
        cost_k = cost_aero_jax(
            L,
            L_ref_k,
            theta_w_next,
            U_cmd_next
        )

        carry_next = (
            state_next,
            tk_next,
            pending_action_next,
            U_delay_next,
            fan_buffer_next,
            U_cmd_next
        )

        return carry_next, cost_k

    init_carry = (
        state0,
        t_curr,
        jnp.array(0.0, dtype=state0.dtype),
        U_delay0,
        fan_buffer0,
        U_cmd0
    )

    _, costs = jax.lax.scan(
        scan_step,
        init_carry,
        jnp.arange(
            mpc_config.ncontrol_horizon,
            dtype=jnp.int32
        )
    )

    # Penalize changes between successive optimized actions.
    motor_changes = (
        u_motor_seq[1:]
        - u_motor_seq[:-1]
    )

    fan_changes = (
        U_fan_seq[1:]
        - U_fan_seq[:-1]
    )

    # Also penalize the jump from the currently applied controls
    # to the first optimized controls.
    first_motor_change = (
        u_motor_seq[0] - motor_cmd0
    )

    first_fan_change = (
        U_fan_seq[0] - U_cmd0
    )

    motor_smooth_penalty = (
        mpc_config.w_smooth_step
        * (
            first_motor_change**2
            + jnp.sum(motor_changes**2)
        )
    )

    fan_smooth_penalty = (
        mpc_config.w_smooth_duty
        * (
            first_fan_change**2
            + jnp.sum(fan_changes**2)
        )
    )

    return (
        jnp.sum(costs)
        + motor_smooth_penalty
        + fan_smooth_penalty
    )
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


def LBFGS_solve(
    u0, lu_bounds, state0, t_curr, U_delay0, fan_buffer0,
    U_cmd0, motor_cmd0, d_hat, tau_model
):
    
    lower_bounds = lu_bounds[0]
    upper_bounds = lu_bounds[1]
    
    u_init = jnp.clip(u0, lower_bounds, upper_bounds)
    
    sol = lbfgs_solver.run(
        u_init,
        state0=state0,
        t_curr=t_curr,
        U_delay0=U_delay0,
        fan_buffer0=fan_buffer0,
        U_cmd0=U_cmd0,
        motor_cmd0=motor_cmd0,
        d_hat=d_hat,
        tau_model=tau_model,
    )

    u = jnp.clip(sol.params, lower_bounds, upper_bounds)

    return u, sol.state.iter_num, sol.state.value

def LBFGSB_solve(
    u0, lu_bounds, state0, t_curr, U_delay0, fan_buffer0,
    U_cmd0, motor_cmd0, d_hat, tau_model
):
    lower_bounds = lu_bounds[0]
    upper_bounds = lu_bounds[1]

    u_init = jnp.clip(u0, lower_bounds, upper_bounds)

    sol = lbfgsb_solver.run(
        u_init,
        bounds=(lower_bounds, upper_bounds),
        state0=state0,
        t_curr=t_curr,
        U_delay0=U_delay0,
        fan_buffer0=fan_buffer0,
        U_cmd0=U_cmd0,
        motor_cmd0=motor_cmd0,
        d_hat=d_hat,
        tau_model=tau_model,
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
U_delay_list_list = []
iter_num_list_list = []
tau_twin_list_list = []
tau_fit_rmse_list_list = []

from concurrent.futures import ThreadPoolExecutor
def read_one(hx):
    return hx.get_raw_data(times=times_per_sample)
    
def read_one_init(hx):
    return hx.get_raw_data(times=100)

def make_control_guess(fan_duty):
    guess = np.empty(2 * ncontrol_tick_horizon, dtype=float)
    guess[0::2] = 0.0
    guess[1::2] = fan_duty
    return guess

lc_pool = None
try:
    t_r_prev_sim = 0.0

    U_cmd_curr = fan_initial
    motor_cmd_previous = 0.0
    u_guess = make_control_guess(U_cmd_curr)

    # Buffer fan init
    buffer_fan = deque([U_cmd_curr] * fan_buffer_length, maxlen=fan_buffer_length)
    U_delay = U_cmd_curr
    u_debug_list = []

    last_u_seq = u_guess.copy()
    k = 0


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
    print("Compiling and warming up MPC...")

    u_warm = jnp.asarray(
        make_control_guess(fan_initial),
        dtype=jnp.float32
    )

    state_warm = jnp.asarray(
        [0.0, 0.0, 0.0],
        dtype=jnp.float32
    )

    t_warm = jnp.asarray(0.0, dtype=jnp.float32)
    U_delay_warm = jnp.asarray(fan_initial, dtype=jnp.float32)

    fan_buffer_warm = jnp.full(
        (fan_buffer_length,),
        fan_initial,
        dtype=jnp.float32
    )

    U_cmd_warm = jnp.asarray(fan_initial, dtype=jnp.float32)
    motor_cmd_warm = jnp.asarray(0.0, dtype=jnp.float32)
    d_hat_warm = jnp.asarray(0.0, dtype=jnp.float32)
    tau_warm = jnp.asarray(tau_twin_initial, dtype=jnp.float32)

    u_seq_j, n_iter_j, cost_j = lfbgs_solve_jit(
        u_warm,
        lu_bounds_j,
        state_warm,
        t_warm,
        U_delay_warm,
        fan_buffer_warm,
        U_cmd_warm,
        motor_cmd_warm,
        d_hat_warm,
        tau_warm,
        )
    u_warm_result, n_iter_warm, cost_warm = lfbgsb_solve_jit(
        u_warm,
        lu_bounds_j,
        state_warm,
        t_warm,
        U_delay_warm,
        fan_buffer_warm,
        U_cmd_warm,
        motor_cmd_warm,
        d_hat_warm,
        tau_warm,
    )

    u_warm_result.block_until_ready()

    print(
        "MPC warm-up complete:",
        "control shape =", u_warm.shape,
        "buffer shape =", fan_buffer_warm.shape
    )
    
    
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
    
    dt_loop_list = [] # used to offset the time used by L_ref
    for ii in range(nrepeat):
        
        print('\n =============================================== Repetition {}/{} =============================================== \n'.format(ii+1,nrepeat))
        
        U_cmd_curr = fan_initial
        motor_cmd_previous = 0.0
        set_allfans(ser_fan,U_cmd_curr,sleepTime=0.1)
        print('Fans are on at {}%'.format(U_cmd_curr))
        
        print('We are at {} deg'.format(get_positionDegree(ser_encoder)-zero_pitch))
        setDelayMotor_arduino(ser_encoder, 100000)
        gotoPitchAngle_arduino(ser_encoder, 7)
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
        tau_list, tau_fit_rmse_list, d_hat_list, e_list = [],[],[],[]
        J_list = []
        U_delay_list = []
        it_in_ep = 0
        
        # Buffer fan reset
        buffer_fan = deque([U_cmd_curr] * fan_buffer_length, maxlen=fan_buffer_length)
        U_delay_initial = float(U_cmd_curr)
        U_delay = U_delay_initial
        tau_twin = float(tau_twin_initial)
        twin_measurements = []
        fan_command_events = [(0.0, float(U_cmd_curr))]
        
        # Guess reset
        u_guess = make_control_guess(U_cmd_curr)
        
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
                if len(dt_loop_list) >0:
                   t_curr_j     = jnp.array(tcurr + np.mean(dt_loop_list), dtype=jnp.float32)
                else:
                   t_curr_j     = jnp.array(tcurr, dtype=jnp.float32)
                U_delay_j    = jnp.array(U_delay, dtype=jnp.float32)
                fan_buffer_j = jnp.array(np.array(buffer_fan), dtype=jnp.float32)
                U_cmd_curr_j = jnp.array(U_cmd_curr, dtype=jnp.float32)
                motor_cmd_previous_j = jnp.array(motor_cmd_previous, dtype=jnp.float32)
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
                t_lift_end = time.perf_counter() - t0
                t_lift_sample = 0.5 * (
                    (start_time_lc - t0) + t_lift_end
                )
                print('LC thread dt',time.perf_counter() - start_time_lc)


                # Outlier filter
                L_raw_list.append(L_meas_k)
                print(L_meas_k)
                if remove_outlier_RT:
                    L_meas_k = np.median(L_meas_k)
                else:
                    L_meas_k = L_meas_k #np.mean(L_meas_k)
                # Identify tau from the median-filtered measurement before the
                # optional low-pass filter, whose lag would otherwise be
                # incorrectly absorbed into the fan time constant.
                L_twin_meas_k = float(L_meas_k)
                L_noFilter_list.append(L_meas_k)
                # LPF
                if not filter_initialized:
                    L_filtered = L_meas_k
                    filter_initialized = True
                else:
                    L_filtered += alpha * (L_meas_k - L_filtered)
                L_meas_k = L_filtered

                # Assimilate completed data before solving MPC. Commands are
                # timestamped when sent to the hardware, so replay remains
                # correct when the experimental loop period varies.
                twin_measurements.append((
                    float(t_lift_sample),
                    float(theta_w_curr),
                    L_twin_meas_k,
                ))
                tau_fit_rmse = np.nan
                if TWINNING_ON:
                    (
                        tau_candidate,
                        U_delay_at_sample,
                        fit_ok,
                        tau_fit_rmse,
                    ) = assimilate_tau_from_lift(
                        twin_measurements,
                        fan_command_events,
                        tau_twin,
                        U_delay_initial,
                    )
                    if fit_ok:
                        tau_twin = tau_candidate
                else:
                    U_delay_at_sample = replay_fan_at_measurements(
                        U_delay_initial,
                        tau_twin,
                        np.array([t_lift_sample]),
                        fan_command_events,
                    )[-1]

                # Advance from the lift timestamp to the MPC initialization
                # time; the applied command cannot change during acquisition.
                mpc_input_time = time.perf_counter() - t0
                U_delay = advance_first_order_fan(
                    U_delay_at_sample,
                    U_cmd_curr,
                    mpc_input_time - t_lift_sample,
                    tau_twin,
                )
                U_delay = float(np.clip(U_delay, fan_min, fan_max))
                U_delay_j = jnp.asarray(U_delay, dtype=jnp.float32)
                tau_twin_j = jnp.asarray(tau_twin, dtype=jnp.float32)

                L_model = fast_interp_jax(U_delay_at_sample, theta_w_curr)
                print('Meas:', L_meas_k,'Model:', L_model, 'Ref:', L_ref_jax(tcurr))
                e = L_meas_k - L_model
                d_hat = (1-K)*d_hat + K * e
                L_list.append(L_meas_k)
                Lmodel_list.append(L_model)
                d_hat_list.append(d_hat)
                e_list.append(e)
                U_delay_list.append(float(U_delay_at_sample))
                tau_list.append(float(tau_twin))
                tau_fit_rmse_list.append(float(tau_fit_rmse))
                
                L_ref_k = L_ref_np(tcurr)
                cost_k = cost_aero_jax(L_model, L_ref_k, theta_w_curr, U_cmd_curr)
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
                        U_delay_j,
                        fan_buffer_j,
                        U_cmd_curr_j,
                        motor_cmd_previous_j,
                        d_hat,
                        tau_twin_j,
                        )
                elif q_solver == "lbfgsd":
                    u_seq_j, n_iter_j, cost_j = lfbgsb_solve_jit(
                        u0_j,
                        lu_bounds_j,
                        state0_j,
                        t_curr_j,
                        U_delay_j,
                        fan_buffer_j,
                        U_cmd_curr_j,
                        motor_cmd_previous_j,
                        d_hat,
                        tau_twin_j,
                        )
                
                u_seq = np.array(u_seq_j)
                print('MPC dt',time.perf_counter() - start_time_mpc)
                last_u_seq = u_seq.copy()
                
                # convergence check
                n_iter = int(n_iter_j)
                iter_num_list.append(n_iter)
                cost_list.append(cost_j)
            else:
                u_seq = last_u_seq.copy()
                
            print('MPC iterations {}'.format(n_iter_j))
            u_motor_seq, U_fan_seq = unpack_controls(u_seq)
            pulse_command = int(np.clip(np.round(u_motor_seq[0]), umin, umax))
            U_cmd_new = float(int(round(np.clip(U_fan_seq[0], fan_min, fan_max))))

            # Apply the first optimized fan command to the hardware.
            if not np.isclose(U_cmd_new, U_cmd_curr):
                set_allfans_fast(ser_fan, U_cmd_new)
                command_apply_time = time.perf_counter() - t0
                U_cmd_curr = U_cmd_new
                fan_command_events.append((
                    float(command_apply_time),
                    float(U_cmd_curr),
                ))
            else:
                U_cmd_curr = U_cmd_new

            direction = int(np.sign(pulse_command))
            npulses = abs(pulse_command)
            
            u_apply = npulses
            
            t_before_pulses = time.perf_counter()
            for _ in range(npulses):
                moveOneStepWait_arduino(ser_encoder, -direction)
            
            
            theta_m_curr += npulses * direction * delta_theta
            motor_cmd_previous = pulse_command

            
            t_after_pulses = time.perf_counter()
            # Avoid taking measurement while the motor(s) are moving
            if sleep_after_control and (t_after_pulses -t_before_pulses)<0.9*npulses*delay_motor*2/(10**6):
               dtsup = 0.5*(npulses*delay_motor*2/(10**6) - (t_after_pulses -t_before_pulses))
               print('\n Sleeping after sending action\n',npulses*delay_motor*2/(10**6) ,(t_after_pulses -t_before_pulses), dtsup)
               time.sleep(dtsup)
            
            #### Bookeeping
            # Preserve the sign of the motor command in the saved data.
            u_list.append([pulse_command, U_cmd_curr])
            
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
            


            if np.abs(angle_list[-1]) > 17:
                print('STOPPING',angle_list[-1])
                break; 

            #stop_flag = True 

            if MPC_ON:
                # One interleaved motor/fan control pair was applied.
                shift = 2 * NB_ACT_APPLIED
                u_guess[:-shift] = u_seq[shift:]
                u_guess[-2] = 0.0
                u_guess[-1] = u_seq[-1]


            # The effective fan state is reconstructed from timestamped command
            # events at the next measurement. The short buffer remains only for
            # the optional pure-delay part of the MPC fan model.
            buffer_fan.append(float(U_cmd_curr))

            tcurr_prev = tcurr
            tcurr = time.perf_counter() - t0
            
            # Enforce the control period when computation is faster than the
            # configured 200 ms. If it overruns, continue immediately and report it.
            iteration_elapsed = time.perf_counter() - iteration_start
            if it_in_ep>0:
               dt_loop_list.append(iteration_elapsed)
            it_in_ep += 1
            remaining = mpc_config.dT_sc_control - iteration_elapsed
            # if remaining > 0:
            #     time.sleep(remaining)
            if remaining <0:
                print(
                    'WARNING: control-period overrun by {:.4f} s'.format(
                        -remaining
                    )
                )
                
                
                
        #### Identification 
        
        #print('Tau used',tau_list)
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
        U_delay_list_list.append(U_delay_list)
        iter_num_list_list.append(iter_num_list)
        tau_twin_list_list.append(tau_list)
        tau_fit_rmse_list_list.append(tau_fit_rmse_list)
        print("--- %s seconds ---" % (tcurr))

except KeyboardInterrupt:
    print('Switching off smoothly the fans')	
    stop_smoothfan(ser_fan, U_cmd_curr)
    print("Interrupted by user (Ctrl+C). Saving what we have...")

except Exception as e:
    print('Switching off smoothly the fans')	
    stop_smoothfan(ser_fan, U_cmd_curr)
    print(f"Exception occurred: {e}. Saving what we have...")
    raise  # optional: re-raise so you still see the traceback
    
finally:
    if lc_pool is not None:
        lc_pool.shutdown(wait=True)
    
    print('Switching off smoothly the fans')	
    stop_smoothfan(ser_fan, U_cmd_curr)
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
    U_delay_list_list = np.array(U_delay_list_list,dtype=object)
    iter_num_list_list = np.array(iter_num_list_list,dtype=object)
    tau_twin_list_list = np.array(tau_twin_list_list,dtype=object)
    tau_fit_rmse_list_list = np.array(tau_fit_rmse_list_list,dtype=object)

    print('the end')
    
    if save_var:

       # Save results in a folder identified by the MPC parameters
       save_folder = os.path.join(folder_out,f"th{horizon_time}_nMPC{max_iter}_wa{w_alpha}_tau{tau_real}/")

       os.makedirs(save_folder, exist_ok=True)
       
       print(f"Saving results to: {save_folder}")
       
       np.save(save_folder+'L_n{}_{}.npy'.format(nrepeat,test_name),L_list_list)
       np.save(save_folder+'LnoFilter_n{}_{}.npy'.format(nrepeat,test_name),L_noFilter_list_list)
       np.save(save_folder+'LnoFilter2_n{}_{}.npy'.format(nrepeat,test_name),L_noFilter2_list_list)
       np.save(save_folder+'Lraw_n{}_{}.npy'.format(nrepeat,test_name),L_raw_list_list)
       np.save(save_folder+'Lmodel_n{}_{}.npy'.format(nrepeat,test_name),Lmodel_list_list)
       np.save(save_folder+'a_n{}_{}.npy'.format(nrepeat,test_name),angle_list_list)
       np.save(save_folder+'ad_n{}_{}.npy'.format(nrepeat,test_name),angle_dot_list_list)
       np.save(save_folder+'amot_n{}_{}.npy'.format(nrepeat,test_name),angle_mot_list_list)
       np.save(save_folder+'t_n{}_{}.npy'.format(nrepeat,test_name),t_list_list)
       np.save(save_folder+'u_n{}_{}.npy'.format(nrepeat,test_name),u_list_list)
       np.save(save_folder+'dhat_n{}_{}.npy'.format(nrepeat,test_name),d_hat_list_list)
       np.save(save_folder+'e_n{}_{}.npy'.format(nrepeat,test_name),e_list_list)
       np.save(save_folder+'X_n{}_{}.npy'.format(nrepeat,test_name),X_test_mat.T)
       np.save(save_folder+'Xno_n{}_{}.npy'.format(nrepeat,test_name),X_test_mat_noOutlier.T)
       np.save(save_folder+'J_n{}_{}.npy'.format(nrepeat,test_name),J_list_list)
       np.save(save_folder+'Udelay_n{}_{}.npy'.format(nrepeat,test_name),U_delay_list_list)
       np.save(save_folder+'MPCiterations_n{}_{}.npy'.format(nrepeat,test_name),iter_num_list_list)
       np.save(save_folder+'tauTwin_n{}_{}.npy'.format(nrepeat,test_name),tau_twin_list_list)
       np.save(save_folder+'tauFitRMSE_n{}_{}.npy'.format(nrepeat,test_name),tau_fit_rmse_list_list)
    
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

    # Online fan time-constant estimate for every completed run.
    fig_tau, (ax_tau, ax_tau_rmse) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True
    )
    for t_run, tau_run, rmse_run in zip(
        t_list_list,
        tau_twin_list_list,
        tau_fit_rmse_list_list,
    ):
        t_run = np.asarray(t_run, dtype=float)
        tau_run = np.asarray(tau_run, dtype=float)
        rmse_run = np.asarray(rmse_run, dtype=float)
        n_tau = min(t_run.size, tau_run.size)
        n_rmse = min(t_run.size, rmse_run.size)
        if n_tau:
            ax_tau.plot(t_run[:n_tau], tau_run[:n_tau], alpha=0.65)
        if n_rmse:
            ax_tau_rmse.plot(t_run[:n_rmse], rmse_run[:n_rmse], alpha=0.65)

    ax_tau.set_ylabel(r'$\tau_{twin}$ (s)')
    ax_tau.set_title('Online fan time-constant identification')
    ax_tau.grid(True)
    ax_tau_rmse.set_xlabel('Time (s)')
    ax_tau_rmse.set_ylabel('Dynamic lift RMSE (g)')
    ax_tau_rmse.grid(True)
    fig_tau.tight_layout()
    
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
    plt.step(t_list, u_list[:, 1], where='post', label='commanded duty')
    if len(U_delay_list) == len(t_list):
        plt.plot(t_list, U_delay_list, label='estimated effective duty')
    plt.ylabel('U')
    plt.xlabel('Time [s]')
    plt.legend()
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
