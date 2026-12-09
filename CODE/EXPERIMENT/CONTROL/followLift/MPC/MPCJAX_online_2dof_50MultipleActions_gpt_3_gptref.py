import os
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from threading import Lock
import json

import joblib
import matplotlib  # TAG A
if not os.environ.get('DISPLAY'):  # TAG B
    matplotlib.use('Agg')  # TAG B
import matplotlib.pyplot as plt
import numpy as np
def save_open_figures(out_dir, prefix):  # TAG A
    """Save all open figures as JPG in out_dir, then close them."""  # TAG A
    out_dir = Path(out_dir)  # TAG A
    out_dir.mkdir(parents=True, exist_ok=True)  # TAG A
    for num in plt.get_fignums():  # TAG A
        fname = out_dir / f'{prefix}_fig{num:02d}.jpg'  # TAG A
        plt.figure(num).savefig(fname, dpi=150)  # TAG A
        print(f'Figure saved: {fname}')  # TAG A
    if matplotlib.get_backend().lower() != 'agg':  # TAG B
        plt.show()  # TAG B
    plt.close('all')  # TAG A
import serial

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", False)
#jax.config.update("jax_disable_jit", True)


from jaxopt import LBFGS, LBFGSB

CODE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE_DIR))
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

from experiment_twin import initial_polar, fit_polar, fit_wing
from twin_acquisition import EncoderRecorder, effective_duty_at

#### INPUTS
test_name = 'MPC_fan_short_valley_then_ascent'
cal_nb = 1
basis_type = 'lc_reduced'
reference_case = "original" # lift to be followed: orginal: used functions from the reference_lift file. short_valley_then_ascent: used the functions defined in this file

# Path shortcuts
HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[2]

from reference_lift import (
    L_ref_np as _original_L_ref_np,
    L_ref_jax as _original_L_ref_jax,
)


# Discretised control action table 
action_dir = jnp.array([-1,-1,-1,-1,-1,-1,-1,0,1,1,1,1,1,1,1]) # pulses
action_n   = jnp.array([20,15,10,7,5,2,1,0,1,2,5,7,10,15,20]) # number of pulses

zero_ind_table = 3


#%% Config

# Include Serial port, LC and stepper motor
times_per_sample = 5
hardware_config = SimpleNamespace(
    encoder_port="/dev/ttyUSB1", fan_port="/dev/ttyUSB0",
    motor_resolution=1600, motor_tolerance_steps=1, motor_delay_us=1000,
    load_cell_count=8, load_cell_channel='A', load_cell_gain=128)

delta_theta = np.deg2rad(360/hardware_config.motor_resolution)
delta_theta_j = jnp.array(delta_theta)
tolerance_motor = hardware_config.motor_tolerance_steps*delta_theta
delay_motor = hardware_config.motor_delay_us


nlc = hardware_config.load_cell_count


# Include everything needed related to MPC sim
save_var = True
twin_enabled = True
encoder_period = 0.005  # target 200 Hz; actual timestamps determine fit eligibility
initial_twin_file = None  # optional path to a previous run's twin_model.npz

# Run the same experiment with, for example, 0.5, 1.6 and 3.5 s.  The new
# reference below contains a low-lift interval shorter than the 1.6 s fan time
# constant.  A short-horizon controller will tend to chase that interval,
# whereas a long-horizon controller can preserve fan speed for the next rise.
horizon_time = 1.5
safety_margin = 20
tf            = 15
max_iter      = 60  # mpc solver
tolerance = 1e-3
dT_sc_control = 0.2 # estimated control period (to be adapted based on the MPC and LC settings)
nrepeat       = 5  # number of time MPC exp is repeated
fan_min = 30.0
fan_max = 50.0
fan_initial = 40.0
fan_nominal = 40.0
w_smooth_duty = 0 #0.1
w_U = 0.01 #0.1
w_alpha = 0.1 #5 #0.5: fan are at constant, maximum velocity
w_smooth_step = 0
lift_error_scaling = 30
alpha_min = np.deg2rad(-15)
alpha_max = np.deg2rad(15)


# Reference used to expose the value of prediction.  "original" restores the
# reference imported from reference_lift.py without requiring any other edits.


reference_lift_base = 50.0
reference_lift_low = 30.0
reference_lift_high = 58.0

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
        + (reference_lift_low - reference_lift_base) * descent
        + (reference_lift_high - reference_lift_low) * ascent
        + (reference_lift_base - reference_lift_high) * return_to_base
    )


def _horizon_sensitive_reference_jax(t):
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

sleep_after_control = False

umin = -np.max(action_n)
umax = np.max(action_n)
mpc_config  = SimpleNamespace(model_dt=0.005, final_time = tf, dT_sc_control=dT_sc_control, max_iter = max_iter, repetitions=nrepeat,
fan_min=fan_min,fan_max=fan_max,w_smooth_duty=w_smooth_duty,w_U=w_U,w_alpha=w_alpha,w_smooth_step=w_smooth_step, motor_min = umin, motor_max = umax,tolerance=tolerance)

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
mpc_config.ncontrol_horizon = ncontrol_horizon
mpc_config.ncontrol_tick_horizon = ncontrol_tick_horizon
mpc_config.lower_bounds = jnp.asarray(np.tile([umin, fan_min], ncontrol_tick_horizon))
mpc_config.upper_bounds = jnp.asarray(np.tile([umax, fan_max], ncontrol_tick_horizon))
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
CALIBRATION_NUM_w = cal_nb
CALIBRATION_NUM_p = cal_nb
folder_out = str(HERE / 'output' )
path_config = SimpleNamespace(
    folder_polar=str(CODE_ROOT /  'CALIBRATION/data/polar/' / f'polar_{CALIBRATION_NUM_p}') + '/',
    folder_weight=str(CODE_ROOT / 'CALIBRATION/data' / 'weight_output' / f'CALIBRATION_{CALIBRATION_NUM_w}') + '/',
    zero_encoder=str(CODE_ROOT / 'TOOLBOX/ZERO_ENCODER'))
folder_polar  = path_config.folder_polar
folder_weight = path_config.folder_weight  + basis_type + '/'


# Coarsely identified from step responses
zeta_opt = 0.029
wn_opt = 109.44
b1_opt = -5.12
wing_coeff = np.array([wn_opt**2, 2*zeta_opt*wn_opt, wn_opt**2, b1_opt])
print('Initial [a0, a1, b0, b1]:', wing_coeff)
# Coarsely identified from step responses
duty_fan_step     = [10,20]
tau_fan_duty_step = [1.1,1.3]
tau_real = 1.6
tau_real_jnp = jnp.array(tau_real)
tau_poly_coeff    = np.polyfit(duty_fan_step, tau_fan_duty_step, deg=1)
tau_poly_coeff_j  = jnp.array(tau_poly_coeff)
fan_dead_time = 0.0  # set to the identified pure fan delay [s], if any
fan_delay_steps = int(round(fan_dead_time / mpc_config.model_dt))
fan_buffer_length = max(fan_delay_steps + 1, 2)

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

polar_coeff = initial_polar(pitchAngle_rad, duty_cycle_list_noZero, Lift_list_off)
if initial_twin_file is not None:
    with np.load(initial_twin_file, allow_pickle=False) as saved_twin:
        polar_coeff = saved_twin['polar_coeff'].astype(float)
        wing_coeff = saved_twin['wing_coeff'].astype(float)
    if (polar_coeff.shape != (6,) or wing_coeff.shape != (4,)
            or not np.all(np.isfinite(np.r_[polar_coeff, wing_coeff]))
            or np.any(wing_coeff[:3] <= 0)
            or mpc_config.model_dt**2 * wing_coeff[0] + 2*mpc_config.model_dt*wing_coeff[1] >= 4):
        raise ValueError('Invalid initial twin coefficients or unstable MPC discretization')
# Explicit JAX input: six polar coefficients, four wing coefficients, trim angle.
model_j = jnp.asarray(np.r_[polar_coeff, wing_coeff, 0.0], dtype=jnp.float32)

########### MPC lib ############################
def unpack_step_action(motor_cmd):
    direction = action_dir[motor_cmd]
    npulses   = action_n[motor_cmd]
    return direction, npulses

def cost_aero_jax(L, L_ref_val, alpha, U):
    c1 = ((L - L_ref_val)/lift_error_scaling) ** 2
    c2 = mpc_config.w_alpha * (alpha / np.deg2rad(15))**2
    U_scaled = (U - fan_min) / (fan_max - fan_min)
    c3 = mpc_config.w_U * U_scaled

    angle_violation = jnp.maximum(jnp.abs(alpha) - alpha_max, 0.0)
    return c1 + c2 + c3 + 1e4 * angle_violation**2
    
def fast_interp_jax(U, theta, model):
    """Local empirical lift polar, in the calibration's gram-force units."""
    x = jnp.clip(theta, alpha_min, alpha_max) / np.deg2rad(15.0)
    z = (jnp.clip(U, fan_min, fan_max) - 40.0) / 10.0
    return jnp.dot(jnp.array([1.0, x, x*x, z, x*z, z*z]), model[:6])


def predict_dynamics(state, motor_step, model):
    theta_w, theta_w_dot, theta_m = state
    a0, a1, b0, b1 = model[6:10]
    theta_trim = model[10]
    dt = mpc_config.model_dt
    theta_m_next = theta_m + motor_step * delta_theta_j
    theta_m_dot = (theta_m_next - theta_m) / dt
    theta_w_ddot = (-a1*theta_w_dot - a0*(theta_w-theta_trim)
                    + b1*theta_m_dot + b0*theta_m_next)
    theta_w_dot_next = theta_w_dot + theta_w_ddot * dt
    theta_w_next = theta_w + theta_w_dot_next * dt
    return jnp.array([theta_w_next, theta_w_dot_next, theta_m_next])


def update_fan_delay_jax(U_cmd, U_delay_prev, fan_buffer):
    """
    fan_buffer: shape (n_delay,) containing oldest->newest delayed commands
    """
   
    dt_control_j =  mpc_config.model_dt
    fan_buffer_next = jnp.concatenate([fan_buffer[1:], jnp.array([U_cmd])])
    u_del = fan_buffer_next[0] if fan_delay_steps > 0 else U_cmd
        
    # ~ tau = tau_fan_jax(jnp.abs(u_del-fan_buffer_next[-2])) # tau_ref_jnp
    # ~ tau = jnp.maximum(tau, dt_control_j)
    tau = tau_real_jnp
    U_delay_next = dt_control_j * (u_del - U_delay_prev) / tau + U_delay_prev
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
    model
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
            motor_step,
            model
        )

        tk_next = (
            tk + mpc_config.model_dt
        )

        # Fan delay and first-order dynamics.
        U_delay_next, fan_buffer_next = (
            update_fan_delay_jax(
                U_cmd_next,
                U_delay_curr,
                fan_buffer_curr
            )
        )

        theta_w_next = state_next[0]

        # The aerodynamic model must use the predicted delayed fan duty,
        # not the constant minimum fan duty.
        L_model = fast_interp_jax(
            U_delay_next,
            theta_w_next,
            model
        )

        L = L_model #+ d_hat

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


def LBFGS_solve(u0,lu_bounds,state0,t_curr,U_delay0,fan_buffer0,U_cmd0,motor_cmd0,d_hat,model):
    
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
        model=model,
    )

    u = jnp.clip(sol.params, lower_bounds, upper_bounds)

    return u, sol.state.iter_num, sol.state.value

def LBFGSB_solve(u0,lu_bounds,state0,t_curr,U_delay0,fan_buffer0,U_cmd0,motor_cmd0,d_hat,model):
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
        model=model,
    )

    u = jnp.clip(sol.params, lower_bounds, upper_bounds)

    return u, sol.state.iter_num, sol.state.value


lfbgs_solve_jit              = jax.jit(LBFGS_solve)
lfbgsb_solve_jit              = jax.jit(LBFGSB_solve)

#%% Other
nameZero      = 'zeroEncoder.npy'
zero_pitch = float(np.asarray(np.load(path_config.zero_encoder + '/' + nameZero)).item())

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


serial_lock = Lock()
recorder = None
ser_encoder = ser_fan = None
run_dir = None
run_saved = True


def read_encoder_rad():
    """One bounded request; the recorder and motor share serial_lock."""
    ser_encoder.write(b'P\n')
    raw = ser_encoder.readline().decode('utf-8').strip()
    # Same two-character response prefix and 14-bit scale as ENCODER.encoder.
    count = int(raw[2:])
    if not 0 <= count <= 16383:
        raise ValueError('Invalid absolute encoder count')
    degrees = count / 16383.0 * 360.0 - 180.0
    return np.deg2rad(float(substract_zeroPitch(degrees, zero_pitch)))


def fan_state_at(t):
    return float(effective_duty_at(t, fan_t, fan_duty, tau_real, fan_dead_time))


def save_twin_run(completed, stop_reason):
    """Save numeric raw logs first, then update only from a completed run."""
    global polar_coeff, wing_coeff, run_saved
    data = recorder.snapshot(check=False)
    # Re-align after acquisition has ended, so every complete force interval
    # can be bracketed. Do not pair pre-action force with post-action pitch.
    et, ea = data['encoder_t'], data['encoder_theta']
    for i, (mid, duration) in enumerate(zip(force_t, force_duration)):
        start, end = mid-duration/2, mid+duration/2
        if len(et) < 2 or start < et[0] or end > et[-1]:
            force_theta[i], force_theta_span[i] = np.nan, np.inf
            continue
        knots = np.r_[start, et[(et > start) & (et < end)], end]
        angles = np.interp(knots, et, ea)
        force_theta[i] = float(np.sum(np.diff(knots)*(angles[:-1]+angles[1:])/2)/duration)
        force_theta_span[i] = float(np.ptp(angles))
        force_lift[i] = force_raw_lift[i] - float(L_interp_noFlow(np.rad2deg(force_theta[i])))
    np.savez(run_dir / 'twin_samples.npz', **data,
             motor_t=np.asarray(motor_t), motor_angle=np.asarray(motor_angle),
             motor_duration=np.asarray(motor_duration),
             fan_t=np.asarray(fan_t), fan_duty=np.asarray(fan_duty),
             force_t=np.asarray(force_t), force_duration=np.asarray(force_duration),
             force_theta=np.asarray(force_theta), force_theta_span=np.asarray(force_theta_span),
             lift=np.asarray(force_lift), raw_calibrated_lift=np.asarray(force_raw_lift),
             effective_duty=np.asarray(force_duty), effective_duty_span=np.asarray(force_duty_span),
             polar_before=polar_coeff, wing_before=wing_coeff)
    rejected = {'accepted': False, 'reason': stop_reason}
    polar_report, wing_report = rejected.copy(), rejected.copy()
    if completed and twin_enabled:
        # Quasi-steady lift polar: reject force batches spanning fast wing motion.
        good = np.asarray(force_theta_span) <= np.deg2rad(0.5)
        good &= np.asarray(force_duty_span) <= 1.0
        good &= np.isfinite(force_theta) & np.isfinite(force_lift) & np.isfinite(force_duty)
        good &= np.abs(force_theta) <= alpha_max
        polar_coeff, polar_report = fit_polar(
            np.asarray(force_theta)[good], np.asarray(force_duty)[good],
            np.asarray(force_lift)[good], polar_coeff)
        # Pulse acknowledgement gives a timing interval, not hardware timing.
        timing_limit = 2*np.pi / np.sqrt(wing_coeff[0]) / 10.0
        if (max(motor_duration, default=0.0) > timing_limit
                or np.max(data['query_duration'], initial=0.0) > timing_limit):
            wing_report = {'accepted': False, 'reason': 'Serial timing uncertainty too large for wing bandwidth'}
        else:
            wing_coeff, wing_report = fit_wing(
                data['encoder_t'], data['encoder_theta'], motor_t, motor_angle,
                wing_coeff, model_dt=mpc_config.model_dt)
    np.savez(run_dir / 'twin_model.npz', polar_coeff=polar_coeff, wing_coeff=wing_coeff)
    report = {'completed': bool(completed), 'stop_reason': stop_reason,
              'polar': polar_report, 'wing': wing_report,
              'polar_order': ['1', 'x', 'x^2', 'z', 'x*z', 'z^2'],
              'wing_order': ['a0', 'a1', 'b0', 'b1'],
              'theta_trim_rad': theta_trim, 'fan_tau_s': tau_real,
              'fan_dead_time_s': fan_dead_time, 'model_dt_s': mpc_config.model_dt,
              'encoder_target_period_s': encoder_period,
              'reference_case': reference_case, 'force_unit': 'gram-force'}
    (run_dir / 'twin_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('After-run polar fit:', polar_report)
    print('After-run wing fit:', wing_report)
    run_saved = True

lc_pool = None
try:
    ser_encoder = serial.Serial(hardware_config.encoder_port, 115200, timeout=0.1)
    ser_fan = serial.Serial(hardware_config.fan_port, 115200, timeout=1)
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
        model_j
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
        model_j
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
        gotoPitchAngle_arduino(ser_encoder, zero_pitch + 8)
        setDelayMotor_arduino(ser_encoder, delay_motor)

        # Take some rest
        nsec = max(2.0, 5*tau_real)  # steady fan initial state for lag replay
        print('Sleep for {} s'.format(nsec))
        time.sleep(nsec)
        
        theta_deg = get_positionDegree(ser_encoder)-zero_pitch
        print('We\'ll restart from {} deg'.format(theta_deg))
        
        #%% Plant state
        # =========================
        theta_w_curr = np.deg2rad(theta_deg)
        theta_w_dot  = 0.0
        theta_trim = theta_w_curr
        theta_m_curr = 0.0  # commanded motor displacement from settled trim
        model_j = jnp.asarray(np.r_[polar_coeff, wing_coeff, theta_trim], dtype=jnp.float32)
        
        # Reset bookeeping
        u_list, t_list, angle_list,angle_dot_list, angle_mot_list          = [], [], [], [], []
        iter_num_list,cost_list                            = [], []
        L_list, Lmodel_list, L_noFilter_list, L_raw_list, L_noFilter2_list = [],[],[],[],[]
        tau_list,d_hat_list, e_list = [],[],[]
        J_list = []
        U_delay_list = []
        it_in_ep = 0
        
        # Buffer fan reset
        buffer_fan = deque([U_cmd_curr] * fan_buffer_length, maxlen=fan_buffer_length)
        U_delay = U_cmd_curr
        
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
        motor_t, motor_angle, motor_duration = [0.0], [0.0], []
        fan_t, fan_duty = [0.0], [U_cmd_curr]
        force_t, force_duration, force_theta, force_theta_span = [], [], [], []
        force_lift, force_raw_lift, force_duty, force_duty_span = [], [], [], []
        angle_time_list = []
        run_dir = Path(folder_out) / f'run_{ii+1:03d}'
        run_dir.mkdir(parents=True, exist_ok=True)
        run_saved = False
        run_completed = True
        recorder = EncoderRecorder(read_encoder_rad, serial_lock, period=encoder_period)
        recorder.start(t0)
        # Acquire a settled initial value before the first force batch/action.
        time.sleep(2*encoder_period)
        recorder.check()

        while tcurr < tf:

            print(tcurr)
            iteration_start = time.perf_counter()
            recorder.check()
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
                end_time_lc = time.perf_counter()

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
                t_lift_sample = 0.5*(start_time_lc + end_time_lc) - t0
                force_angle = recorder.mean_angle(start_time_lc-t0, end_time_lc-t0)
                sample_data = recorder.snapshot()
                inside = ((sample_data['encoder_t'] >= start_time_lc-t0)
                          & (sample_data['encoder_t'] <= end_time_lc-t0))
                angle_span = (np.ptp(sample_data['encoder_theta'][inside])
                              if np.count_nonzero(inside) >= 2 else np.inf)
                tare_angle = force_angle if np.isfinite(force_angle) else theta_w_curr
                L_meas_k = LD_i[ind_lift,:] - L_interp_noFlow(np.rad2deg(tare_angle))
                U_delay = fan_state_at(time.perf_counter()-t0)
                force_t.append(t_lift_sample)
                force_duration.append(end_time_lc-start_time_lc)
                force_theta.append(force_angle)
                force_theta_span.append(angle_span)
                force_lift.append(float(np.median(L_meas_k)))  # before temporal LPF
                force_raw_lift.append(float(np.median(LD_i[ind_lift, :])))
                force_duty.append(fan_state_at(t_lift_sample))
                force_duty_span.append(abs(fan_state_at(end_time_lc-t0)-fan_state_at(start_time_lc-t0)))
                # Initialize this MPC solve from the most recent measured state.
                _, theta_w_curr = recorder.latest()
                if sample_data['encoder_t'].size >= 5:
                    ts = sample_data['encoder_t'][-5:]
                    ys = sample_data['encoder_theta'][-5:]
                    theta_w_dot = float(np.polyfit(ts-ts[-1], ys, 1)[0])
                state0_j = jnp.array([theta_w_curr, theta_w_dot, theta_m_curr], dtype=jnp.float32)
                t_curr_j = jnp.array(time.perf_counter()-t0, dtype=jnp.float32)
                U_delay_j = jnp.array(U_delay, dtype=jnp.float32)
                # Reconstruct commanded duty history for the MPC delay buffer.
                history_t = float(t_curr_j) - np.arange(fan_buffer_length-1, -1, -1)*mpc_config.model_dt
                history_i = np.maximum(np.searchsorted(fan_t, history_t, side='right')-1, 0)
                fan_buffer_j = jnp.asarray(np.asarray(fan_duty)[history_i], dtype=jnp.float32)
                print('LC thread dt',time.perf_counter() - start_time_lc)


                # Outlier filter
                L_raw_list.append(L_meas_k)
                print(L_meas_k)
                if remove_outlier_RT:
                    L_meas_k = np.median(L_meas_k)
                else:
                    L_meas_k = np.mean(L_meas_k)
                L_noFilter_list.append(L_meas_k)
                # LPF
                if not filter_initialized:
                    L_filtered = L_meas_k
                    filter_initialized = True
                else:
                    L_filtered += alpha * (L_meas_k - L_filtered)
                L_meas_k = L_filtered
                L_model  = fast_interp_jax(U_delay, theta_w_curr, model_j)
                print('Meas:', L_meas_k,'Model:', L_model, 'Ref:', L_ref_jax(tcurr))
                e = L_meas_k - L_model
                d_hat = (1-K)*d_hat + K * e
                L_list.append(L_meas_k)
                Lmodel_list.append(L_model)
                d_hat_list.append(d_hat)
                e_list.append(e)
                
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
                        model_j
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
                        model_j,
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
                fan_start = time.perf_counter()-t0
                set_allfans_fast(ser_fan, U_cmd_new)
                fan_t.append(0.5*(fan_start + time.perf_counter()-t0))
                fan_duty.append(U_cmd_new)
            U_cmd_curr = U_cmd_new

            direction = int(np.sign(pulse_command))
            npulses = abs(pulse_command)
            
            u_apply = npulses
            
            t_before_pulses = time.perf_counter()
            for _ in range(npulses):
                recorder.check()
                with serial_lock:
                    pulse_start = time.perf_counter()-t0
                    moveOneStepWait_arduino(ser_encoder, -direction)
                    pulse_end = time.perf_counter()-t0
                theta_m_curr += direction * delta_theta
                motor_t.append(0.5*(pulse_start+pulse_end))
                motor_angle.append(theta_m_curr)
                motor_duration.append(pulse_end-pulse_start)
            
            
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
            # The recorder owns encoder reads while this run is active.
            angle_measurement_time, theta_w_curr = recorder.latest()
            angle_list.append(np.rad2deg(theta_w_curr))
            angle_time_list.append(angle_measurement_time)
            t_list.append(t_lift_sample)
            angle_mot_list.append(np.rad2deg(theta_m_curr))
            samples = recorder.snapshot()
            ts = samples['encoder_t'][-5:]
            ys = samples['encoder_theta'][-5:]
            theta_w_dot = float(np.polyfit(ts-ts[-1], ys, 1)[0]) if ts.size >= 2 else 0.0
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
                run_completed = False
                break

            #stop_flag = True 

            if MPC_ON:
                # One interleaved motor/fan control pair was applied.
                shift = 2 * NB_ACT_APPLIED
                u_guess[:-shift] = u_seq[shift:]
                u_guess[-2] = 0.0
                u_guess[-1] = u_seq[-1]


            # Exact replay includes load-cell reads, solve time, pulses and idle time.
            U_delay = fan_state_at(time.perf_counter()-t0)
            U_delay_list.append(U_delay)

            tcurr_prev = tcurr
            tcurr = time.perf_counter() - t0
            
            # Enforce the control period when computation is faster than the
            # configured 200 ms. If it overruns, continue immediately and report it.
            iteration_elapsed = time.perf_counter() - iteration_start
            if it_in_ep>0:
               dt_loop_list.append(iteration_elapsed)
            it_in_ep += 1
            remaining = mpc_config.dT_sc_control - iteration_elapsed
            if remaining > 0:
                time.sleep(remaining)
            if remaining <0:
                print(
                    'WARNING: control-period overrun by {:.4f} s'.format(
                        -remaining
                    )
                )
        recorder.stop()
        save_twin_run(run_completed, 'completed' if run_completed else 'pitch limit stop')
        np.save(run_dir / 'angle_t.npy', np.asarray(angle_time_list))
        if not run_completed:
            stop_smoothfan(ser_fan, U_cmd_curr)
            stop_fan(ser_fan)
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
        print("--- %s seconds ---" % (tcurr))
        if not run_completed:
            break

except KeyboardInterrupt:
    print("Interrupted by user (Ctrl+C). Saving acquired samples without fitting.")

except Exception as e:
    print(f"Experiment failed: {e}. Saving acquired samples without fitting.")
    raise

finally:
    # Stop the sampler before touching the shared encoder port or saving its log.
    try:
        if recorder is not None:
            recorder.stop()
    finally:
        if ser_fan is not None:
            try:
                stop_smoothfan(ser_fan, U_cmd_curr)
            finally:
                stop_fan(ser_fan)
                ser_fan.close()
        if ser_encoder is not None:
            ser_encoder.close()
        if lc_pool is not None:
            lc_pool.shutdown(wait=True)
        if not run_saved and recorder is not None:
            save_twin_run(False, 'interrupted or failed')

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

    print('the end')
    
    if save_var:
       # Save results in a folder identified by the MPC parameters
       save_folder = os.path.join(
           folder_out,
           f"{reference_case}_stepminmax{umin}{umax}_th{horizon_time}_nMPC{max_iter}_"
           f"tol{tolerance}_wa{w_alpha}_wU{w_U}_tau{tau_real}/",
       )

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
    
    #### Load cell
    FIG_DIR = save_folder if save_var else folder_out  # TAG A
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
    
    plt.figure()
    for i in range(len(u_list_list)):
       plt.plot(np.array(u_list_list[i])[:,1])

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
    save_open_figures(FIG_DIR, 'runs')  # TAG A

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
    save_open_figures(FIG_DIR, 'summary')  # TAG A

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
    save_open_figures(FIG_DIR, 'alpha')  # TAG A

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
