"""Preserved pre-twinning follow-lift MPC simulation driver.

This is the previous simulation implementation kept for comparison. It uses
its original fixed model and has no online twin fitting.
"""
import os
import sys
import time
from collections import deque

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

import jax
import jax.numpy as jnp

from jaxopt import LBFGS, LBFGSB, ScipyMinimize, ProjectedGradient

from reference_lift import L_ref_np, L_ref_jax

#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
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
jax.config.update("jax_enable_x64", False)
#jax.config.update("jax_disable_jit", True)

folder_out = './OFFLINE_data/SIM/'
save_flag = False


#%% Simulation parameters
# =========================
Tf = 15.0
dt = 0.005
dt_control = 0.005
dT_sampling = 0.01

t = np.linspace(0, Tf, int(Tf / dt))

# Multi-step motor commands, matching the experimental testbench.  The MPC
# optimizes a signed pulse count and the plant executes at most one pulse per
# model timestep.
action_dir = np.array([-1, -1, -1, -1, -1, -1, -1, 0,
                       1,  1,  1,  1,  1,  1,  1], dtype=np.int32)
action_n = np.array([20, 15, 10, 7, 5, 2, 1, 0,
                     1,  2,  5, 7, 10, 15, 20], dtype=np.int32)
u_min, u_max = -float(np.max(action_n)), float(np.max(action_n))
U_min, U_max = 30.0, 50.0

w_alpha = 0.5 #0.05# 5.0
w_U = 0 #0.05 #0.001
w_smooth_cost_step = 0 #1
w_smooth_cost_duty = 0 #5

#%% Lift polar
# =========================
CALIBRATION_NUM_w = 37
CALIBRATION_NUM_p = 37


folder_polar = '../calibration_data/polar_{}/'.format(CALIBRATION_NUM_p)
folder_weight = '../calibration_data/weight_output/CALIBRATION_{}/'.format(CALIBRATION_NUM_w)

#duty_cycle_list = [0, 30, 32.5, 35, 37.5, 40, 42.5, 45, 47.5, 50]
duty_cycle_list = [0, 30, 35, 40, 45, 50]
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

plt.figure()
plt.plot(pitchAngle, Lift_list[0, :])
plt.plot(pitchAngle, Lift_list[1, :])
plt.plot(pitchAngle, Lift_list[2, :])


# Convert interpolation data to JAX arrays once
U_grid_jax = jnp.array(duty_cycle_list_noZero)
theta_grid_jax = jnp.array(pitchAngle_rad)
Lift_table_jax = jnp.array(Lift_list)

#%% Dynamic parameters
# =========================
zeta_opt = 0.029
wn_opt = 109.44
b1_opt = -5.12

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
dt_j = jnp.array(dt)
dt_control_j = jnp.array(dt_control)
delta_theta_j = jnp.array(delta_theta)

#%% Plant state
# =========================
theta_w_curr = 0.0
theta_w_dot = 0.0
theta_m_curr = 0.0

#%% Fan delay
# =========================


#tau_fan_interp = interp1d(duty_fan, tau_fan_duty, kind='quadratic', fill_value="extrapolate")
duty_fan_step = [10, 20]
tau_fan_duty_step = [2.6, 2.6]
tau_fan_interp = interp1d(duty_fan_step, tau_fan_duty_step, kind='linear', fill_value="extrapolate")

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
    # a_, b_, c_ = tau_poly_coeff_j
    # return a_ * U * U + b_ * U + c_
    b_, c_ = tau_poly_coeff_j
    return  b_ * U + c_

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
# Same control-interval logic as the experimental testbench, kept procedural.
th = 1.5
dT_sc_control = 0.2 # every dT_sc_control a control action can be proposed

# Express the control interval as an exact integer number of model steps.
control_stride = int(round(dT_sc_control / dt_control))
if control_stride < 1:
    raise ValueError("dT_sc_control must be at least one dt_control")
if not np.isclose(control_stride * dt_control, dT_sc_control):
    raise ValueError("dT_sc_control must be an integer multiple of dt_control")

# The model is integrated at dt_control, while a new optimized action is loaded
# every control_stride model steps.  ceil keeps the final partial interval.
ncontrol_horizon = int(round(th / dt_control))
ncontrol_tick_horizon = int(np.ceil(ncontrol_horizon / control_stride))

print('Horizon time = {} s'.format(th))
print('Control interval = {} s ({} model steps), {} optimized actions'.format(
    dT_sc_control, control_stride, ncontrol_tick_horizon
))


# JAX constants
td_j = jnp.array(td)
n_delay_j = n_delay

# bounds arrays for vector optimization
lower_bounds_np = np.empty(2 * ncontrol_tick_horizon, dtype=np.float64)
upper_bounds_np = np.empty(2 * ncontrol_tick_horizon, dtype=np.float64)
lower_bounds_np[0::2] = u_min
upper_bounds_np[0::2] = u_max
lower_bounds_np[1::2] = U_min
upper_bounds_np[1::2] = U_max

lower_bounds = jnp.array(lower_bounds_np)
upper_bounds = jnp.array(upper_bounds_np)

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

def update_fan_delay_jax(t_now, U_cmd, U_delay_prev, fan_buffer):
    """
    fan_buffer: shape (n_delay,) containing oldest->newest delayed commands
    """
   
    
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
    u_motor = u_flat[0::2]
    u_fan   = u_flat[1::2]
    return u_motor, u_fan

u_debug = []
def mpc_cost_jax(u_flat, state0, t_curr, U_delay0, fan_buffer0):
    u_motor_seq, U_fan_seq = unpack_controls(u_flat)
    #u_debug.append(u_motor_seq)
    def scan_step(carry, k):
        state, tk, pending_action, U_delay_curr, fan_buffer_curr, U_cmd_curr = carry

        action_index = jnp.minimum(
            k // control_stride,
            ncontrol_tick_horizon - 1
        )
        apply_new_control = (k % control_stride) == 0

        # Load the newly selected signed pulse count at a control instant.
        pending_action = jnp.where(
            apply_new_control,
            u_motor_seq[action_index],
            pending_action
        )

        # Execute at most one motor pulse per model timestep.  A multi-step
        # command is therefore spread over successive model steps.
        motor_cmd = jnp.clip(pending_action, -1.0, 1.0)
        pending_action_next = pending_action - motor_cmd

        # Hold fan duty between control instants.
        U_cmd_next = jnp.where(
            apply_new_control,
            U_fan_seq[action_index],
            U_cmd_curr
        )
        
        # motor_cmd = jnp.clip(
        # jnp.round(motor_cmd_raw),
        # -1,
        # 1
        # )


        # Mechanical dynamic step
        state_next = predict_dynamics_jax(state, motor_cmd)
        
        # Update time
        tk_next = t_curr + (k + 1.0) * dt_control_j

        # Update fan buffer and apply delay to U
        U_delay_next, fan_buffer_next = update_fan_delay_jax(
            tk_next, U_cmd_next, U_delay_curr, fan_buffer_curr
        )
        #print(t_r,t_r_prev, k,j_idx)

        theta_w_next = state_next[0]
        L = fast_interp_jax(U_delay_next, theta_w_next, U_grid_jax, theta_grid_jax, Lift_table_jax)
        L_ref_k = L_ref_jax(tk_next)
        cost_k = cost_aero_jax(L, L_ref_k, theta_w_next, U_delay_next)

        carry_next = (
            state_next,
            tk_next,
            pending_action_next,
            U_delay_next,
            fan_buffer_next,
            U_cmd_next,
        )
        return carry_next, cost_k

    init_U_cmd = U_fan_seq[0]
    init_carry = (
        state0,
        t_curr,
        jnp.array(0.0, dtype=state0.dtype),
        U_delay0,
        fan_buffer0,
        init_U_cmd,
    )

    _, costs = jax.lax.scan(
        scan_step,
        init_carry,
        jnp.arange(ncontrol_horizon, dtype=jnp.int32)
    )
    smooth_penalty_step = w_smooth_cost_step * jnp.sum((u_flat[2::2] - u_flat[:-2:2]) ** 2)
    smooth_penalty_duty = w_smooth_cost_duty * jnp.sum((u_flat[3::2] - u_flat[1:-1:2]) ** 2)
    smooth_penalty = smooth_penalty_step + smooth_penalty_duty
    return jnp.sum(costs) + smooth_penalty

mpc_cost_jit = jax.jit(mpc_cost_jax)
mpc_grad_jit = jax.jit(jax.grad(mpc_cost_jax))

#%% Q solver

#### maxiter
maxiter = 20
tol = 1e-2


def projected_gradient_solve(u0, state0, t_curr, U_delay0, fan_buffer0,
                             n_iters=20, step_size=0.05):
    """
    Simple projected gradient descent.
    """
    u = jnp.clip(u0, lower_bounds, upper_bounds)
    
    def body_fun(_, u_curr):
        g = mpc_grad_jit(u_curr, state0, t_curr, U_delay0, fan_buffer0)
        u_next = u_curr - step_size * g
        u_next = jnp.clip(u_next, lower_bounds, upper_bounds)
        return u_next

    u = jax.lax.fori_loop(0, n_iters, body_fun, u)

    return u

lbfgs_solver = LBFGS(
    fun=mpc_cost_jit,
    maxiter=maxiter,
    tol = tol,
    jit=True,
)

def LBFGS_solve(u0, state0, t_curr, U_delay0, fan_buffer0):

    u_init = jnp.clip(u0, lower_bounds, upper_bounds)
    
    sol = lbfgs_solver.run(
        u_init,
        state0=state0,
        t_curr=t_curr,
        U_delay0=U_delay0,
        fan_buffer0=fan_buffer0
    )

    u = jnp.clip(sol.params, lower_bounds, upper_bounds)

    return u, sol.state.iter_num, sol.state.value

lbfgsb_solver = LBFGSB(
    fun=mpc_cost_jit,
    maxiter=maxiter,
    tol=tol,
    jit=True,
)

def LBFGSB_solve(u0, state0, t_curr, U_delay0, fan_buffer0):

    u_init = jnp.clip(u0, lower_bounds, upper_bounds)

    sol = lbfgsb_solver.run(
        init_params=u_init,
        bounds=(lower_bounds, upper_bounds),
        state0=state0,
        t_curr=t_curr,
        U_delay0=U_delay0,
        fan_buffer0=fan_buffer0
    )

    u = sol.params

    return u, sol.state.iter_num, sol.state.value

def projection(x, hyperparams=None):
    return jnp.clip(x, lower_bounds, upper_bounds)


solver = ProjectedGradient(
    fun=mpc_cost_jit,
    projection=projection,
    maxiter=maxiter,
    tol=tol,
    jit=True
)

    
def PG_solve(u0, state0, t_curr, U_delay0, fan_buffer0, n_iters=20):

    sol = solver.run(
        u0,
        state0=state0,
        t_curr=t_curr,
        U_delay0=U_delay0,
        fan_buffer0=fan_buffer0
    )

    return sol.params


def SLSQP_solve(
    u0,
    state0,
    t_curr,
    U_delay0,
    fan_buffer0,
    n_iters=20,
):
    """
    JAX objective + SciPy SLSQP optimizer
    with bound constraints.

    Equivalent spirit to your original scipy.optimize.minimize(..., method='SLSQP')
    but uses your JAX cost function.
    """

    # clip initial guess
    u_init = jnp.clip(u0, lower_bounds, upper_bounds)

    # SciPy bounds format:
    # [(low0, high0), (low1, high1), ...]
    bounds = list(zip(
        list(lower_bounds.tolist()),
        list(upper_bounds.tolist())
    ))

    solver = ScipyMinimize(
        fun=mpc_cost_jit,
        method="SLSQP",
        maxiter=n_iters,
        tol=1e-3,
        bounds=bounds,
        options={
            "disp": False,
        },
    )

    sol = solver.run(
        u_init,
        state0=state0,
        t_curr=t_curr,
        U_delay0=U_delay0,
        fan_buffer0=fan_buffer0,
    )

    # extract optimized params
    u_opt = jnp.clip(sol.params, lower_bounds, upper_bounds)

    return u_opt
projected_gradient_solve_jit = jax.jit(projected_gradient_solve)
lfbgs_solve_jit              = jax.jit(LBFGS_solve)
lfbgsb_solve_jit              = jax.jit(LBFGSB_solve)
pg_solve_jit                 = jax.jit(PG_solve)
slsqp_solve_jit              = jax.jit(SLSQP_solve)

#%% Run
# =========================
MPC_ON = True

ACTION_STEP    = True  # must be true to activate the next line
NB_ACT_APPLIED = 1     # nb of MPC actions applied (used for speedup)

GD_ITERS = 20
GD_STEP  = 0.05     # for pg_vanilla_only
Q_SOLVER = "lfbgs"


theta_w_hist, theta_w_dot_hist, theta_m_hist       = [], [], []
u_hist, t_hist, L_list_log                         = [], [], []
cost_L_history, cost_alpha_history, cost_U_history = [], [], []
u_delay_list                                       = []
iter_num_list,cost_list                            = [], []
# Simulated timestamps at which the experimental loop is allowed to optimize
# and actuate.  Consecutive entries are dT_sc_control apart.
mpc_update_times, action_apply_times                = [], []

if MPC_ON:
    u_guess = np.zeros(2 * ncontrol_tick_horizon, dtype=np.float64)
    u_guess[0::2] = 0.0
    u_guess[1::2] = U_min
else:
    u_guess = np.load('u_uU.npy')

n_steps = len(t)

U_delay = U_min

u_debug_list = []

print_every = 20
last_u_seq = u_guess.copy()
k = 0
tcurr = 0
U_cmd_curr = U_min
k_print = -18000
start_time = time.time()
while k < n_steps:
    if (k - k_print)>20:
        print(k, '/', n_steps)
        k_print = k

    #tcurr = k * dt

    if MPC_ON:
        # This outer loop is one experimental control iteration.  The next MPC
        # solve is not reached until control_stride plant steps have elapsed.
        mpc_update_times.append(tcurr)
        start_time_mpc = time.time()
        state0_j     = jnp.array([theta_w_curr, theta_w_dot, theta_m_curr], dtype=jnp.float64)
        t_curr_j     = jnp.array(tcurr, dtype=jnp.float64)
        U_delay_j    = jnp.array(U_delay, dtype=jnp.float64)
        fan_buffer_j = jnp.array(np.array(buffer_fan), dtype=jnp.float64)
        u0_j         = jnp.array(u_guess, dtype=jnp.float64)

        if Q_SOLVER == "pg_vanilla":
            u_seq_j = projected_gradient_solve_jit(
                u0_j,
                state0_j,
                t_curr_j,
                U_delay_j,
                fan_buffer_j,
                n_iters=GD_ITERS,
                step_size=GD_STEP
            )
        elif Q_SOLVER == "pg":
            u_seq_j = pg_solve_jit(
                u0_j,
                state0_j,
                t_curr_j,
                U_delay_j,
                fan_buffer_j,
                n_iters=GD_ITERS,
            )
            n_iter_j = 0;cost_j=0
        elif Q_SOLVER == "lfbgs":
            u_seq_j, n_iter_j, cost_j = lfbgs_solve_jit(
                u0_j,
                state0_j,
                t_curr_j,
                U_delay_j,
                fan_buffer_j
                )
            u_debug_list.append(u_debug)
            u_debug = []
        elif Q_SOLVER == "lfbgsb":
            u_seq_j, n_iter_j, cost_j = lfbgsb_solve_jit(
                u0_j,
                state0_j,
                t_curr_j,
                U_delay_j,
                fan_buffer_j)
        elif Q_SOLVER == "slsqp":
            print('slsqp')
            u_seq_j = slsqp_solve_jit(
                u0_j,
                state0_j,
                t_curr_j,
                U_delay_j,
                fan_buffer_j,
                n_iters=GD_ITERS,
            )

        u_seq = np.array(u_seq_j)
        #u_seq_j.block_until_ready()
        print('MPC dt',time.time() - start_time_mpc)
        last_u_seq = u_seq.copy()
        
        # convergence check
        n_iter = int(n_iter_j)
        iter_num_list.append(n_iter)
        cost_list.append(cost_j)
    else:
        u_seq = last_u_seq.copy()

    # u_step = u_seq[0]
    # U_step = u_seq[1]
    # u_apply = int(np.round(u_step))
    # u_apply = np.clip(u_apply, -1, 1)
    
    u_motor_seq, U_fan_seq = unpack_controls(u_seq)

    #### SIM
    # Apply the action once at this control instant.  Optimization and action
    # application therefore occur only once per dT_sc_control, as on the rig.
    intervals_to_apply = NB_ACT_APPLIED if ACTION_STEP else 1
    for action_index in range(intervals_to_apply):
        action_apply_times.append(tcurr)
        # The optimized motor variable is a signed number of pulses.
        pulse_command = int(np.clip(
            np.round(u_motor_seq[action_index]),
            u_min,
            u_max
        ))
        pending_action = pulse_command
        U_cmd_curr = float(U_fan_seq[action_index])

        for model_step in range(control_stride):
            if k >= n_steps:
                break

            # Execute the selected multi-step action one pulse at a time, using
            # the same pending-action logic as the MPC prediction.
            u_apply = int(np.clip(pending_action, -1, 1))
            pending_action -= u_apply
 
        
            # State update with applied quantized motor command
            state_np = np.array([theta_w_curr, theta_w_dot, theta_m_curr], dtype=np.float64)
            state_next = np.array(predict_dynamics_jax(jnp.array(state_np), jnp.array(float(u_apply))))
            theta_w_curr, theta_w_dot, theta_m_curr = state_next
    
            # Apply fan delay in real sim loop using Python helper
            U_delay = step_first_order_fan_python(tcurr, U_cmd_curr, U_delay, buffer_fan)
    
            # Lift
            L = float(
                fast_interp_jax(
                    jnp.array(U_delay),
                    jnp.array(theta_w_curr),
                    U_grid_jax,
                    theta_grid_jax,
                    Lift_table_jax
                )
            )
    
            L_ref_current = float(L_ref_np(np.array([tcurr]))[0])
            cost_L, cost_alpha, cost_U = cost_aero_jax(
                jnp.array(L),
                jnp.array(L_ref_current),
                jnp.array(theta_w_curr),
                jnp.array(U_delay),
                track_separated_cost=True
            )
        
            #### Increment
            tcurr = round(tcurr + dt_control, 5)
            k += 1

    
            cost_L_history.append(float(cost_L))
            cost_alpha_history.append(float(cost_alpha))
            cost_U_history.append(float(cost_U))
    
            # Log
            theta_w_hist.append(theta_w_curr)
            theta_w_dot_hist.append(theta_w_dot)
            theta_m_hist.append(theta_m_curr)
            u_hist.append([u_apply, U_cmd_curr])
            t_hist.append(tcurr)
            u_delay_list.append(U_delay)
            L_list_log.append(L)

    if MPC_ON:
        # Warm start: shift by one control PAIR, not by one scalar
        # u_guess[:-2] = u_seq[2:]
        # u_guess[-2:] = u_seq[-2:]
        shift = 2 * NB_ACT_APPLIED
        u_guess[:-shift] = u_seq[shift:]
        u_guess[-shift:] = u_seq[-shift:]
print("--- %s seconds ---" % (time.time() - start_time))

# Timing check for the simulated experimental-loop schedule.  Wall-clock MPC
# duration is reported above, but it does not change the deterministic clock.
if len(mpc_update_times) > 1:
    update_intervals = np.diff(np.asarray(mpc_update_times))
    if not np.allclose(update_intervals, dT_sc_control, atol=1e-10):
        raise RuntimeError("MPC updates were not spaced by dT_sc_control")
        
#%% Plot and save parametric-study results
# ============================================================
from pathlib import Path
import re


# Set this to True to save the results.
save_flag = True

# Parent directory containing all parametric runs.
folder_out = Path("./SIM_RESULTS/")


def parameter_to_string(value):
    """
    Convert a parameter into a short, filesystem-safe string.
    """
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.8g}"
    return str(value)


def safe_name(value):
    """
    Remove characters that may be problematic in directory names.
    """
    value = parameter_to_string(value)
    return re.sub(r"[^A-Za-z0-9_.=-]+", "-", value)


# Parameters identifying this simulation.
run_parameters = {
    "th": th,
    "dT_sc_control": dT_sc_control,
    "maxiter": maxiter,
    "tol": tol,
    "Q_SOLVER": Q_SOLVER,
    "w_alpha": w_alpha,
    "w_U": w_U,
    "tau": tau_fan_duty_step[0]
}

# Example directory:
# th=1.5__dT_sc_control=0.2__maxiter=20__tol=0.001__
# Q_SOLVER=lfbgs__w_alpha=0.05__w_U=0
run_name = "__".join(
    f"{key}={safe_name(value)}"
    for key, value in run_parameters.items()
)

run_folder = folder_out / run_name
plot_folder = run_folder / "plots"
data_folder = run_folder / "data"

if save_flag:
    plot_folder.mkdir(parents=True, exist_ok=True)
    data_folder.mkdir(parents=True, exist_ok=True)

    # Save parameters in a human-readable text file.
    with open(run_folder / "parameters.txt", "w", encoding="utf-8") as file:
        for key, value in run_parameters.items():
            file.write(f"{key} = {value}\n")


# ------------------------------------------------------------
# Prepare arrays
# ------------------------------------------------------------
t_hist = np.asarray(t_hist)
theta_w_hist = np.asarray(theta_w_hist)
theta_w_dot_hist = np.asarray(theta_w_dot_hist)
theta_m_hist = np.asarray(theta_m_hist)
u_hist = np.asarray(u_hist)
L_list_log = np.asarray(L_list_log)
u_delay_array = np.asarray(u_delay_list)

cost_L_array = np.asarray(cost_L_history)
cost_alpha_array = np.asarray(cost_alpha_history)
cost_U_array = np.asarray(cost_U_history)

iter_num_array = np.asarray(iter_num_list)
cost_solver_array = np.asarray(cost_list)
mpc_update_times_array = np.asarray(mpc_update_times)

L_ref_history = np.asarray(L_ref_np(t_hist))
tracking_error = L_ref_history - L_list_log
theta_w_deg = np.rad2deg(theta_w_hist)
theta_m_deg = np.rad2deg(theta_m_hist)

# Associate each recorded optimizer iteration count with its actual MPC time.
n_iteration_points = min(
    len(mpc_update_times_array),
    len(iter_num_array)
)
iteration_time = mpc_update_times_array[:n_iteration_points]
iteration_values = iter_num_array[:n_iteration_points]


# ------------------------------------------------------------
# Figure 1: MPC tracking and control commands
# ------------------------------------------------------------
fig_tracking, axes = plt.subplots(
    4, 1,
    figsize=(10, 8),
    sharex=True
)

axes[0].plot(t_hist, L_ref_history, label="L_ref")
axes[0].plot(t_hist, L_list_log, label="L_meas")
axes[0].set_ylabel("Lift (g)")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(t_hist, tracking_error)
axes[1].set_ylabel("Tracking error (g)")
axes[1].grid(True)

axes[2].step(t_hist, u_hist[:, 0], where="post")
axes[2].set_ylabel("u")
axes[2].grid(True)

axes[3].plot(t_hist, u_hist[:, 1])
axes[3].set_ylabel("U")
axes[3].set_xlabel("Time (s)")
axes[3].grid(True)

fig_tracking.tight_layout()

if save_flag:
    fig_tracking.savefig(
        plot_folder / "01_tracking_and_controls.png",
        dpi=300,
        bbox_inches="tight"
    )


# ------------------------------------------------------------
# Figure 2: Individual cost terms
# ------------------------------------------------------------
fig_costs, axes = plt.subplots(
    3, 1,
    figsize=(7, 5),
    sharex=True
)

axes[0].plot(t_hist, cost_L_array, label="Lift cost")
axes[0].set_ylabel("L cost")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(t_hist, cost_alpha_array, label="Alpha cost")
axes[1].set_ylabel("Alpha cost")
axes[1].grid(True)

axes[2].plot(t_hist, cost_U_array, label="Duty cost")
axes[2].set_ylabel("U cost")
axes[2].set_xlabel("Time (s)")
axes[2].grid(True)

fig_costs.tight_layout()

if save_flag:
    fig_costs.savefig(
        plot_folder / "02_cost_terms.png",
        dpi=300,
        bbox_inches="tight"
    )


# ------------------------------------------------------------
# Figure 3: Solver iterations
# ------------------------------------------------------------
fig_iterations, ax = plt.subplots(figsize=(7, 4))

ax.plot(
    iteration_time,
    iteration_values,
    marker=".",
    linestyle="-"
)
ax.set_ylabel("MPC iterations")
ax.set_xlabel("Time (s)")
ax.grid(True)

fig_iterations.tight_layout()

if save_flag:
    fig_iterations.savefig(
        plot_folder / "03_solver_iterations.png",
        dpi=300,
        bbox_inches="tight"
    )


# ------------------------------------------------------------
# Figure 4: Wing angle
# ------------------------------------------------------------
fig_angle, ax = plt.subplots(figsize=(7, 4))

ax.plot(t_hist, theta_w_deg)
ax.set_ylabel(r"$\alpha_w$ (deg)")
ax.set_xlabel("Time (s)")
ax.grid(True)

fig_angle.tight_layout()

if save_flag:
    fig_angle.savefig(
        plot_folder / "04_wing_angle.png",
        dpi=300,
        bbox_inches="tight"
    )


# ------------------------------------------------------------
# Figure 5: Commanded and delayed fan duty
# ------------------------------------------------------------
fig_fan, ax = plt.subplots(figsize=(7, 4))

ax.plot(t_hist, u_hist[:, 1], label="Commanded duty")
ax.plot(t_hist, u_delay_array, label="Delayed duty")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Duty (%)")
ax.legend()
ax.grid(True)

fig_fan.tight_layout()

if save_flag:
    fig_fan.savefig(
        plot_folder / "05_fan_delay.png",
        dpi=300,
        bbox_inches="tight"
    )


# ------------------------------------------------------------
# Save all data used in the plots as separate .npy files
# ------------------------------------------------------------
if save_flag:
    arrays_to_save = {
        # Common time and state data
        "time": t_hist,
        "lift_reference": L_ref_history,
        "lift_measured": L_list_log,
        "tracking_error": tracking_error,

        # Applied controls
        "motor_control": u_hist[:, 0],
        "fan_duty_command": u_hist[:, 1],
        "fan_duty_delayed": u_delay_array,

        # Cost components
        "cost_lift": cost_L_array,
        "cost_alpha": cost_alpha_array,
        "cost_fan_duty": cost_U_array,

        # Solver information
        "mpc_update_time": mpc_update_times_array,
        "solver_iteration_time": iteration_time,
        "solver_iterations": iteration_values,
        "solver_final_cost": cost_solver_array,

        # Mechanical states
        "theta_w_deg": theta_w_deg,
        "theta_w_dot": theta_w_dot_hist,
        "theta_m_deg": theta_m_deg,
    }

    for filename, array in arrays_to_save.items():
        np.save(
            data_folder / f"{filename}.npy",
            np.asarray(array)
        )

    print(f"Results saved in:\n{run_folder.resolve()}")


plt.show()

#%% Optional timing / experiment code kept from original
# ============================================================
# You can keep the rest of your experimental comparison section below if needed.
# I left it out of the hot-path rewrite because it does not affect MPC speed.

