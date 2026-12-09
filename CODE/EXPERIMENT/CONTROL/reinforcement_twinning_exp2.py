"""Run continuous reinforcement twinning on the variable-pitch test bench."""
import sys
import time as clock
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import serial
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
TWIN_DIR = EXPERIMENT_DIR.parent / 'SIMULATION' / 'TWIN2'
sys.path[:0] = [str(EXPERIMENT_DIR), str(TWIN_DIR)]

from TOOLBOX.ENCODER.encoder import get_positionDegree
from TOOLBOX.FAN_ARRAY.fan import set_allfans, stop_fan, stop_smoothfan
from TOOLBOX.FUNCTIONS.functionBank import (
    gotoPitchAngle_arduino, moveOneStepWait_arduino, setDelayMotor_arduino,
    setToleranceMotor_arduino,
)
from TOOLBOX.LOAD_CELLS.calibration import setup_and_reset_balance
from TOOLBOX.UTILS.utils import loadPolarData, rawToForce
from controller import LiftPI, pulse_command, wing_model
from lift_reference import lift_reference
from return_surrogate import fit_calibrated_gp
from validation_fan import fan_disturbance


# %% Settings

cal_nb, polar_nb = 1, 1
basis_type = 'lc_reduced'

best_section = 'posterior'  # 'greedy' selects the lowest measured objective.
dt, duration = 0.005, 15.
pi_dt, lqr_dt = 0.1, 0.005
pi_steps, lqr_steps = round(pi_dt / dt), round(lqr_dt / dt)
n_initial, n_trials = 6, 50
n_candidates, plot_points = 100, 15
baseline_gains   = np.array([0., 0.])
gain_bounds      = np.array([[0., 3.], [0., 70.]])
optimize_r       = False
lqr_pulse_weight = 0.5
r_bounds         = (0.0001, 0.1)

use_ard              = False
initial_length_scale = 0.3
ard_length_bounds    = (0.03, 2.)
ard_width_multiplier = 2.
ard_max_half_width, ard_face_margin = 0.5, 0.2
gp_only             = False
use_gp_correction   = True
alpha_gp            = 0.5
gp_likelihood_steps = 2  # Set above zero to fit the GP likelihood and affine trend.
rng = np.random.default_rng(7)
feedforward         = False
ard_active          = use_ard and not gp_only

initial_tau                = 1.3
initial_coeffs             = np.array([0., 100., 0.3, 5.])
twin_tau                   = initial_tau
twin_coeffs                = initial_coeffs.copy()
tau_bounds, accept_margin  = (0.3, 5.), 1e-3
update_trials              = tuple(range(6, n_trials - 6, 6))
update_feedforward         = True
assimilation_return_weight = 0.
polar_ridge_alpha          = 1.
polar_scaling              = 'minmax'
coefficient_scales         = np.array([40., 300., 2., 10.])

alpha_cost          = 2.
pulse_switch_weight = 1.
gain_edge_weight    = 0.
gain_edge_widths    = np.array([1., 5.])

encoder_port, fan_port = '/dev/ttyUSB1', '/dev/ttyUSB0'
times_per_sample, nmean_angle = 5, 10
motor_resolution, delay_motor = 1600, 1000
motor_step = np.deg2rad(360. / motor_resolution)
angle_limit = np.deg2rad(12.)
hard_pitch_limit = np.deg2rad(17.)
max_pulses = 1
settling_time = 2.

time = np.arange(0., duration, dt)
reference = lift_reference(time, test_nb=1)
fan = np.rint(fan_disturbance(time, test_nb=1)).astype(int)
validation_fan = np.rint(fan_disturbance(time, test_nb=3)).astype(int)


# %% Bench calibration and mechanical model
data_dir = EXPERIMENT_DIR / 'CALIBRATION' / 'data'
weight_dir = data_dir / 'weight_output' / f'CALIBRATION_{cal_nb}' / basis_type
polar_dir = data_dir / 'polar' / f'polar_{polar_nb}'
zero_path = EXPERIMENT_DIR / 'TOOLBOX' / 'ZERO_ENCODER' / 'zeroEncoder.npy'
zero_pitch = float(np.load(zero_path).item())
ridge_model = joblib.load(weight_dir / 'ridge_model.joblib')
scaler = joblib.load(weight_dir / 'x_scaler.joblib')

duties = np.array([30, 35, 40, 45, 50])
ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}
pitch_list, _, force_polars, lift_no_flow, _ = loadPolarData(
    [0, *duties], 2, ridge_dict, removeOulier=True, folder_polar=str(polar_dir) + '/')
angles = np.deg2rad(pitch_list[0])
table = np.array([
    np.interp(angles, np.deg2rad(pitch), forces[0] - lift_no_flow(pitch))
    for pitch, forces in zip(pitch_list, force_polars)
])


def calibration_lift(angle, duty):
    return np.interp(duty, duties, [np.interp(angle, angles, row) for row in table])


trim = np.clip(np.interp(reference[0], [calibration_lift(a, fan[0]) for a in angles], angles),
               -angle_limit, angle_limit)
initial_state = np.array([trim, 0., trim])
A, B = wing_model(dt, motor_step)
Ad = np.linalg.matrix_power(A, lqr_steps)
Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
slope = (calibration_lift(trim + 1e-4, fan[0]) - calibration_lift(trim - 1e-4, fan[0])) / 2e-4
Q = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2,
             0.05 / np.deg2rad(12.)**2])


def twin_lift(alpha, duty, coefficients):
    a0, a1, a2, a3 = coefficients
    return a0 + a1 * alpha + a2 * duty + a3 * duty * alpha


@lru_cache(maxsize=2048)
def lqr_gain(weight):
    R = np.array([[weight]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()


def policy_r(policies):
    if policies.shape[-1] == 7:
        return np.full(policies.shape[:-1], lqr_pulse_weight)
    return 10. ** policies[..., 7]  # Optional log10(R) after the feedforward parameters.


def twin_episode(policies, response_tau, coefficients, fan_command):
    policies = np.atleast_2d(policies)
    count = len(policies)
    state = np.tile(initial_state, (count, 1))
    actual_fan = float(fan_command[0])
    estimated_fan = np.full(count, actual_fan)
    fan_step = dt / response_tau
    estimate_step = dt / policies[:, 2]
    controllers = [LiftPI(*policy[:2]) for policy in policies]
    targets = state[:, 0].copy()
    history = np.zeros((count, len(fan_command), 8))
    zero = np.zeros(count)
    a0, a1, a2, a3 = policies[:, 3:7].T
    gains = np.array([lqr_gain(weight) for weight in policy_r(policies)])
    for k, command in enumerate(fan_command):
        if k % pi_steps == 0:
            # Like the rig, hold the last lift sample between PI updates.
            lift = twin_lift(state[:, 0], actual_fan, coefficients)
            nominal_pitch = zero
            if feedforward:
                nominal_pitch = np.clip((reference[k] - a0 - a2 * estimated_fan)
                    / (a1 + a3 * estimated_fan), -angle_limit, angle_limit)
            targets = np.array([controller.command(lift[j], reference[k],
                pi_dt, angle_limit, nominal_pitch[j]) for j, controller in enumerate(controllers)])

        pulses = zero
        if k % lqr_steps == 0:
            raw = -np.sum((state - np.column_stack([targets, zero, targets])) * gains, axis=1)
            lo = np.maximum(-max_pulses, np.ceil((-angle_limit - state[:, 2]) / motor_step - 1e-10))
            hi = np.minimum(max_pulses, np.floor((angle_limit - state[:, 2]) / motor_step + 1e-10))
            pulses = np.clip(np.clip(np.rint(raw), lo, hi), -max_pulses, max_pulses)
            pulses = np.where((np.abs(state[:, 0]) >= angle_limit) & (pulses * state[:, 0] > 0.), 0., pulses)
        history[:, k] = np.column_stack([lift, state, targets, pulses,
                                        np.full(count, actual_fan), estimated_fan])
        state = state @ A.T + pulses[:, None] * B.ravel()
        actual_fan += fan_step * (command - actual_fan)
        estimated_fan += estimate_step * (command - estimated_fan)
    return history


# %% Real plant
def read_one(cell):
    return cell.get_raw_data(times=times_per_sample)


def read_lift(readings, wing_angle):
    samples = np.column_stack(readings)
    recent = np.asarray(load_history) if load_history else samples
    median = np.median(recent, axis=0)
    lower = np.minimum(median * outlier_threshold, median / outlier_threshold)
    upper = np.maximum(median * outlier_threshold, median / outlier_threshold)

    # The fourth channel changes sign. Use its separate positive and negative scales.
    signed = recent[:, 3]
    positive = signed[signed > 0.]
    negative = -signed[signed < 0.]
    typical = max(np.median(positive) if positive.size else 0.,
                  np.median(negative) if negative.size else 0., np.finfo(float).eps)
    half_width = typical * outlier_threshold[3] / 2.
    lower[3], upper[3] = -half_width, half_width
    valid = (samples >= lower) & (samples <= upper)
    for channel in range(samples.shape[1]):
        channel_valid = valid[:, channel]
        replacement = (np.median(samples[channel_valid, channel]) if channel_valid.any()
                       else median[channel])
        samples[~channel_valid, channel] = replacement
    load_history.extend(samples)

    forces = rawToForce(samples.T, ridge_model, basis_type=basis_type, scaler=scaler)
    lift_samples = forces[0] - lift_no_flow(np.rad2deg(wing_angle))
    return float(np.median(lift_samples))


def read_pitch():
    pitch = np.deg2rad(get_positionDegree(ser_encoder) - zero_pitch)
    if abs(pitch) > hard_pitch_limit:
        stop_fan(ser_fan)
        raise RuntimeError(f'Pitch safety limit reached: {np.rad2deg(pitch):.2f} deg')
    return pitch


def plant_episode(policy, fan_command):
    controller = LiftPI(*policy[:2])
    gain = lqr_gain(float(policy_r(policy)))
    setDelayMotor_arduino(ser_encoder, 10000)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch + np.rad2deg(trim))
    setDelayMotor_arduino(ser_encoder, delay_motor)
    duty = int(fan_command[0])
    set_allfans(ser_fan, duty, sleepTime=0.)
    clock.sleep(settling_time)

    pitch = np.mean([read_pitch() for _ in range(nmean_angle)])
    state = np.array([pitch, 0., pitch])
    lift = read_lift(list(lc_pool.map(read_one, hx_list)), pitch)
    target = pitch
    estimated_fan = float(duty)
    estimate_step = dt / policy[2]
    a0, a1, a2, a3 = policy[3:7]
    history = np.empty((len(fan_command), 8))
    sample_times = np.empty(len(fan_command))
    lift_ticks = np.empty(len(fan_command), dtype=int)
    lift_tick = 0
    pending_reads = []
    overruns = late_lift_reads = 0
    t0 = clock.perf_counter()
    for k, command in enumerate(fan_command):
        tick_start = clock.perf_counter()
        pitch = read_pitch()
        pitch_time = clock.perf_counter() - t0
        if k:
            pitch_rate = (pitch - state[0]) / (pitch_time - sample_times[k - 1])
            state[1] += 0.3 * (pitch_rate - state[1])
        state[0] = pitch
        sample_times[k] = pitch_time

        if k % pi_steps == 0:
            if pending_reads:
                if all(read.done() for read in pending_reads):
                    lift = read_lift([read.result() for read in pending_reads], pitch)
                    lift_tick = k
                    pending_reads = []
                else:
                    late_lift_reads += 1
            if not pending_reads and k + pi_steps < len(fan_command):
                # Start the next batch while the fast LQR loop keeps running.
                pending_reads = [lc_pool.submit(read_one, cell) for cell in hx_list]
            nominal_pitch = 0.
            if feedforward:
                nominal_pitch = np.clip((reference[k] - a0 - a2 * estimated_fan)
                    / (a1 + a3 * estimated_fan), -angle_limit, angle_limit)
            target = controller.command(lift, reference[k], pi_dt, angle_limit, nominal_pitch)
        lift_ticks[k] = lift_tick

        pulse = 0
        if k % lqr_steps == 0:
            requested = pulse_command(state, target, gain, motor_step, angle_limit, max_pulses)
            pulse = int(np.sign(requested))

        if command != duty:
            duty = int(command)
            set_allfans(ser_fan, duty, sleepTime=0.)
        history[k] = [lift, *state, target, pulse, duty, estimated_fan]
        if pulse:
            # The hardware direction is opposite to the model pulse sign.
            moveOneStepWait_arduino(ser_encoder, -pulse)
            state[2] += motor_step * pulse
        estimated_fan += estimate_step * (duty - estimated_fan)

        remaining = dt - (clock.perf_counter() - tick_start)
        if remaining > 0.:
            clock.sleep(remaining)
        else:
            overruns += 1

    read_pitch()
    stop_smoothfan(ser_fan, duty)
    stop_fan(ser_fan)
    for read in pending_reads:
        read.result()
    if overruns:
        print(f'{overruns} control intervals exceeded {dt:.3f} s', flush=True)
    if late_lift_reads:
        print(f'{late_lift_reads} PI updates reused the previous lift sample', flush=True)
    return history, sample_times, lift_ticks


def replay_angles(recorded_pulses, start_state):
    """Free mechanical replay from the known initial state and recorded pulses."""
    state = start_state.copy()
    free_angles = np.zeros(len(recorded_pulses))
    for k in range(len(recorded_pulses)):
        free_angles[k] = state[0]
        state = A @ state + B.ravel() * recorded_pulses[k]
    return free_angles


def replay_matrix(tau, fan_command, free_angles, lift_ticks):
    """Polar features using predicted airflow, never the plant's hidden fan state."""
    b = dt / tau
    airflow = fan_command[0] + lfilter([0., b], [1., -(1. - b)], fan_command - fan_command[0])
    # Compare replay and bench lift with the same sample-and-hold timing.
    alpha = np.take_along_axis(np.asarray(free_angles), lift_ticks, axis=-1).ravel()
    duty = airflow[lift_ticks].ravel()
    return np.column_stack([np.ones(alpha.size), alpha, duty, duty * alpha])


def assimilation_terms(prediction, measured_lift, return_scale):
    lift_mse = float(np.mean((prediction - measured_lift)**2))
    if not assimilation_return_weight:
        return lift_mse, 0.
    # Recorded pitch commands and pulses are shared, so their costs cancel.
    cost_gap = np.mean((prediction - reference)**2 - (measured_lift - reference)**2, axis=-1)
    return lift_mse, float(np.mean((cost_gap / return_scale)**2))


def refine_polar(design, coefficients, measured_lift, return_scale):
    """Minimize lift error, ridge regularization and the per-episode return error."""
    basis = design.reshape(*measured_lift.shape, -1)
    mean_basis_t = basis.swapaxes(1, 2) / measured_lift.shape[1]
    gram = mean_basis_t @ basis
    initial_error = basis @ coefficients - reference
    cost_gap = np.mean(initial_error**2 - (measured_lift - reference)**2, axis=1)
    cost_slope = (mean_basis_t @ initial_error[..., None])[..., 0]

    # Around the ridge optimum, the lift-plus-ridge loss grows quadratically.
    lift_curvature = gram.mean(axis=0)
    lift_curvature[1:, 1:] += np.eye(3) * polar_ridge_alpha / measured_lift.size
    weight = assimilation_return_weight / return_scale**2

    def objective(change):
        lift_gradient = lift_curvature @ change
        gram_change = gram @ change
        gap = cost_gap + (gram_change + 2. * cost_slope) @ change
        loss = change @ lift_gradient + weight * np.mean(gap**2)
        gradient = 2. * lift_gradient + 4. * weight * (gap @ (gram_change + cost_slope)) / len(gap)
        return loss, gradient

    result = minimize(objective, np.zeros_like(coefficients), method='BFGS', jac=True)
    return coefficients + result.x


def fit_polar(tau, free_angles, lift_ticks, measured_lift, return_scale):
    matrix = replay_matrix(tau, fan, free_angles, lift_ticks)
    features = matrix[:, 1:]
    ranges = np.ptp(features, axis=0)
    if polar_scaling == 'minmax':
        offset, scale = features.min(axis=0), ranges
    elif polar_scaling == 'mean':
        offset, scale = features.mean(axis=0), features.std(axis=0)
    else:
        offset, scale = np.zeros(3), np.ones(3)
    scale = np.where(ranges == 0., 1., scale)

    scaled_features = (features - offset) / scale
    ridge = Ridge(alpha=polar_ridge_alpha)
    ridge.fit(scaled_features, measured_lift.ravel())
    scaled_coefficients = np.r_[ridge.intercept_, ridge.coef_]
    if assimilation_return_weight:
        design = np.column_stack([matrix[:, 0], scaled_features])
        scaled_coefficients = refine_polar(design, scaled_coefficients, measured_lift, return_scale)
    # Undo feature scaling so the twin can use alpha and duty directly.
    slopes = scaled_coefficients[1:] / scale
    coefficients = np.r_[scaled_coefficients[0] - offset @ slopes, slopes]
    prediction = (matrix @ coefficients).reshape(measured_lift.shape)
    lift_mse, return_mse = assimilation_terms(prediction, measured_lift, return_scale)
    return coefficients, lift_mse + assimilation_return_weight * return_mse


def replay_losses(tau, coefficients, free_angles, lift_ticks, measured_lift, return_scale):
    prediction = replay_matrix(tau, fan, free_angles, lift_ticks) @ coefficients
    return assimilation_terms(prediction.reshape(measured_lift.shape), measured_lift, return_scale)


def cost_samples(history):
    lift_error_sq = (history[..., 0] - reference)**2
    angle_changes = np.diff(np.rad2deg(history[..., ::pi_steps, 4]), axis=-1)
    pulse_changes = np.diff(history[..., ::lqr_steps, 5], axis=-1)
    return lift_error_sq, alpha_cost * angle_changes**2, pulse_switch_weight * pulse_changes**2


def score(history):
    lift_cost, pitch_cost, pulse_cost = cost_samples(history)
    return lift_cost.mean(axis=-1) + pitch_cost.mean(axis=-1) + pulse_cost.mean(axis=-1)


def gain_penalty(policies):
    gains = np.asarray(policies)[..., :2]
    proximity = np.maximum(1. - gains / gain_edge_widths, 0.)
    return gain_edge_weight * np.sum(proximity**2, axis=-1)


# %% Continuous candidates and twin predictions
search_bounds = np.vstack([gain_bounds, np.log10(r_bounds)]) if optimize_r else gain_bounds
lower, upper = search_bounds.T
control_span = upper - lower
n_controls = len(search_bounds)
control_columns = [0, 1, 7] if optimize_r else [0, 1]
policy_offset = np.r_[lower[:2], initial_tau, initial_coeffs, lower[2:]]
policy_scale = np.r_[upper[:2] - lower[:2], tau_bounds[1] - tau_bounds[0],
                     coefficient_scales, upper[2:] - lower[2:]]


def pack_policies(controls, controller_tau, controller_coeffs):
    """Archive Kp, Ki, feedforward parameters and the optional log10(R)."""
    controls = np.atleast_2d(controls)
    return np.column_stack([controls[:, :2], np.full(len(controls), controller_tau),
                            np.tile(controller_coeffs, (len(controls), 1)), controls[:, 2:]])


def new_candidates(lo, hi, generator):
    points = generator.uniform(lo, hi, size=(n_candidates, n_controls))
    points[:4, :2] = [(lo[0], lo[1]), (lo[0], hi[1]),
                      (hi[0], lo[1]), (hi[0], hi[1])]
    # Include fresh edge points too, since the best gains may lie on a boundary.
    points[4:8, 0], points[8:12, 0] = lo[0], hi[0]
    points[12:16, 1], points[16:20, 1] = lo[1], hi[1]
    if optimize_r:
        points[20:24, 2], points[24:28, 2] = lo[2], hi[2]
    return points


def twin_costs(policies):
    if gp_only:
        return np.zeros(len(policies))
    return score(twin_episode(policies, twin_tau, twin_coeffs, fan))


def learn_ard(controller_tau, controller_coeffs):
    # Reuse the same full-domain design at each refit.
    controls = new_candidates(lower, upper, np.random.default_rng(8))
    policies = pack_policies(controls, controller_tau, controller_coeffs)
    virtual_scores = twin_costs(policies)
    unit_controls = (controls - lower) / control_span
    gp = GaussianProcessRegressor(
        kernel=Matern(np.full(n_controls, initial_length_scale), length_scale_bounds=ard_length_bounds, nu=2.5),
        alpha=alpha_gp, normalize_y=True)
    gp.fit(unit_controls, virtual_scores)
    center = unit_controls[np.argmin(virtual_scores + gain_penalty(policies))]
    return center, gp.kernel_.length_scale


def ard_region(center, length_scales, expansion, incumbent):
    base_width = np.minimum(ard_width_multiplier * length_scales, ard_max_half_width)
    width = np.minimum(expansion * base_width, 1.)
    lower_face, upper_face = center - width, center + width
    near_lower = (lower_face > 0.) & (incumbent <= lower_face + ard_face_margin * width)
    near_upper = (upper_face < 1.) & (incumbent >= upper_face - ard_face_margin * width)
    expansion = np.where(near_lower | near_upper, 2. * expansion, expansion)
    width = np.minimum(expansion * base_width, 1.)
    lo = lower + np.maximum(center - width, 0.) * control_span
    hi = lower + np.minimum(center + width, 1.) * control_span
    return lo, hi, expansion


def fit_surrogate(policies, measured_scores, training_twin_scores, ard_lengths):
    training_inputs = (policies - policy_offset) / policy_scale
    if gp_only:
        gp = GaussianProcessRegressor(kernel=Matern(np.full(n_controls, initial_length_scale), nu=2.5),
                                      alpha=alpha_gp, optimizer=None, normalize_y=True)
        gp.fit(training_inputs[:, control_columns], measured_scores)

        def predict(points, _virtual_scores):
            inputs = (points - policy_offset) / policy_scale
            return gp.predict(inputs[:, control_columns], return_std=True)

        return predict, np.full(3, np.nan)

    if not use_gp_correction:
        trend = np.column_stack([np.ones(len(policies)), training_twin_scores])
        beta = np.linalg.lstsq(trend, measured_scores, rcond=None)[0]

        def predict(_points, virtual_scores):
            return beta[0] + beta[1] * np.asarray(virtual_scores), np.zeros(len(virtual_scores))

        return predict, np.full(3, np.nan)

    length_scales = np.full(len(policy_scale), initial_length_scale)
    length_scales[control_columns] = ard_lengths
    predict_components, hyperparameters = fit_calibrated_gp(
        training_inputs, measured_scores, training_twin_scores,
        length_scales, alpha_gp, gp_likelihood_steps)

    def predict(points, virtual_scores):
        inputs = (points - policy_offset) / policy_scale
        twin_trend, correction, std = predict_components(inputs, virtual_scores)
        return twin_trend + correction, std

    return predict, hyperparameters


# %% Baseline and random initial policies
baseline_controls = baseline_gains
if optimize_r:
    baseline_controls = np.r_[baseline_gains, np.log10(np.clip(lqr_pulse_weight, *r_bounds))]
initial_controls = np.vstack([baseline_controls,
                              rng.uniform(lower, upper, size=(n_initial - 1, n_controls))])

# %% Hardware setup and plant trials
ser_encoder = serial.Serial(encoder_port, 115200, timeout=1)
ser_fan = serial.Serial(fan_port, 115200, timeout=1)
hx_list = setup_and_reset_balance(channel='A', gain=128)
lc_pool = ThreadPoolExecutor(max_workers=len(hx_list))
load_history = deque(maxlen=10)
outlier_threshold = np.full(len(hx_list), 1.8)
outlier_threshold[3] = 50.
get_positionDegree(ser_encoder)
get_positionDegree(ser_encoder)
setToleranceMotor_arduino(ser_encoder, np.rad2deg(motor_step))

selected_policies, measured_scores, episodes, twin_scores = [], [], [], []
objective_scores, episode_times, episode_lift_ticks = [], [], []
free_angle_records = []
tau_trials, tau_history = [0], [twin_tau]
coefficient_history, coefficient_fits = [twin_coeffs.copy()], []
candidate_pools = np.full((n_trials, n_candidates, n_controls), np.nan)
proposal_lower = np.full((n_trials, n_controls), np.nan)
proposal_upper = np.full_like(proposal_lower, np.nan)
candidate_twin_scores = np.full((n_trials, n_candidates), np.nan)
ei_history = np.full((n_trials, n_candidates), np.nan)
gp_hyperparameter_history = np.full((n_trials, 3), np.nan)
trial_taus = np.zeros(n_trials)
trial_coeffs = np.zeros((n_trials, 4))
controller_tau, controller_coeffs = initial_tau, initial_coeffs
updates = []
assimilation_validation_losses, assimilation_accepted = [], []
assimilation_return_scale = 1.
ard_center = None  # The first ARD fit sets the center after the initial trials.
ard_lengths = np.full(n_controls, initial_length_scale)
ard_expansion = np.ones(n_controls)
ard_fit_trials, ard_length_history, ard_reference_history = [], [], []
for trial in range(n_trials):
    trial_taus[trial] = twin_tau
    trial_coeffs[trial] = twin_coeffs
    if trial < n_initial:
        policy = pack_policies(initial_controls[trial], controller_tau, controller_coeffs)[0]
        virtual_score = twin_costs([policy])[0]
    else:
        archive = np.asarray(selected_policies)
        predict, hyperparameters = fit_surrogate(archive, np.asarray(measured_scores), twin_scores, ard_lengths)
        gp_hyperparameter_history[trial] = hyperparameters
        archive_mean, _ = predict(archive, twin_scores)
        archive_objective = archive_mean + gain_penalty(archive)
        incumbent = int(np.argmin(archive_objective))

        lo, hi = lower, upper
        if ard_active and ard_center is not None:
            unit_incumbent = (archive[incumbent, control_columns] - lower) / control_span
            lo, hi, ard_expansion = ard_region(ard_center, ard_lengths, ard_expansion, unit_incumbent)
        candidates = new_candidates(lo, hi, rng)
        proposals = pack_policies(candidates, controller_tau, controller_coeffs)
        virtual_scores = twin_costs(proposals)
        mean, std = predict(proposals, virtual_scores)
        predicted_objective = mean + gain_penalty(proposals)
        acquisition = -predicted_objective
        if gp_only or use_gp_correction:
            improvement = archive_objective[incumbent] - predicted_objective
            std = np.maximum(std, 1e-12)
            z = improvement / std
            acquisition = improvement * norm.cdf(z) + std * norm.pdf(z)
        already_tested = np.any(np.all(np.isclose(proposals[:, None, :],
            archive[None, :, :], rtol=0., atol=1e-10), axis=2), axis=1)
        acquisition[already_tested] = -np.inf
        index = int(np.argmax(acquisition))
        policy = proposals[index]
        virtual_score = virtual_scores[index]
        candidate_pools[trial] = candidates
        proposal_lower[trial], proposal_upper[trial] = lo, hi
        candidate_twin_scores[trial] = virtual_scores
        if gp_only or use_gp_correction:
            ei_history[trial] = acquisition

    print(f'Running plant trial {trial + 1}/{n_trials}', flush=True)
    record, sample_times, lift_ticks = plant_episode(policy, fan)
    episode_times.append(sample_times)
    episode_lift_ticks.append(lift_ticks)
    selected_policies.append(policy.copy())
    episodes.append(record)
    if not gp_only and update_trials:
        free_angle_records.append(replay_angles(record[:, 5], record[0, 1:4]))
    measured_scores.append(score(record))
    objective_scores.append(measured_scores[-1] + gain_penalty(policy))
    twin_scores.append(virtual_score)
    kp, ki = policy[:2]
    score_fit = 'best' if objective_scores[-1] == min(objective_scores) else 'worse'
    print(f'Trial {trial + 1:2d}  Kp={kp:.4f}  Ki={ki:.4f}  R={float(policy_r(policy)):.5g}  '
          f'cost={measured_scores[-1]:.3f}  objective={objective_scores[-1]:.3f}  '
          f'RMSE={np.sqrt(np.mean((record[:, 0] - reference)**2)):.3f} gf: {score_fit}', flush=True)

    twin_updated = False
    if not gp_only and trial + 1 in update_trials:
        training, validation = episodes[::2], episodes[1::2]
        training_angles, validation_angles = free_angle_records[::2], free_angle_records[1::2]
        training_ticks = np.stack(episode_lift_ticks[::2])
        validation_ticks = np.stack(episode_lift_ticks[1::2])
        training_lift = np.stack([record[:, 0] for record in training])
        validation_lift = np.stack([record[:, 0] for record in validation])
        if assimilation_return_weight and not updates:
            # Use the first assimilation buffer's RMS episode cost as a fixed return scale.
            assimilation_return_scale = max(float(np.sqrt(np.mean(np.square(measured_scores)))), 1e-6)
        # Fit the polar at each trial value of tau.
        fit = minimize_scalar(
            lambda tau: fit_polar(tau, training_angles, training_ticks, training_lift,
                                  assimilation_return_scale)[1],
            bounds=tau_bounds, method='bounded')
        fitted_coeffs, _ = fit_polar(fit.x, training_angles, training_ticks, training_lift,
                                     assimilation_return_scale)
        old_mse, old_return = replay_losses(
            twin_tau, twin_coeffs, validation_angles, validation_ticks, validation_lift,
            assimilation_return_scale)
        new_mse, new_return = replay_losses(
            fit.x, fitted_coeffs, validation_angles, validation_ticks, validation_lift,
            assimilation_return_scale)
        old_loss = old_mse + assimilation_return_weight * old_return
        new_loss = new_mse + assimilation_return_weight * new_return
        previous_tau = twin_tau
        # A positive lift slope keeps the analytical polar inversion well defined.
        positive_slope = np.all(fitted_coeffs[1] + fitted_coeffs[3] * duties[[0, -1]] > 0.)
        if new_loss < old_loss - accept_margin and positive_slope:
            twin_tau = float(fit.x)
            twin_coeffs = fitted_coeffs.copy()
            if update_feedforward:
                controller_tau, controller_coeffs = twin_tau, twin_coeffs
            # Re-score the original controllers on the updated prediction model.
            twin_scores = twin_costs(selected_policies).tolist()
            twin_updated = True
        print(f'Twin update after trial {trial + 1}: tau={previous_tau:.3f} -> {twin_tau:.3f} s',
              flush=True)
        print(f'Validation replay RMSE {np.sqrt(old_mse):.4f} -> {np.sqrt(new_mse):.4f} gf',
              flush=True)
        if assimilation_return_weight:
            print(f'Validation assimilation cost {old_loss:.4f} -> {new_loss:.4f}', flush=True)
        print('Accepted polar [a0,a1,a2,a3]:', np.round(twin_coeffs, 4), flush=True)
        tau_trials.append(trial + 1)
        tau_history.append(twin_tau)
        coefficient_history.append(twin_coeffs.copy())
        coefficient_fits.append(fitted_coeffs.copy())
        updates.append([trial + 1, previous_tau, fit.x, twin_tau,
                        np.sqrt(old_mse), np.sqrt(new_mse)])
        assimilation_validation_losses.append([old_loss, new_loss])
        assimilation_accepted.append(twin_updated)

    if ard_active and (trial + 1 == n_initial or (trial + 1 > n_initial and twin_updated)):
        ard_center, ard_lengths = learn_ard(controller_tau, controller_coeffs)
        ard_fit_trials.append(trial + 1)
        ard_length_history.append(ard_lengths)
        ard_reference_history.append(lower + ard_center * control_span)
        print(f'ARD after trial {trial + 1}: length scales {np.round(ard_lengths, 3)}, '
              f'twin reference {np.round(ard_reference_history[-1], 3)}', flush=True)

# %% Best policy and validation on the rig
selected_policies = np.asarray(selected_policies)
predict, final_gp_hyperparameters = fit_surrogate(
    selected_policies, np.asarray(measured_scores), twin_scores, ard_lengths)
archive_mean, _ = predict(selected_policies, twin_scores)
posterior_objectives = archive_mean + gain_penalty(selected_policies)
if best_section == 'greedy':
    best_trial = int(np.argmin(objective_scores))
elif best_section == 'posterior':
    best_trial = int(np.argmin(posterior_objectives))
else:
    raise ValueError(f'Unknown policy selection method {best_section!r}')

selected_r = policy_r(selected_policies)
best_policy = selected_policies[best_trial]
baseline, best = episodes[0], episodes[best_trial]
print(f'Validating the baseline and {best_section}-selected policy', flush=True)
baseline_validation, baseline_validation_time, baseline_validation_lift_ticks = plant_episode(
    selected_policies[0], validation_fan)
best_validation, best_validation_time, best_validation_lift_ticks = plant_episode(best_policy, validation_fan)
lc_pool.shutdown()
ser_encoder.close()
ser_fan.close()

# Display the Kp–Ki slice at the best measured R.
kp_plot = np.linspace(lower[0], upper[0], plot_points)
ki_plot = np.linspace(lower[1], upper[1], plot_points)
plot_gains = np.array([(kp, ki) for kp in kp_plot for ki in ki_plot])
plot_controls = plot_gains
if optimize_r:
    plot_controls = np.column_stack([plot_gains, np.full(len(plot_gains), best_policy[7])])
plot_policies = pack_policies(plot_controls, controller_tau, controller_coeffs)
plot_twin_scores = twin_costs(plot_policies)
mean, std = predict(plot_policies, plot_twin_scores)
plot_objective_mean = mean + gain_penalty(plot_policies)

if gp_likelihood_steps and not gp_only and use_gp_correction:
    signal_std, length_multiplier, noise_std = final_gp_hyperparameters
    print(f'Final GP: signal std={signal_std:.3g}, length multiplier={length_multiplier:.3g}, '
          f'episode noise std={noise_std:.3g}', flush=True)


print(f'Best policy Kp={best_policy[0]:.4f}, Ki={best_policy[1]:.4f}, R={selected_r[best_trial]:.5g}')
print(f'Training cost {score(baseline):.3f} -> {score(best):.3f}')
print(f'Validation cost {score(baseline_validation):.3f} -> {score(best_validation):.3f}')

output_dir = HERE / 'output_data'
output_dir.mkdir(exist_ok=True)
result_path = output_dir / f'reinforcement_twinning_exp2_{clock.strftime("%Y%m%d_%H%M%S")}.npz'
np.savez_compressed(
    result_path, time=time, reference=reference, fan_command=fan, validation_fan=validation_fan,
    history_columns=['lift_gf', 'wing_rad', 'wing_rad_s', 'motor_rad', 'target_rad',
                     'pulses', 'fan_command_pct', 'estimated_fan_pct'],
    episodes=episodes, episode_times=episode_times, episode_lift_ticks=episode_lift_ticks,
    selected_policies=selected_policies, selected_r=selected_r, best_policy=best_policy,
    best_trial=best_trial, best_section=best_section, measured_scores=measured_scores,
    posterior_objectives=posterior_objectives,
    objective_scores=objective_scores, twin_scores=twin_scores,
    baseline_validation=baseline_validation, best_validation=best_validation,
    baseline_validation_time=baseline_validation_time, best_validation_time=best_validation_time,
    baseline_validation_lift_ticks=baseline_validation_lift_ticks,
    best_validation_lift_ticks=best_validation_lift_ticks,
    candidate_pools=candidate_pools, candidate_twin_scores=candidate_twin_scores,
    proposal_lower=proposal_lower, proposal_upper=proposal_upper, expected_improvement=ei_history,
    tau_trials=tau_trials, tau_history=tau_history, tau_updates=np.asarray(updates).reshape(-1, 6),
    coefficient_history=coefficient_history, coefficient_fits=np.asarray(coefficient_fits).reshape(-1, 4),
    assimilation_validation_losses=np.asarray(assimilation_validation_losses).reshape(-1, 2),
    assimilation_accepted=assimilation_accepted, initial_controls=initial_controls,
    ard_fit_trials=ard_fit_trials, ard_length_history=np.asarray(ard_length_history).reshape(-1, n_controls),
    ard_reference_history=np.asarray(ard_reference_history).reshape(-1, n_controls),
    trial_taus=trial_taus, trial_coeffs=trial_coeffs, initial_state=initial_state,
    dt=dt, model_dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt,
    alpha_cost=alpha_cost, pulse_switch_weight=pulse_switch_weight, search_bounds=search_bounds,
    gp_only=gp_only, use_gp_correction=use_gp_correction, update_feedforward=update_feedforward,
    alpha_gp=alpha_gp, gp_likelihood_steps=gp_likelihood_steps,
    feedforward=feedforward, assimilation_return_weight=assimilation_return_weight,
    gp_hyperparameter_history=gp_hyperparameter_history, final_gp_hyperparameters=final_gp_hyperparameters,
    gp_hyperparameter_names=['signal_std', 'length_multiplier', 'episode_noise_std'],
    plot_gains=plot_gains, plot_policies=plot_policies, plot_twin_scores=plot_twin_scores,
    surrogate_mean=mean, surrogate_objective_mean=plot_objective_mean, surrogate_std=std,
)
print(f'Saved {result_path}')

fig, ax = plt.subplots(4, 1, figsize=(9, 10))
trials = np.arange(1, n_trials + 1)
ax[0].plot(trials, objective_scores, 'o', label='Tested policy')
ax[0].plot(trials, np.minimum.accumulate(objective_scores), label='Best so far')
ax[0].set(xlabel='Plant trial', ylabel='Search objective')
ax[1].step(tau_trials + [n_trials], tau_history + [twin_tau], where='post', label='Twin estimate')
ax[1].set(xlabel='Plant trial', ylabel='Fan time constant (s)')
for axis, old, new, title in (
    (ax[2], baseline, best, 'Training fan profile'),
    (ax[3], baseline_validation, best_validation, 'Validation fan profile'),
):
    axis.plot(time, old[:, 0], label='Baseline')
    axis.plot(time, new[:, 0], label=f'Selected policy ({best_section})')
    axis.plot(time, reference, 'k--', label='Reference')
    axis.set(xlabel='Time (s)', ylabel='Lift (gf)', title=title)
for axis in ax:
    axis.grid(alpha=0.3)
    axis.legend()
fig.tight_layout()

# %% Final surrogate over the display grid
fig_surrogate, ax_surrogate = plt.subplots(figsize=(8, 6))
image = ax_surrogate.pcolormesh(kp_plot, ki_plot,
    plot_objective_mean.reshape(plot_points, plot_points).T, shading='nearest', cmap='viridis')
ax_surrogate.scatter(selected_policies[:, 0], selected_policies[:, 1],
    c='white', edgecolors='black', s=40, label='Tested gains (all R)' if optimize_r else 'Tested gains')
for i, (x, y) in enumerate(selected_policies[:, :2], start=1):
    ax_surrogate.annotate(
        str(i), (x, y),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=9,
        color='white'
    )
predicted_best = plot_gains[int(np.argmin(plot_objective_mean))]
ax_surrogate.scatter(*predicted_best, c='red', edgecolors='black', marker='*', s=160,
    label='Lowest predicted objective on display grid')
ax_surrogate.scatter(*best_policy[:2], c='yellow', edgecolors='black', marker='*', s=160,
    label=f'Selected policy ({best_section})')
ax_surrogate.set_xlabel('Kp')
ax_surrogate.set_ylabel('Ki')
ax_surrogate.set_title(f'Final surrogate at R={selected_r[best_trial]:.4g}')
ax_surrogate.legend()
cost_label = 'Predicted cost with gain penalty' if gain_edge_weight else 'Predicted episode cost'
fig_surrogate.colorbar(image, ax=ax_surrogate, label=cost_label)
fig_surrogate.tight_layout()
fig_surrogate.savefig(result_path.with_suffix('.png'), dpi=150)

plt.show()
