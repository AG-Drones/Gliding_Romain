"""Run continuous reinforcement twinning on the variable-pitch test bench."""
import signal
import sys
import time as clock
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
# Use a single checkout for the rig, encoder zero, calibration and reference.
# The analysis checkout has the older calibration 37. The Pi uses its local CODE.
CODE_DIR = HERE.parents[1]
lab_code = CODE_DIR.parent.with_name('Gliding_Romain') / 'CODE'
if CODE_DIR.parent.name == 'Gliding' and lab_code.is_dir():
    CODE_DIR = lab_code
EXPERIMENT_DIR = CODE_DIR / 'EXPERIMENT'
TWIN_DIR = CODE_DIR / 'SIMULATION' / 'TWIN2'
sys.path[:0] = [str(EXPERIMENT_DIR), str(TWIN_DIR)]

from TOOLBOX.UTILS.utils import loadPolarData, rawToForce
from controller import LiftPI, pulse_command, wing_model
from lift_reference import lift_reference
from validation_fan import fan_disturbance


# %% Settings

cal_nb, polar_nb = 1, 1
basis_type = 'lc_reduced'

dt, duration = 0.005, 15.
base_pi_dt, lqr_dt = 0.1, 0.01
use_pi_average = True  # Faster PI with a rolling mean instead of the exponential filter.
pi_fac = 3  # PI rate multiplier and number of fresh lift readings in the mean.
pi_multiplier = pi_fac if use_pi_average else 1
assert isinstance(pi_multiplier, int) and 1 <= pi_multiplier <= round(base_pi_dt / dt)
pi_dt = base_pi_dt / pi_multiplier
lqr_steps = round(lqr_dt / dt)
use_rate_anti_windup = True  # Limit integral growth to the motor travel available before the next PI update.
use_lift_filter   = True  # Exponential PI filter when use_pi_average is False.
lift_filter_alpha = 0.5  # Weight of the new measurement in the exponential average.

# Total training budget includes the randomized, repeated comparison at the end.
n_trials = 50
n_initial = 12
n_finalists, n_repeats = 3, 4
n_search = n_trials - n_finalists * n_repeats
if not 5 <= n_initial < n_search or n_finalists < 2 or n_repeats < 2:
    raise ValueError('Reserve search trials after initialization and at least two repeats per finalist.')
n_candidates, plot_points = 160, 15
best_section = 'repeat_mean'
baseline_gains = np.array([0., 0.])
gain_bounds = np.array([[0., 3.], [0., 30.]])
use_affine_feedforward = True
kappa_bounds = (0.5, 1.5)
zeta_bounds_deg = (-4., 4.)
baseline_kappa, baseline_zeta_deg = 1., 0.  # Unmodified inverse
optimize_r = False        # True adds R to either control law.
lqr_pulse_weight = 0.01
r_bounds         = (0.0001, 0.1)

gp_only = False
use_gp_correction = True
initial_length_scale = 0.35
ard_length_bounds = (0.10, 1.)
# Pooled within-gain standard deviation of this score in the December Kp sweep.
episode_noise_std = 14.5
run_seed = 0
rng = np.random.default_rng(7 + run_seed)

use_fan_delay              = True
fan_delay_s                = 0.61 if use_fan_delay else 0.
initial_tau                = 0.67 if use_fan_delay else 1.3
use_calibration_coeffs     = False  # True fits the initial lift polar to the calibration measurements.
# Experiment 10, fresh lift vs measured encoder pitch and delayed fan response.
# Min-max Ridge with alpha=1, pitch in rad, duty in percent. No prior NPZ needed on the Pi.
# Old data lack batch times. Approximate the midpoint with half the median 33.8 ms
# acquisition time in fan_delay_tau_20261219_141136, capped at half the delivery interval.
default_coeffs = np.array([-35.017238, -255.946854, 1.157324, 11.350316])
twin_tau                   = initial_tau
tau_bounds, accept_margin  = (0.3, 5.), 1e-3
fit_tau_after_steps_only   = True  # Score tau only during the first 1.5 s after each fan step.
update_trials = tuple(range(6, n_search + 1, 6))  # () for a fixed twin
# Keep the controller inverse fixed so repeating a policy repeats the same control law.
feedforward = True
polar_ridge_alpha          = 1.
polar_scaling              = 'minmax'
coefficient_scales         = np.array([40., 300., 2., 10.])

# Equal weight on immediate filtered tracking and persistent signed error.
use_filtered_lift_cost = True
tracking_window_s = 0.5
window_weight = 1 # J=0.5J_{\mathrm{filtered}}+0.5J_{\mathrm{window}} +J_{\alpha}+J_{\mathrm{pulse}}
alpha_cost          = 2.
pulse_switch_weight = 1.

# Fixed-pitch experiment, approximate lift fluctuations in gf at each duty.
noise_duties = np.array([35., 40., 50.])
noise_std_gf = np.array([8.5, 10.1, 17.4])
batch_duration_s = 0.0338
fresh_rate_hz = 19.3  # Starting estimate, replaced with observed PI slots after initialization.
max_lift_age_s = 0.5
use_twin_noise = True  # Simulated lift only. The bench already measures noisy lift.
N_MC = 5  # Number of noisy twin rollouts per policy.

encoder_port, fan_port = '/dev/ttyUSB1', '/dev/ttyUSB0'
times_per_sample = 3
nmean_angle = 10
motor_resolution, delay_motor = 1600, 1000
motor_step = np.deg2rad(360. / motor_resolution)
angle_limit = np.deg2rad(15.)
hard_pitch_limit = np.deg2rad(17.)
max_pulses = 1
settling_time = 4.

time = np.arange(0., duration, dt)
# Schedule from the episode start so a 33.3 ms period never drifts on the 5 ms grid.
pi_slots = np.arange(len(time)) * pi_multiplier // round(base_pi_dt / dt)
pi_ticks = np.flatnonzero(np.diff(pi_slots, prepend=-1))
pi_end_ticks = np.r_[pi_ticks[1:] - 1, len(time) - 1]
pi_intervals = np.r_[pi_dt, np.diff(pi_ticks) * dt]
reference = lift_reference(time, test_nb=1)
fan = np.rint(fan_disturbance(time, test_nb=1)).astype(int)
fan[fan == 30] = 35
validation_profile = fan_disturbance(time, test_nb=3)
validation_fan = np.rint(validation_profile).astype(int)


# %% Bench calibration and mechanical model
data_dir = EXPERIMENT_DIR / 'CALIBRATION' / 'data'
weight_dir = data_dir / 'weight_output' / f'CALIBRATION_{cal_nb}' / basis_type
polar_dir = data_dir / 'polar' / f'polar_{polar_nb}'
zero_path = EXPERIMENT_DIR / 'TOOLBOX' / 'ZERO_ENCODER' / 'zeroEncoder.npy'
zero_pitch = float(np.load(zero_path).item())
if not np.isfinite(zero_pitch):
    raise ValueError(f'Invalid encoder zero in {zero_path}')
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
# The bench resets to the encoder zero, even when the polar predicts a different trim.
initial_state = np.zeros(3)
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


pi_columns = slice(2, 4) if use_affine_feedforward else slice(0, 2)


def policy_r(policies):
    if not optimize_r:
        return np.full(policies.shape[:-1], lqr_pulse_weight)
    return 10. ** policies[..., -1]  # Optional log10(R) is always last.


def controller_model(policy):
    """Return the inverse model and its pitch correction for one policy or a batch."""
    if use_affine_feedforward:
        return initial_tau, initial_coeffs, policy[..., 0], np.deg2rad(policy[..., 1])
    return policy[..., 2], policy[..., 3:7].T, 1., 0.


def nominal_pitch_command(lift_ref, estimated_fan, coefficients, kappa, zeta):
    a0, a1, a2, a3 = coefficients
    inverse_pitch = (lift_ref - a0 - a2 * estimated_fan) / (a1 + a3 * estimated_fan)
    return np.clip(kappa * inverse_pitch + zeta, -angle_limit, angle_limit)


def filter_lift_for_pi(lift, previous, recent_lifts):
    if use_pi_average:
        recent_lifts.append(lift)
        return np.mean(recent_lifts, axis=0)
    if not use_lift_filter or previous is None:
        return lift
    return previous + lift_filter_alpha * (lift - previous)


def rate_aware_integral(previous, candidate, ki, proportional, motor, k, pulse_due):
    """Keep the PI integral from driving the target beyond the motor's reach."""
    # Count the remaining LQR slots, including the current one only if still available.
    slots = pi_end_ticks[pi_slots[k]] // lqr_steps - k // lqr_steps + int(pulse_due)
    travel = slots * max_pulses * motor_step
    gap = proportional + ki * previous - motor
    change = ki * (candidate - previous)
    # Allow recovery from either side. Never force the integral to cancel a feedforward step.
    allowed = np.clip(change, np.minimum(-travel - gap, 0.), np.maximum(travel - gap, 0.))
    return candidate - (change - allowed) / np.where(ki == 0., 1., ki)


def delayed_fan_command(commands):
    """Delay each model input on the dt grid, holding its initial duty before t=0."""
    if not use_fan_delay:
        return commands
    ticks = np.arange(np.shape(commands)[-1]) - round(fan_delay_s / dt)
    return np.take(commands, np.maximum(ticks, 0), axis=-1)


# %% Shared plant and twin tracking score
def tracking_terms(raw, filtered, t, targets, pulses, delivery):
    """Last axis is time. Pass only fresh observations, plus PI targets and LQR pulses."""
    ref = np.interp(t, time, reference)
    error = raw - ref
    raw_mse = np.mean(error**2, axis=-1)
    # The PI can only use the filtered lift at delivery.
    filtered_mse = np.mean((filtered - np.interp(delivery, time, reference))**2, axis=-1)
    # Average the errors within each window, so the reference has exactly the same timing.
    bins = np.floor(t / tracking_window_s).astype(int)
    starts = np.flatnonzero(np.diff(bins, prepend=-1))
    counts = np.diff(np.r_[starts, len(t)])
    window_error = np.add.reduceat(error, starts, axis=-1) / counts
    window_mse = np.mean(window_error**2, axis=-1)
    pitch_penalty = alpha_cost * np.mean(np.rad2deg(np.diff(targets, axis=-1))**2, axis=-1)
    pulse_penalty = pulse_switch_weight * np.mean(np.diff(pulses, axis=-1)**2, axis=-1)
    tracking = ((1. - window_weight) * filtered_mse + window_weight * window_mse
                if use_filtered_lift_cost else raw_mse)
    return np.stack([tracking + pitch_penalty + pulse_penalty, np.sqrt(raw_mse),
                     np.sqrt(filtered_mse), np.sqrt(window_mse), pitch_penalty, pulse_penalty], axis=-1)


metric_names = ['cost', 'raw_rmse_gf', 'filtered_rmse_gf', 'window_rmse_gf',
                'pitch_penalty', 'pulse_penalty']


def episode_metrics(record, lift_ticks, sample_times, lift_times):
    fresh = lift_ticks == np.arange(len(time))
    # A pulse may occupy either 5 ms slot in a 10 ms LQR interval.
    pulses = np.add.reduceat(record[:, 5], np.arange(0, len(time), lqr_steps))
    return tracking_terms(record[fresh, 0], record[fresh, 8], lift_times[fresh],
                          record[pi_end_ticks, 4], pulses, sample_times[fresh])


# %% Noisy closed-loop twin, vectorized over policies and Monte Carlo draws
def reading_schedule(ticks):
    # Snap the rig's accepted sample timestamps to the PI slots that consumed them.
    fresh = ticks == np.arange(len(time))
    return np.isin(np.arange(len(pi_ticks)), pi_slots[fresh])


fresh_slots = np.diff(np.floor(time[pi_ticks] * fresh_rate_hz), prepend=-1) > 0

delivery_times = time[pi_ticks[fresh_slots]]
previous = np.r_[0., delivery_times[:-1]]
capture_times = previous + 0.5 * np.minimum(batch_duration_s, delivery_times - previous)


def capture_grid(slot_mask, midpoints):
    # Use the nearest model tick, bounded between consecutive deliveries to keep it causal.
    delivered = pi_ticks[slot_mask]
    return np.clip(np.rint(midpoints / dt).astype(int), np.r_[0, delivered[:-1] + 1], delivered)


def twin_costs(policies):
    policies = np.atleast_2d(policies)
    if gp_only:
        return np.zeros(len(policies))
    draws = N_MC if use_twin_noise else 1
    n = len(policies)
    batch = np.tile(policies, (draws, 1))
    state = np.tile(initial_state, (len(batch), 1))
    gains = np.array([lqr_gain(float(weight)) for weight in policy_r(batch)])
    kp, ki = np.deg2rad(batch[:, pi_columns]).T
    fan_tau, inverse_coeffs, kappa, zeta = controller_model(batch)
    actual_fan = float(fan[0])
    estimated_fan = np.full(len(batch), actual_fan)
    # Recreate identical random draws across candidates, batches and twin updates.
    noise = np.random.default_rng([run_seed, 4]).standard_normal((len(pi_ticks), draws))
    recent = deque(maxlen=pi_multiplier)
    pi_lift = None
    integral = np.zeros(len(batch))
    filtered = np.empty((len(pi_ticks), len(batch)))
    raw = np.empty_like(filtered)
    targets = np.empty_like(filtered)
    pulses = np.zeros((len(time[::lqr_steps]), len(batch)), dtype=np.int8)
    rate = np.zeros(len(batch))
    capture = np.zeros(len(time), dtype=bool)
    capture[capture_grid(fresh_slots, capture_times)] = True
    for k, command in enumerate(delayed_fan_command(fan)):
        if capture[k]:
            sampled = twin_lift(state[:, 0], actual_fan, twin_coeffs)
            std = np.interp(actual_fan, noise_duties, noise_std_gf)
        j = pi_slots[k]
        if k == pi_ticks[j]:
            if fresh_slots[j]:
                lift = sampled
                if use_twin_noise:
                    lift += np.repeat(std * noise[j], n)
                pi_lift = filter_lift_for_pi(lift, pi_lift, recent)
                raw[j], filtered[j] = lift, pi_lift

            nominal = 0.
            if feedforward:
                nominal = nominal_pitch_command(reference[k], estimated_fan, inverse_coeffs, kappa, zeta)
            # Same normalized error and conditional integration as LiftPI.command.
            error = (reference[k] - pi_lift) / 40.
            candidate = np.clip(integral + pi_intervals[j] * error, -2., 2.)
            proportional = nominal + kp * error
            requested = proportional + ki * candidate
            excess = requested - np.clip(requested, -angle_limit, angle_limit)
            candidate = np.where(excess * ki * (candidate - integral) <= 0., candidate, integral)
            if use_rate_anti_windup:
                candidate = rate_aware_integral(integral, candidate, ki, proportional,
                                                state[:, 2], k, k % lqr_steps == 0)
            integral = candidate
            targets[j] = np.clip(proportional + ki * integral, -angle_limit, angle_limit)

        pulse = 0.
        if k % lqr_steps == 0:
            # Use the same filtered finite-difference rate as the encoder loop.
            pitch, _, motor = state.T
            u = (gains[:, 0] * (targets[j] - pitch) - gains[:, 1] * rate
                 + gains[:, 2] * (targets[j] - motor))
            lo = np.maximum(-max_pulses, np.ceil((-angle_limit - motor) / motor_step - 1e-10))
            hi = np.minimum(max_pulses, np.floor((angle_limit - motor) / motor_step + 1e-10))
            pulse = np.clip(np.rint(u), lo, hi)
            pulse = np.where((np.abs(pitch) >= angle_limit) & (pulse * pitch > 0.), 0., pulse)
            pulses[k // lqr_steps] = pulse
            pulse = pulse[:, None]
        next_state = state @ A.T + pulse * B.ravel()
        rate += 0.3 * ((next_state[:, 0] - state[:, 0]) / dt - rate)
        state = next_state
        actual_fan += dt / twin_tau * (command - actual_fan)
        estimated_fan += dt / fan_tau * (command - estimated_fan)

    terms = tracking_terms(raw[fresh_slots].T, filtered[fresh_slots].T, capture_times,
                           targets.T, pulses.T, time[pi_ticks[fresh_slots]])
    return terms[:, 0].reshape(draws, n).mean(axis=0)


# %% Real plant
def read_one(cell):
    return cell.get_raw_data(times=times_per_sample), clock.perf_counter()


def acquisition_timeout(*_):
    raise TimeoutError('No fresh lift or the encoder or motor stopped responding.')


def arm_timer(seconds):
    # On the Raspberry Pi interrupt blocked serial reads, including retries in the driver.
    if hasattr(signal, 'setitimer'):
        signal.setitimer(signal.ITIMER_REAL, seconds)


# Allow transient lift up to twice the largest absolute lift in the calibration polars.
lift_limit_gpt = 2. * np.max(np.abs(table))  # gf, verify this margin on the bench


def read_lift_gpt(readings, wing_angle):
    """Return calibrated lift in gf, or None if the batch has no reliable majority."""
    if basis_type == 'lc_reduced':
        readings = readings[:4]  # Only these cells enter the calibration.
    if any(np.size(cell) != times_per_sample for cell in readings):
        return None
    samples = np.column_stack(readings).astype(float, copy=False)
    required = times_per_sample // 2 + 1
    samples = samples[np.isfinite(samples).all(axis=1)]
    if len(samples) < required:
        return None

    # Per-cell Hampel filter within this batch, independent of offset and sign.
    center = np.median(samples, axis=0)
    deviation = np.abs(samples - center)
    sigma = 1.4826 * np.median(deviation, axis=0)
    # A zero MAD means a majority agree exactly. Keep that common value.
    valid = deviation <= 3.5 * sigma
    if np.any(valid.sum(axis=0) < required):
        return None
    clean = np.where(valid, samples, center)

    forces = rawToForce(clean.T, ridge_model, basis_type=basis_type, scaler=scaler)
    lift_samples = forces[0] - lift_no_flow(np.rad2deg(wing_angle))
    # A faulty majority can fool the median even when the batch is tightly clustered.
    plausible = np.isfinite(lift_samples) & (np.abs(lift_samples) <= lift_limit_gpt)
    if plausible.sum() < required:
        return None
    return float(np.median(lift_samples[plausible]))


def read_pitch():
    pitch = np.deg2rad(get_positionDegree(ser_encoder) - zero_pitch)
    if not np.isfinite(pitch) or abs(pitch) > hard_pitch_limit:
        stop_fan(ser_fan)
        raise RuntimeError(f'Pitch safety limit reached: {np.rad2deg(pitch):.2f} deg')
    return pitch


def plant_episode(policy, fan_command, *, smooth_fan=False):
    if not np.all(np.isfinite(policy)) or not np.all((fan_command >= 0.) & (fan_command <= 50.)):
        raise ValueError('Invalid policy or fan duty outside the rig range')
    controller = LiftPI(*policy[pi_columns])
    gain = lqr_gain(float(policy_r(policy)))
    setDelayMotor_arduino(ser_encoder, 10000)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch)
    setDelayMotor_arduino(ser_encoder, delay_motor)
    arm_timer(max_lift_age_s)
    read_pitch()
    arm_timer(0.)
    duty = int(np.rint(fan_command[0]))
    set_allfans(ser_fan, duty, sleepTime=0.)
    clock.sleep(settling_time)
    arm_timer(max_lift_age_s)

    pitch = np.mean([read_pitch() for _ in range(nmean_angle)])
    state = np.array([pitch, 0., pitch])
    for _ in range(3):
        batches = lc_pool.map(read_one, hx_list, timeout=max_lift_age_s)
        lift = read_lift_gpt([values for values, _ in batches], pitch)
        if lift is not None:
            break
    else:
        stop_fan(ser_fan)
        raise RuntimeError('No valid initial lift after three batches')
    pi_lift = lift
    recent_lifts = deque([lift], maxlen=pi_multiplier)
    target = pitch
    estimated_fan = float(duty)
    model_duty = duty
    pending_duties = deque()
    fan_tau, inverse_coeffs, kappa, zeta = controller_model(policy)
    # Keep the replay grid even when the Arduino takes longer than one tick.
    history = np.empty((len(time), 9))
    sample_times = np.full(len(time), np.nan)
    lift_ticks = np.empty(len(time), dtype=int)
    lift_times = np.zeros(len(time))  # Acquisition midpoint in s, separate from the PI delivery tick.
    history[0] = [lift, *state, target, 0, duty, estimated_fan, pi_lift]
    sample_times[0] = 0.
    lift_ticks[0] = lift_tick = 0
    previous_k = -1
    lqr_starts = []
    last_pi = 0.
    last_lift_time = 0.
    pending_reads = []
    overruns = late_lift_reads = rejected_lift_reads = 0
    t0 = clock.perf_counter()
    deadline = t0 + duration
    arm_timer(max_lift_age_s)
    while (tick_start := clock.perf_counter()) < deadline:
        pitch = read_pitch()
        elapsed = clock.perf_counter() - t0
        if elapsed - last_lift_time > max_lift_age_s:
            raise RuntimeError(f'No fresh lift for {max_lift_age_s} s. Stopping the episode.')
        if elapsed >= duration:
            break
        k = time.searchsorted(elapsed, side='right') - 1
        if k == previous_k:
            # Encoder jitter can put two reads in the same slot.
            clock.sleep(max(0., (k + 1) * dt - elapsed))
            continue
        if previous_k >= 0:
            interval = elapsed - sample_times[previous_k]
            pitch_rate = (pitch - state[0]) / interval
            state[1] += 0.3 * (pitch_rate - state[1])
            # Split the actual elapsed interval if a delayed step falls inside it.
            start = sample_times[previous_k]
            while pending_duties and pending_duties[0][0] <= elapsed:
                change_time, next_duty = pending_duties.popleft()
                estimated_fan += (change_time - start) / fan_tau * (model_duty - estimated_fan)
                start, model_duty = change_time, next_duty
            estimated_fan += (elapsed - start) / fan_tau * (model_duty - estimated_fan)
        state[0] = pitch
        sample_times[k] = elapsed

        # Interpolate the smooth profile before rounding. Keep duty steps exact.
        command = (int(np.rint(np.interp(elapsed, time, fan_command))) if smooth_fan
                   else int(fan_command[k]))
        if previous_k < 0 or pi_slots[k] != pi_slots[previous_k]:
            if pending_reads:
                if all(read.done() for read in pending_reads):
                    readings, ends = zip(*(read.result() for read in pending_reads))
                    midpoint = (batch_start + max(ends)) * 0.5 - t0
                    # Use the pitch at acquisition for the no-flow correction too.
                    recent = slice(max(0, int((batch_start - t0) / dt) - 1), k)
                    valid = np.isfinite(sample_times[recent])
                    pitch_at_read = np.interp(midpoint, np.r_[sample_times[recent][valid], elapsed],
                                              np.r_[history[recent, 1][valid], pitch])
                    new_lift = read_lift_gpt(readings, pitch_at_read)
                    if new_lift is not None:
                        lift = new_lift
                        pi_lift = filter_lift_for_pi(lift, pi_lift, recent_lifts)
                        lift_tick = k
                        lift_times[k] = midpoint
                        last_lift_time = elapsed
                        arm_timer(max_lift_age_s)
                    else:
                        # Keep the previous reading and its tick so assimilation skips this batch.
                        rejected_lift_reads += 1
                    pending_reads = []
                else:
                    late_lift_reads += 1
            if not pending_reads and pi_slots[k] < pi_slots[-1]:
                # Start the next batch while the fast LQR loop keeps running.
                batch_start = clock.perf_counter()
                pending_reads = [lc_pool.submit(read_one, cell) for cell in hx_list]
            lift_ref = np.interp(elapsed, time, reference)
            nominal_pitch = 0.
            if feedforward:
                nominal_pitch = nominal_pitch_command(
                    lift_ref, estimated_fan, inverse_coeffs, kappa, zeta)
            pi_interval = pi_dt if previous_k < 0 else elapsed - last_pi
            previous_integral = controller.integral
            target = controller.command(pi_lift, lift_ref, pi_interval, angle_limit, nominal_pitch)
            if use_rate_anti_windup:
                proportional = nominal_pitch + controller.kp * ((lift_ref - pi_lift) / 40.)
                controller.integral = rate_aware_integral(
                    previous_integral, controller.integral, controller.ki, proportional,
                    state[2], k, k // lqr_steps > previous_k // lqr_steps)
                target = np.clip(proportional + controller.ki * controller.integral, -angle_limit, angle_limit)
            last_pi = elapsed
        lift_ticks[k] = lift_tick

        pulse = 0
        if k // lqr_steps > previous_k // lqr_steps:
            # Include the encoder read and PI work for this LQR cycle, even with no pulse.
            lqr_starts.append(tick_start - t0)
            requested = pulse_command(state, target, gain, motor_step, angle_limit, max_pulses)
            pulse = int(np.sign(requested))

        if command != duty:
            duty = int(command)
            set_allfans(ser_fan, duty, sleepTime=0.)
            # Only the estimator waits. The physical fans receive the command immediately.
            if use_fan_delay:
                pending_duties.append((elapsed + fan_delay_s, duty))
            else:
                model_duty = duty
        history[k] = [lift, *state, target, pulse, duty, estimated_fan, pi_lift]
        if pulse:
            # The hardware direction is opposite to the model pulse sign.
            moveOneStepWait_arduino(ser_encoder, -pulse)
            state[2] += motor_step * pulse
        previous_k = k

        remaining = min(tick_start + dt, deadline) - clock.perf_counter()
        if remaining > 0.:
            clock.sleep(remaining)
        else:
            overruns += 1

    read_pitch()
    if not lqr_starts or duration - last_lift_time > max_lift_age_s:
        raise RuntimeError('Incomplete episode. Check the encoder and balance.')
    arm_timer(0.)
    stop_smoothfan(ser_fan, duty)
    stop_fan(ser_fan)
    for read in pending_reads:
        read.result(timeout=max_lift_age_s)
    if overruns:
        print(f'{overruns} control intervals exceeded {dt:.3f} s', flush=True)
    if late_lift_reads:
        print(f'{late_lift_reads} PI updates reused the previous lift sample', flush=True)
    if rejected_lift_reads:
        print(f'{rejected_lift_reads} lift batches rejected by the filter', flush=True)
    # Hold the last reading across missed slots, including its original timestamp.
    # A pulse changes the motor position once and must never be repeated in replay.
    missed = np.isnan(sample_times)
    source = np.maximum.accumulate(np.where(missed, 0, np.arange(len(time))))
    history[missed] = history[source[missed]]
    history[missed, 3] += motor_step * history[missed, 5]
    history[missed, 5] = 0.
    mean_dt_lqr = np.mean(np.diff(lqr_starts)) if len(lqr_starts) > 1 else np.nan
    delivered = lift_ticks[source]
    return history, sample_times[source], delivered, mean_dt_lqr, lift_times[delivered]


def polar_matrix(alpha, duty):
    return np.column_stack([np.ones(alpha.size), alpha, duty, duty * alpha])


def replay_matrix(tau, fan_command, encoder_angles, lift_ticks, sample_times, lift_times):
    """Polar features using predicted airflow, never the plant's hidden fan state."""
    b = dt / tau
    # A missed slot can delay a step. Replay the duty actually sent in each trial.
    fan_command = delayed_fan_command(fan_command)
    initial_duty = fan_command[:, :1]
    airflow = initial_duty + lfilter([0., b], [1., -(1. - b)], fan_command - initial_duty, axis=1)
    # Keep the initial reading and each new lift sample once, even if its value repeats.
    fresh = lift_ticks == np.arange(fan_command.shape[1])
    # The encoder and model grids are faster than the balance. Align them with acquisition.
    alpha = np.concatenate([np.interp(t[m], ts, angle) for t, m, ts, angle in
                            zip(lift_times, fresh, sample_times, encoder_angles)])
    duty = np.concatenate([np.interp(t[m], time, air) for t, m, air in zip(lift_times, fresh, airflow)])
    return polar_matrix(alpha, duty), fresh


def fit_polar_ridge(matrix, measured_lift):
    """Use the same feature scaling and Ridge penalty for calibration and replay."""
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
    ridge.fit(scaled_features, measured_lift)
    scaled_coefficients = np.r_[ridge.intercept_, ridge.coef_]
    # Undo feature scaling so the twin can use alpha and duty directly.
    slopes = scaled_coefficients[1:] / scale
    return np.r_[scaled_coefficients[0] - offset @ slopes, slopes]


def assimilate(records, ticks, times, lift_times):
    """Fit fresh, raw lift on alternate episodes and compare on the same held-out episodes."""
    training, validation = records[::2], records[1::2]
    duty = training[..., 6]
    fresh = ticks[::2] == np.arange(len(time))
    tau_mask = np.ones(fresh.sum(), dtype=bool)
    if fit_tau_after_steps_only:
        steps = np.diff(duty, axis=1, prepend=duty[:, :1]) != 0
        response = np.where(steps, times[::2] + fan_delay_s, -np.inf)
        age = lift_times[::2] - np.maximum.accumulate(response, axis=1)
        tau_mask = ((age >= 0.) & (age < 1.5))[fresh]

    def fit(tau):
        matrix, _ = replay_matrix(tau, duty, training[..., 1], ticks[::2],
                                  times[::2], lift_times[::2])
        lift = training[..., 0][fresh]
        coeffs = fit_polar_ridge(matrix, lift)
        return coeffs, (matrix @ coeffs - lift)[tau_mask]

    def held_out(tau, coeffs):
        matrix, mask = replay_matrix(tau, validation[..., 6], validation[..., 1], ticks[1::2],
                                     times[1::2], lift_times[1::2])
        return np.mean((matrix @ coeffs - validation[..., 0][mask])**2)

    tau = twin_tau
    if tau_mask.any():
        result = minimize_scalar(lambda x: np.mean(fit(x)[1]**2), bounds=tau_bounds, method='bounded')
        # A fit stuck at either limit is poor evidence for changing the measured fan response.
        if result.success and not np.isclose(result.x, tau_bounds, atol=1e-4).any():
            tau = result.x
        else:
            print('Fan fit reached a bound or failed. Keeping the last tau.', flush=True)
    coeffs, _ = fit(tau)
    return tau, coeffs, held_out(twin_tau, twin_coeffs), held_out(tau, coeffs)


# %% Initial aerodynamic coefficients for the twin and controller inverse
if use_calibration_coeffs:
    # Each duty has its own measured pitch angles. Use them before interpolation.
    alpha_cal = np.deg2rad(np.concatenate(pitch_list))
    duty_cal = np.repeat(duties, [len(pitch) for pitch in pitch_list])
    lift_cal = np.concatenate([forces[0] - lift_no_flow(pitch)
                               for pitch, forces in zip(pitch_list, force_polars)])
    initial_coeffs = fit_polar_ridge(polar_matrix(alpha_cal, duty_cal), lift_cal)
    print('Calibration polar [a0,a1,a2,a3]:', np.round(initial_coeffs, 4), flush=True)
else:
    initial_coeffs = default_coeffs.copy()
if not np.all(np.isfinite(initial_coeffs)) or np.any(initial_coeffs[1] + initial_coeffs[3] * duties <= 0.):
    raise ValueError('The initial polar must have a positive lift slope over the fan range.')
twin_coeffs = initial_coeffs.copy()


# %% Continuous candidates and twin predictions
search_bounds = gain_bounds
control_names = ['Kp', 'Ki']
if use_affine_feedforward:
    search_bounds = np.vstack([kappa_bounds, zeta_bounds_deg, gain_bounds])
    control_names = ['kappa', 'zeta_deg'] + control_names
if optimize_r:
    search_bounds = np.vstack([search_bounds, np.log10(r_bounds)])
    control_names.append('log10_R')
lower, upper = search_bounds.T
control_span = upper - lower
n_controls = len(search_bounds)
if use_affine_feedforward:
    # The fixed inverse needs no extra columns in the GP input.
    control_columns = list(range(n_controls))
    policy_offset, policy_scale = lower, control_span
else:
    control_columns = [0, 1, 7] if optimize_r else [0, 1]
    policy_offset = np.r_[lower[:2], initial_tau, initial_coeffs, lower[2:]]
    policy_scale = np.r_[control_span[:2], tau_bounds[1] - tau_bounds[0],
                         coefficient_scales, control_span[2:]]


def pack_policies(controls, controller_tau, controller_coeffs):
    """Include the controller model in the archive only for the original law."""
    controls = np.atleast_2d(controls)
    if use_affine_feedforward:
        return controls
    return np.column_stack([controls[:, :2], np.full(len(controls), controller_tau),
                            np.tile(controller_coeffs, (len(controls), 1)), controls[:, 2:]])


def latin_hypercube(n):
    if n == 0:
        return np.empty((0, n_controls))
    ranks = np.column_stack([rng.permutation(n) for _ in range(n_controls)])
    return (ranks + rng.random(ranks.shape)) / n


def initial_design():
    # Compare Kp with Ki and the inverse held fixed, then explore all coordinates.
    gains = np.array([baseline_gains, [0., 10.], [1., 10.], [2., 10.], [3., 10.]])
    if use_affine_feedforward:
        gains = np.column_stack([np.tile([baseline_kappa, baseline_zeta_deg], (len(gains), 1)), gains])
    if optimize_r:
        gains = np.column_stack([gains, np.full(len(gains), np.log10(lqr_pulse_weight))])
    return np.vstack([np.clip(gains, lower, upper),
                      lower + control_span * latin_hypercube(n_initial - len(gains))])


def new_candidates(center):
    # Global proposals, local perturbations and one-coordinate sweeps around the incumbent.
    unit = (center - lower) / control_span
    points = latin_hypercube(n_candidates)
    count = n_candidates // 3
    points[:count] = np.clip(unit + rng.normal(0., 0.14, (count, n_controls)), 0., 1.)
    for j in range(n_controls):
        start = count + j * 9
        points[start:start + 9] = unit
        points[start:start + 9, j] = np.linspace(0., 1., 9)
    return lower + points * control_span


def fit_surrogate(policies, scores, virtual):
    """Fit the residual to plant data with one length scale per normalized control."""
    virtual = np.asarray(virtual)
    if not gp_only and not use_gp_correction:
        def predict(points, twin):
            return np.asarray(twin), np.zeros(len(points))
        return predict, np.full(3, np.nan), np.full(n_controls, np.nan), np.array([0., 1.])

    y = np.asarray(scores)
    centered = virtual - virtual.mean()
    # Shrink an uncertain trend toward zero. A flat twin cannot amplify measurement noise.
    slope = np.clip(centered @ (y - y.mean()) / (centered @ centered + len(y) * episode_noise_std**2),
                    0., 2.)
    offset = y.mean() - slope * virtual.mean()
    residual = y - offset - slope * virtual
    scale = max(np.std(residual), episode_noise_std)

    def normalize(points):
        return (points[:, control_columns] - lower) / control_span

    kernel = Matern(length_scale=np.full(n_controls, initial_length_scale),
                    length_scale_bounds=ard_length_bounds, nu=2.5)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=(episode_noise_std / scale)**2)
    gp.fit(normalize(policies), residual / scale)

    def predict(points, twin):
        mean, std = gp.predict(normalize(points), return_std=True)
        return offset + slope * np.asarray(twin) + scale * mean, scale * std

    lengths = gp.kernel_.length_scale
    hyperparameters = np.array([scale, np.mean(lengths), episode_noise_std])
    return predict, hyperparameters, lengths, np.array([offset, slope])


def propose(archive, scores, virtual, trial):
    predict, params, lengths, trend = fit_surrogate(archive, scores, virtual)
    estimated, _ = predict(archive, virtual)
    incumbent = np.argmin(estimated)
    controls = new_candidates(archive[incumbent, control_columns])
    proposals = pack_policies(controls, initial_tau, initial_coeffs)
    simulated = twin_costs(proposals)
    mean, std = predict(proposals, simulated)
    distance = np.linalg.norm((controls[:, None] - archive[None, :, control_columns])
                              / control_span, axis=-1).min(axis=1)
    acquisition = -mean
    if gp_only or use_gp_correction:
        # Use the posterior incumbent, not the luckiest single measurement.
        std = np.maximum(std, 1e-10)
        improvement = estimated[incumbent] - mean
        z = improvement / std
        acquisition = improvement * norm.cdf(z) + std * norm.pdf(z)
    acquisition[distance < 1e-6] = -np.inf
    index = np.argmax(acquisition)
    if (gp_only or use_gp_correction) and (trial - n_initial + 1) % 5 == 0:
        # Explore an uncertain, separated policy with a competitive lower confidence bound.
        allowed = distance > 0.15
        if allowed.any():
            index = np.argmin(np.where(allowed, mean - 2. * std, np.inf))
    return proposals[index], simulated[index], controls, simulated, acquisition, params, lengths, trend, index


def shortlist(archive, scores, virtual):
    # The unmodified inverse always gets a fair repeat comparison.
    predict, *_ = fit_surrogate(archive, scores, virtual)
    mean, _ = predict(archive, virtual)
    ranking = np.r_[np.argmin(mean), np.argmin(scores), np.argsort(mean)]
    chosen = [0]
    unit = (archive[:, control_columns] - lower) / control_span
    for i in ranking:
        if np.min(np.linalg.norm(unit[chosen] - unit[i], axis=1)) >= 0.08:
            chosen.append(i)
        if len(chosen) == n_finalists:
            return np.array(chosen)
    raise ValueError('Too few distinct policies for the requested finalist count.')


def select_repeated(scores, order):
    """Only the new, randomized repeats count. Return a representative run of the winner."""
    rows = np.arange(n_search, n_trials).reshape(order.shape)
    indices = np.take_along_axis(rows, np.argsort(order, axis=1), axis=1)
    costs = np.asarray(scores)[indices]
    means = costs.mean(axis=0)
    winner = int(np.argmin(means))
    block = np.argmin(np.abs(costs[:, winner] - means[winner]))
    return indices[block, winner], indices, costs, means, winner


# %% Hardware setup and plant trials
if __name__ == '__main__':
    import serial
    from TOOLBOX.ENCODER.encoder import get_positionDegree
    from TOOLBOX.FAN_ARRAY.fan import set_allfans, stop_fan, stop_smoothfan
    from TOOLBOX.FUNCTIONS.functionBank import (
        gotoPitchAngle_arduino, moveOneStepWait_arduino, setDelayMotor_arduino,
        setToleranceMotor_arduino,
    )
    from TOOLBOX.LOAD_CELLS.calibration import setup_and_reset_balance

    print(f'Using {EXPERIMENT_DIR}, encoder zero {zero_pitch:.4f} deg', flush=True)
    print(f'Encoder {encoder_port}, fan {fan_port}. {n_trials} training + 4 validation runs.', flush=True)
    output_dir = HERE / 'output_data'
    output_dir.mkdir(exist_ok=True)
    result_path = output_dir / f'reinforcement_twinning_exp3_{clock.strftime("%Y%m%d_%H%M%S")}.npz'
    checkpoint = result_path.with_suffix('.partial.npz')
    initial_controls = initial_design()
    initial_policies = pack_policies(initial_controls, initial_tau, initial_coeffs)
    initial_scores = twin_costs(initial_policies)
    selected_policies, measured_scores, episodes, twin_scores = [], [], [], []
    episode_times, episode_lift_ticks, episode_lift_times = [], [], []
    plant_dt_lqr = []  # Mean start-to-start LQR interval in seconds for each training episode.
    tau_trials, tau_history = [0], [twin_tau]
    coefficient_history, coefficient_fits = [twin_coeffs.copy()], []
    candidate_pools = np.full((n_trials, n_candidates, n_controls), np.nan)
    proposal_lower = np.full((n_trials, n_controls), np.nan)
    proposal_upper = np.full_like(proposal_lower, np.nan)
    candidate_twin_scores = np.full((n_trials, n_candidates), np.nan)
    ei_history = np.full((n_trials, n_candidates), np.nan)
    gp_hyperparameter_history = np.full((n_trials, 3), np.nan)
    proposal_index = np.full(n_trials, -1, dtype=int)
    metrics = np.empty((n_trials, len(metric_names)))
    trial_taus = np.zeros(n_trials)
    trial_coeffs = np.zeros((n_trials, 4))
    controller_tau, controller_coeffs = initial_tau, initial_coeffs
    updates = []
    assimilation_validation_losses, assimilation_accepted = [], []
    lengths_history = np.full((n_trials, n_controls), np.nan)
    trend_history = np.full((n_trials, 2), np.nan)
    validation_order = np.array([[0, 1], [1, 0]])
    validation_runs = [[None, None], [None, None]]

    with ExitStack() as hardware:
        ser_encoder = hardware.enter_context(serial.Serial(encoder_port, 115200, timeout=1))
        ser_fan = hardware.enter_context(serial.Serial(fan_port, 115200, timeout=1))
        hx_list = setup_and_reset_balance(channel='A', gain=128)
        if basis_type == 'lc_reduced':
            hx_list = hx_list[:4]
        lc_pool = hardware.enter_context(ThreadPoolExecutor(max_workers=len(hx_list)))
        # Stop first on interruption, before waiting for outstanding balance reads.
        hardware.callback(stop_fan, ser_fan)
        if hasattr(signal, 'setitimer'):
            previous_handler = signal.signal(signal.SIGALRM, acquisition_timeout)
            hardware.callback(signal.signal, signal.SIGALRM, previous_handler)
            hardware.callback(arm_timer, 0.)
        arm_timer(8.)  # Allow the Arduino to reboot when opening the port.
        get_positionDegree(ser_encoder)
        get_positionDegree(ser_encoder)
        arm_timer(0.)
        setToleranceMotor_arduino(ser_encoder, np.rad2deg(motor_step))

        for trial in range(n_trials):
            trial_taus[trial], trial_coeffs[trial] = twin_tau, twin_coeffs
            if trial < n_initial:
                phase = 'initial'
                policy, virtual_score = initial_policies[trial], initial_scores[trial]
            elif trial < n_search:
                phase = 'search'
                (policy, virtual_score, candidate_pools[trial], candidate_twin_scores[trial],
                 ei_history[trial], gp_hyperparameter_history[trial], lengths_history[trial],
                 trend_history[trial], proposal_index[trial]) = propose(
                    np.asarray(selected_policies), measured_scores, twin_scores, trial)
                proposal_lower[trial], proposal_upper[trial] = lower, upper
            else:
                phase = 'repeat'
                if trial == n_search:
                    finalists = shortlist(np.asarray(selected_policies), measured_scores, twin_scores)
                    order = np.array([rng.permutation(n_finalists) for _ in range(n_repeats)])
                    print('Finalists from trials', finalists + 1, flush=True)
                source = finalists[order.ravel()[trial - n_search]]
                policy, virtual_score = selected_policies[source], twin_scores[source]

            print(f'Trial {trial + 1}/{n_trials} ({phase})  {np.round(policy, 4)}', flush=True)
            record, sample_times, lift_ticks, mean_dt_lqr, lift_times = plant_episode(policy, fan)
            metrics[trial] = episode_metrics(record, lift_ticks, sample_times, lift_times)
            plant_dt_lqr.append(mean_dt_lqr)
            episodes.append(record)
            episode_times.append(sample_times)
            episode_lift_ticks.append(lift_ticks)
            episode_lift_times.append(lift_times)
            selected_policies.append(policy.copy())
            measured_scores.append(metrics[trial, 0])
            twin_scores.append(virtual_score)
            print(f'Cost {metrics[trial, 0]:.2f}, RMSE in gf (raw, filtered, window) '
                  f'{metrics[trial, 1:4].round(2)}, fresh readings {reading_schedule(lift_ticks).sum()}',
                  flush=True)

            # Snapshot outside the control loop. Keep it until the full archive is written.
            if (trial + 1) % 5 == 0 or trial + 1 == n_trials:
                np.savez(checkpoint, time=time, reference=reference, fan_command=fan,
                         selected_policies=selected_policies, measured_scores=measured_scores,
                         episodes=episodes, episode_times=episode_times, episode_lift_ticks=episode_lift_ticks,
                         episode_lift_times=episode_lift_times,
                         plant_dt_lqr=plant_dt_lqr, initial_coeffs=initial_coeffs, initial_tau=initial_tau,
                         twin_tau=twin_tau, twin_coeffs=twin_coeffs, fan_delay_s=fan_delay_s)

            if gp_only or trial >= n_search:
                continue
            rescore = False
            if trial + 1 == n_initial:
                # Replay a real acquisition pattern with the median fresh sample count.
                schedules = np.array([reading_schedule(t) for t in episode_lift_ticks])
                median = np.argsort(schedules.sum(axis=1))[len(schedules) // 2]
                fresh_slots = schedules[median]
                fresh = episode_lift_ticks[median] == np.arange(len(time))
                capture_times = episode_lift_times[median][fresh]
                rescore = True
            if trial + 1 in update_trials:
                fitted_tau, fitted_coeffs, old_loss, new_loss = assimilate(
                    np.stack(episodes), np.stack(episode_lift_ticks), np.stack(episode_times),
                    np.stack(episode_lift_times))
                previous_tau = twin_tau
                positive = np.all(fitted_coeffs[1] + fitted_coeffs[3] * duties > 0.)
                accepted = new_loss < old_loss - accept_margin and positive
                if accepted:
                    twin_tau, twin_coeffs = fitted_tau, fitted_coeffs.copy()
                    rescore = True
                tau_trials.append(trial + 1)
                tau_history.append(twin_tau)
                coefficient_history.append(twin_coeffs.copy())
                coefficient_fits.append(fitted_coeffs)
                updates.append([trial + 1, previous_tau, fitted_tau, twin_tau,
                                np.sqrt(old_loss), np.sqrt(new_loss)])
                assimilation_validation_losses.append([old_loss, new_loss])
                assimilation_accepted.append(accepted)
                print(f'Held-out RMSE {np.sqrt(old_loss):.2f} -> {np.sqrt(new_loss):.2f} gf, '
                      f'accepted={accepted}, retained tau={twin_tau:.3f} s', flush=True)
            if rescore:
                if trial + 1 < n_initial:
                    initial_scores = twin_costs(initial_policies)
                    twin_scores = initial_scores[:trial + 1].tolist()
                else:
                    twin_scores = twin_costs(selected_policies).tolist()

        best_trial, repeat_indices, repeat_costs, repeat_means, winner = select_repeated(
            measured_scores, order)
        selected_policies = np.asarray(selected_policies)
        best_policy = selected_policies[best_trial]
        print('Repeated training costs (mean +/- SD)', flush=True)
        for i, index in enumerate(finalists):
            print(f'{selected_policies[index].round(4)}  {repeat_means[i]:.2f} +/- '
                  f'{repeat_costs[:, i].std(ddof=1):.2f}', flush=True)
        print(f'Selected {best_policy.round(4)}. Checking the smooth fan disturbance.', flush=True)
        # Validation cannot influence the selection. Reverse the order in the second pair.
        for pair, sequence in enumerate(validation_order):
            for i in sequence:
                policy = (selected_policies[0], best_policy)[i]
                validation_runs[pair][i] = plant_episode(policy, validation_profile, smooth_fan=True)
        setDelayMotor_arduino(ser_encoder, 10000)
        gotoPitchAngle_arduino(ser_encoder, zero_pitch)
        setDelayMotor_arduino(ser_encoder, delay_motor)


# %% Save the full experiment, with the original first validation pair available to exp2 plots
if __name__ == '__main__':
    predict, final_gp_hyperparameters, final_lengths, final_trend = fit_surrogate(
        selected_policies, measured_scores, twin_scores)
    posterior_objectives, _ = predict(selected_policies, twin_scores)
    objective_scores = np.asarray(measured_scores)
    tracking_rmse = metrics[:, 1]
    selected = selected_policies[:, pi_columns]
    selected_r = policy_r(selected_policies)
    best_policy = selected_policies[best_trial]
    best_gains = selected[best_trial]
    best_r = selected_r[best_trial]
    baseline, best = episodes[0], episodes[best_trial]

    # Report the tuned parameters in physical units, including R rather than log10(R).
    parameter_names = control_names.copy()
    selected_parameters = selected_policies[:, control_columns].copy()
    if optimize_r:
        parameter_names[-1] = 'R'
        selected_parameters[:, -1] = selected_r
    best_parameters = selected_parameters[best_trial]
    if use_affine_feedforward:
        controller_tau_history = np.full(n_trials, initial_tau)
        controller_coeff_history = np.tile(initial_coeffs, (n_trials, 1))
    else:
        controller_tau_history = selected_policies[:, 2]
        controller_coeff_history = selected_policies[:, 3:7]

    (baseline_validation, baseline_validation_time, baseline_validation_lift_ticks,
     baseline_validation_dt_lqr, baseline_validation_lift_times) = validation_runs[0][0]
    (best_validation, best_validation_time, best_validation_lift_ticks,
     best_validation_dt_lqr, best_validation_lift_times) = validation_runs[0][1]
    validation_metrics = np.array([[episode_metrics(h, ticks, t, mid) for h, t, ticks, _, mid in pair]
                                   for pair in validation_runs])
    validation_costs, validation_rmse = validation_metrics[0, :, :2].T
    for name, row in zip(['Baseline', 'Selected'], validation_metrics.mean(axis=0)):
        print(f'{name} validation mean cost {row[0]:.2f}, RMSE in gf (raw, filtered, window) '
              f'{row[1:4].round(2)}', flush=True)

    # Hold all other controls at their selected values on the Kp–Ki surrogate map.
    kp_plot = np.linspace(*gain_bounds[0], plot_points)
    ki_plot = np.linspace(*gain_bounds[1], plot_points)
    plot_gains = np.array([(kp, ki) for kp in kp_plot for ki in ki_plot])
    plot_controls = np.tile(best_policy[control_columns], (len(plot_gains), 1))
    plot_controls[:, pi_columns] = plot_gains
    plot_policies = pack_policies(plot_controls, controller_tau, controller_coeffs)
    plot_twin_scores = twin_costs(plot_policies)
    mean, std = predict(plot_policies, plot_twin_scores)
    plot_objective_mean = mean

    np.savez_compressed(
        result_path, time=time, reference=reference, fan_command=fan, validation_fan=validation_fan,
        metric_names=metric_names, metrics=metrics, validation_metrics=validation_metrics,
        validation_order=validation_order, validation_costs=validation_costs,
        validation_records=[[run[0] for run in pair] for pair in validation_runs],
        validation_times=[[run[1] for run in pair] for pair in validation_runs],
        validation_lift_ticks=[[run[2] for run in pair] for pair in validation_runs],
        validation_acquisition_times=[[run[4] for run in pair] for pair in validation_runs],
        validation_lqr_intervals=[[run[3] for run in pair] for pair in validation_runs],
        n_search=n_search, n_finalists=n_finalists, n_repeats=n_repeats, finalist_trials=finalists,
        repeat_order=order, repeat_indices=repeat_indices, repeat_costs=repeat_costs,
        repeat_means=repeat_means, winning_finalist=winner,
        tracking_window_s=tracking_window_s, window_weight=window_weight,
        capture_times=capture_times, fresh_slots=fresh_slots, noise_duties=noise_duties, noise_std_gf=noise_std_gf,
        episode_noise_std=episode_noise_std, trend_history=trend_history, final_trend=final_trend,
        ard_length_history=lengths_history, final_lengths=final_lengths, ard_length_bounds=ard_length_bounds,
        zero_pitch_deg=zero_pitch, angle_limit_rad=angle_limit, motor_step_rad=motor_step,
        history_columns=['lift_gf', 'wing_rad', 'wing_rad_s', 'motor_rad', 'target_rad',
                         'pulses', 'fan_command_pct', 'estimated_fan_pct', 'filtered_lift_gf'],
        use_lift_filter=use_pi_average or use_lift_filter, lift_filter_alpha=lift_filter_alpha,
        use_pi_average=use_pi_average, pi_fac=pi_fac, base_pi_dt=base_pi_dt,
        use_rate_anti_windup=use_rate_anti_windup,
        pi_ticks=pi_ticks, times_per_sample=times_per_sample,
        episodes=episodes, episode_times=episode_times, episode_lift_ticks=episode_lift_ticks,
        plant_dt_lqr=plant_dt_lqr, validation_plant_dt_lqr=[baseline_validation_dt_lqr, best_validation_dt_lqr],
        gain_bounds=gain_bounds, initial_gains=initial_controls[:, pi_columns],
        use_affine_feedforward=use_affine_feedforward, control_names=control_names, control_columns=control_columns,
        parameter_names=parameter_names, selected_parameters=selected_parameters, best_parameters=best_parameters,
        selected_policies=selected_policies, selected_r=selected_r, best_policy=best_policy,
        selected_gains=selected, best_gains=best_gains, best_r=best_r,
        policy_offset=policy_offset, policy_scale=policy_scale,
        episode_lift_times=episode_lift_times, proposal_index=proposal_index,
        fresh_lift_cost=True, use_filtered_lift_cost=use_filtered_lift_cost,
        tracking_rmse=tracking_rmse, validation_rmse=validation_rmse,
        best_trial=best_trial, best_section=best_section, measured_scores=measured_scores,
        posterior_objectives=posterior_objectives,
        objective_scores=objective_scores, twin_scores=twin_scores,
        baseline_validation=baseline_validation, best_validation=best_validation,
        baseline_validation_time=baseline_validation_time, best_validation_time=best_validation_time,
        baseline_validation_lift_ticks=baseline_validation_lift_ticks,
        best_validation_lift_ticks=best_validation_lift_ticks,
        candidate_pools=candidate_pools, candidate_twin_scores=candidate_twin_scores,
        proposal_lower=proposal_lower, proposal_upper=proposal_upper, expected_improvement=ei_history,
        use_fan_delay=use_fan_delay, fan_delay_s=fan_delay_s,
        initial_tau=initial_tau, initial_coeffs=initial_coeffs, twin_tau=twin_tau, twin_coeffs=twin_coeffs,
        controller_tau=controller_tau, controller_coeffs=controller_coeffs,
        controller_tau_history=controller_tau_history, controller_coeff_history=controller_coeff_history,
        tau_trials=tau_trials, tau_history=tau_history, tau_updates=np.asarray(updates).reshape(-1, 6),
        coefficient_history=coefficient_history, coefficient_fits=np.asarray(coefficient_fits).reshape(-1, 4),
        assimilation_validation_losses=np.asarray(assimilation_validation_losses).reshape(-1, 2),
        assimilation_accepted=np.asarray(assimilation_accepted, dtype=bool), initial_controls=initial_controls,
        use_calibration_coeffs=use_calibration_coeffs, cal_nb=cal_nb, polar_nb=polar_nb,
        polar_ridge_alpha=polar_ridge_alpha, polar_scaling=polar_scaling,
        polar_alpha_unit='rad', polar_duty_unit='percent',
        trial_taus=trial_taus, trial_coeffs=trial_coeffs, initial_state=initial_state,
        dt=dt, model_dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt,
        n_candidates=n_candidates, n_initial=n_initial, n_trials=n_trials, run_seed=run_seed,
        use_twin_noise=use_twin_noise, N_MC=N_MC,
        lqr_pulse_weight=lqr_pulse_weight, optimize_r=optimize_r, r_bounds=r_bounds,
        alpha_cost=alpha_cost, pulse_switch_weight=pulse_switch_weight, search_bounds=search_bounds,
        gp_only=gp_only, use_gp_correction=use_gp_correction, update_feedforward=False,
        feedforward=feedforward, assimilation_return_weight=0.,
        gp_hyperparameter_history=gp_hyperparameter_history, final_gp_hyperparameters=final_gp_hyperparameters,
        gp_hyperparameter_names=['signal_std', 'mean_length_scale', 'episode_noise_std'],
        plot_gains=plot_gains, plot_policies=plot_policies, plot_twin_scores=plot_twin_scores,
        surrogate_mean=mean, surrogate_objective_mean=plot_objective_mean, surrogate_std=std,
    )
    print(f'Saved {result_path}')
    checkpoint.unlink()


# %% Tracking and surrogate plots
if __name__ == '__main__':
    fig, ax = plt.subplots(4, 1, figsize=(10, 11), constrained_layout=True)
    trials = np.arange(1, n_trials + 1)
    ax[0].plot(trials[:n_search], measured_scores[:n_search], 'o', label='Search')
    for i, index in enumerate(finalists):
        label = f'Trial {index + 1} repeated, mean {repeat_means[i]:.1f}'
        ax[0].plot(repeat_indices[:, i] + 1, repeat_costs[:, i], '.-', label=label)
    ax[0].plot(best_trial + 1, measured_scores[best_trial], 'k*', ms=12, label='Selected repeat')
    ax[0].set(xlabel='Plant trial', ylabel='Tracking cost')
    ax[1].step(tau_trials + [n_trials], tau_history + [twin_tau], where='post', label='Twin estimate')
    ax[1].set(xlabel='Plant trial', ylabel='Fan time constant (s)')
    # Show the individual fresh measurements, with the three-reading mean used by the PI.
    for axis, title, old, new in [
        (ax[2], 'Training', (baseline, episode_times[0], episode_lift_ticks[0], episode_lift_times[0]),
         (best, episode_times[best_trial], episode_lift_ticks[best_trial], episode_lift_times[best_trial])),
        (ax[3], 'Validation, first pair',
         (baseline_validation, baseline_validation_time, baseline_validation_lift_ticks, baseline_validation_lift_times),
         (best_validation, best_validation_time, best_validation_lift_ticks, best_validation_lift_times)),
    ]:
        for color, name, (h, t, ticks, mid) in [('C0', 'Baseline', old), ('C1', 'Selected', new)]:
            fresh = ticks == np.arange(len(time))
            axis.scatter(mid[fresh], h[fresh, 0], color=color, alpha=0.25, s=6)
            axis.plot(t[fresh], h[fresh, 8], color=color, label=f'{name} PI lift')
        axis.plot(time, reference, 'k--', label='Reference')
        axis.set(xlabel='Elapsed time (s)', ylabel='Lift (gf)', title=title)
    for axis in ax:
        axis.grid(alpha=0.3)
        axis.legend(ncol=2, fontsize=8)
    fig.savefig(result_path.with_name(result_path.stem + '_tracking.png'), dpi=150)

    mode_name = 'GP only' if gp_only else ('Reinforcement twinning' if update_trials else 'GP + fixed model')
    if not gp_only and not use_gp_correction:
        mode_name = 'Adaptive twin only' if update_trials else 'Fixed twin only'
    slice_label = f'R={best_r:.4g}'
    if use_affine_feedforward:
        slice_label = f'κ={best_policy[0]:.3f}, ζ={best_policy[1]:.3f}°, {slice_label}'
    fig_surrogate, ax_surrogate = plt.subplots(figsize=(8, 6))
    image = ax_surrogate.pcolormesh(kp_plot, ki_plot,
        plot_objective_mean.reshape(plot_points, plot_points).T, shading='nearest', cmap='viridis')
    tested_label = 'Tested gains (all R)' if optimize_r else 'Tested gains'
    if use_affine_feedforward:
        tested_label = 'Tested gains (all κ, ζ and R)' if optimize_r else 'Tested gains (all κ and ζ)'
    ax_surrogate.scatter(selected[:, 0], selected[:, 1],
        c='white', edgecolors='black', s=40, label=tested_label)
    for i, (x, y) in enumerate(selected[:, :2], start=1):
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
    ax_surrogate.scatter(*best_gains, c='yellow', edgecolors='black', marker='*', s=160,
        label=f'Selected policy ({best_section})')
    ax_surrogate.set_xlabel('Kp')
    ax_surrogate.set_ylabel('Ki')
    ax_surrogate.set_title(f'Final surrogate ({mode_name}) at {slice_label}')
    ax_surrogate.legend()
    cost_label = 'Predicted episode cost'
    fig_surrogate.colorbar(image, ax=ax_surrogate, label=cost_label)
    fig_surrogate.tight_layout()
    fig_surrogate.savefig(result_path.with_suffix('.png'), dpi=150)

    plt.show()
