"""Repeat one fixed policy and fan profile on the real bench. No training or validation."""
import sys
import time as clock
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import serial
from scipy.linalg import solve_discrete_are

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
from validation_fan import fan_disturbance


# %% Fixed experiment
n_episodes = 15
# Confirmed winner of 8_twinaveragecost_sameDisturbance.npz (trial 19, one-based).
# Embedded so the Raspberry Pi does not need the training archive.
kappa, zeta_deg = 0.9112708667642053, -0.2548518997309923
kp, ki = 1.7094362584893785, 5.659317162905508
policy = np.array([kappa, zeta_deg, kp, ki])
lqr_pulse_weight = 0.01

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
use_lift_filter   = True  # Exponential PI filter when use_pi_average is False.
lift_filter_alpha = 0.5  # Weight of the new measurement in the exponential average.
use_fan_delay              = True
fan_delay_s                = 0.61 if use_fan_delay else 0.
initial_tau    = 0.45 if use_fan_delay else 1.3
initial_coeffs = np.array([-21.92, -207.44, 1.08, 10.04])
controller_delay = fan_delay_s
alpha_cost          = 2.
pulse_switch_weight = 1.
cost_bin        = 0.2   # s. Low-pass on the error: hides sensor noise, but the cost no longer resolves responses faster than this.
pulse_weight    = 0.01  # gf^2 per motor pulse per episode. Prices the lift ripple that actuation adds to the reading (about 0.26 in the raw cost).
encoder_port, fan_port = '/dev/ttyUSB1', '/dev/ttyUSB0'
# Keep the raw sample rate per load cell close to the original 5 per 100 ms.
times_per_sample = 3 #max(1, round(5 / pi_multiplier))
nmean_angle = 10
motor_resolution, delay_motor = 1600, 1000
motor_step = np.deg2rad(360. / motor_resolution)
angle_limit = np.deg2rad(15.)
hard_pitch_limit = np.deg2rad(17.)
max_pulses = 1
pi_rate_scale = 1.
settling_time = 4.

time = np.arange(0., duration, dt)
# Schedule from the episode start so a 33.3 ms period never drifts on the 5 ms grid.
pi_slots = np.arange(len(time)) * pi_multiplier // round(base_pi_dt / dt)
pi_ticks = np.flatnonzero(np.diff(pi_slots, prepend=-1))
pi_end_ticks = np.r_[pi_ticks[1:] - 1, len(time) - 1]
reference = lift_reference(time, test_nb=1)
fan = np.rint(fan_disturbance(time, test_nb=1)).astype(int)
fan[fan == 30] = 35
n_windows = int(np.ceil(duration / cost_bin - 1e-9))
window_time = (np.arange(n_windows) + 0.5) * cost_bin


# %% Same pitch controller, calibration and plant loop as reinforcement_twinning_exp2_claude.py
class RateAwareLiftPI(LiftPI):
    """LiftPI whose target is also limited in speed, as the pitch motor is (one pulse per LQR step at most).

    LiftPI freezes its integrator only when the target would pass the pitch angle limit. After a fast change of the
    nominal pitch the target runs ahead of the motor for a few tenths of a second and the integrator winds up
    meanwhile. Here the target follows the motor's top speed and that speed limit counts as saturation in the same
    conditional-integration test.
    """

    def __init__(self, kp_deg, ki_deg_per_s, rate_limit, angle=None):
        self.rate_limit = rate_limit
        super().__init__(kp_deg, ki_deg_per_s)
        self.previous = angle  # The first target starts from the motor angle: it cannot jump either.

    def reset(self):
        super().reset()
        self.previous = None

    def command(self, lift_g, reference_g, dt, angle_limit, nominal_pitch):
        error = (reference_g - lift_g) / 40.
        candidate = np.clip(self.integral + dt * error, -2., 2.)
        proportional = nominal_pitch + self.kp * error
        raw = proportional + self.ki * candidate
        low, high = -angle_limit, angle_limit
        if self.previous is not None:
            step = self.rate_limit * dt
            low, high = max(low, self.previous - step), min(high, self.previous + step)
        limited = np.clip(raw, low, high)
        if (raw - limited) * self.ki * (candidate - self.integral) <= 0.:
            self.integral = candidate
        self.previous = np.clip(proportional + self.ki * self.integral, low, high)
        return self.previous


pi_rate_limit = pi_rate_scale * max_pulses * motor_step / lqr_dt  # rad/s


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
A, B = wing_model(dt, motor_step)
Ad = np.linalg.matrix_power(A, lqr_steps)
Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
slope = (calibration_lift(trim + 1e-4, fan[0]) - calibration_lift(trim - 1e-4, fan[0])) / 2e-4
Q = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2,
             0.05 / np.deg2rad(12.)**2])


@lru_cache(maxsize=2048)
def lqr_gain(weight):
    R = np.array([[weight]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()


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


def read_one(cell):
    return cell.get_raw_data(times=times_per_sample)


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
    if abs(pitch) > hard_pitch_limit:
        stop_fan(ser_fan)
        raise RuntimeError(f'Pitch safety limit reached: {np.rad2deg(pitch):.2f} deg')
    return pitch


def plant_episode(policy, fan_command):
    gain = lqr_gain(lqr_pulse_weight)
    setDelayMotor_arduino(ser_encoder, 10000)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch)
    setDelayMotor_arduino(ser_encoder, delay_motor)
    duty = int(np.rint(fan_command[0]))
    set_allfans(ser_fan, duty, sleepTime=0.)
    clock.sleep(settling_time)

    pitch = np.mean([read_pitch() for _ in range(nmean_angle)])
    state = np.array([pitch, 0., pitch])
    for _ in range(3):
        lift = read_lift_gpt(list(lc_pool.map(read_one, hx_list)), pitch)
        if lift is not None:
            break
    else:
        stop_fan(ser_fan)
        raise RuntimeError('No valid initial lift after three batches')
    pi_lift = lift
    recent_lifts = deque([lift], maxlen=pi_multiplier)
    target = pitch
    controller = RateAwareLiftPI(*policy[2:4], rate_limit=pi_rate_limit, angle=pitch)
    estimated_fan = float(duty)
    model_duty = duty
    pending_duties = deque()
    fan_tau, inverse_coeffs = initial_tau, initial_coeffs
    kappa, zeta = policy[0], np.deg2rad(policy[1])
    # Keep the replay grid even when the Arduino takes longer than one tick.
    history = np.empty((len(time), 9))
    pi_integral = np.zeros(len(time))  # Integrator state of the PI at each tick.
    sample_times = np.full(len(time), np.nan)
    lift_ticks = np.empty(len(time), dtype=int)
    history[0] = [lift, *state, target, 0, duty, estimated_fan, pi_lift]
    sample_times[0] = 0.
    lift_ticks[0] = lift_tick = 0
    previous_k = -1
    lqr_starts = []
    last_pi = 0.
    pending_reads = []
    overruns = late_lift_reads = rejected_lift_reads = 0
    t0 = clock.perf_counter()
    deadline = t0 + duration
    while (tick_start := clock.perf_counter()) < deadline:
        pitch = read_pitch()
        elapsed = clock.perf_counter() - t0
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

        command = int(fan_command[k])
        if previous_k < 0 or pi_slots[k] != pi_slots[previous_k]:
            if pending_reads:
                if all(read.done() for read in pending_reads):
                    new_lift = read_lift_gpt([read.result() for read in pending_reads], pitch)
                    if new_lift is not None:
                        lift = new_lift
                        pi_lift = filter_lift_for_pi(lift, pi_lift, recent_lifts)
                        lift_tick = k
                    else:
                        # Keep the previous reading and its tick so assimilation skips this batch.
                        rejected_lift_reads += 1
                    pending_reads = []
                else:
                    late_lift_reads += 1
            if not pending_reads and pi_slots[k] < pi_slots[-1]:
                # Start the next batch while the fast LQR loop keeps running.
                pending_reads = [lc_pool.submit(read_one, cell) for cell in hx_list]
            lift_ref = np.interp(elapsed, time, reference)
            nominal_pitch = nominal_pitch_command(
                lift_ref, estimated_fan, inverse_coeffs, kappa, zeta)
            pi_interval = pi_dt if previous_k < 0 else elapsed - last_pi
            target = controller.command(pi_lift, lift_ref, pi_interval, angle_limit, nominal_pitch)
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
                pending_duties.append((elapsed + controller_delay, duty))
            else:
                model_duty = duty
        history[k] = [lift, *state, target, pulse, duty, estimated_fan, pi_lift]
        pi_integral[k] = controller.integral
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
    stop_smoothfan(ser_fan, duty)
    stop_fan(ser_fan)
    for read in pending_reads:
        read.result()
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
    pi_integral[missed] = pi_integral[source[missed]]
    mean_dt_lqr = np.mean(np.diff(lqr_starts)) if len(lqr_starts) > 1 else np.nan
    return history, sample_times[source], lift_ticks[source], mean_dt_lqr, pi_integral


# %% Instantaneous reward
def episode_rewards(history, times, ticks):
    """Reward is minus cost. Each window contributes to the sum R = -J."""
    fresh = ticks == np.arange(len(time))
    t = times[fresh]
    error = history[fresh, 0] - np.interp(t, time, reference)
    lift_reward = np.full(len(time), np.nan)  # No new measurement at held ticks.
    lift_reward[fresh] = -error**2

    windows = np.floor(t / cost_bin).astype(int)
    counts = np.bincount(windows, minlength=n_windows)
    sums = np.bincount(windows, weights=error, minlength=n_windows)
    used = counts > 0
    tracking = np.zeros(n_windows)
    tracking[used] = (sums[used] / counts[used])**2 / used.sum()

    # Keep the original PI and LQR normalizations. Charge each change at its later tick.
    penalty = pulse_weight * np.abs(history[:, 5])
    angle_changes = np.diff(np.rad2deg(history[pi_end_ticks, 4]))
    pulse_changes = np.diff(history[::lqr_steps, 5])
    penalty[pi_end_ticks[1:]] += alpha_cost * angle_changes**2 / len(angle_changes)
    penalty[lqr_steps::lqr_steps] += pulse_switch_weight * pulse_changes**2 / len(pulse_changes)
    actuation = np.bincount(np.floor(times / cost_bin).astype(int), weights=penalty, minlength=n_windows)
    return lift_reward, actuation, -(tracking + actuation)


# %% Run the same 15 s experiment repeatedly
output_dir = HERE / 'output_data'
output_dir.mkdir(exist_ok=True)
result_path = output_dir / f'repeat_policy_exp_{clock.strftime("%Y%m%d_%H%M%S")}.npz'
ser_encoder = serial.Serial(encoder_port, 115200, timeout=1)
ser_fan = serial.Serial(fan_port, 115200, timeout=1)
hx_list = setup_and_reset_balance(channel='A', gain=128)
lc_pool = ThreadPoolExecutor(max_workers=len(hx_list))
get_positionDegree(ser_encoder)
get_positionDegree(ser_encoder)
setToleranceMotor_arduino(ser_encoder, np.rad2deg(motor_step))

episodes, episode_times, episode_lift_ticks = [], [], []
plant_dt_lqr, episode_integral = [], []
fresh_lift_reward, actuation_cost, instantaneous_reward = [], [], []
try:
    for episode in range(n_episodes):
        print(f'Episode {episode + 1}/{n_episodes}', flush=True)
        record, times, ticks, mean_dt, integral = plant_episode(policy, fan)
        lift_reward, penalties, reward = episode_rewards(record, times, ticks)
        episodes.append(record)
        episode_times.append(times)
        episode_lift_ticks.append(ticks)
        plant_dt_lqr.append(mean_dt)
        episode_integral.append(integral)
        fresh_lift_reward.append(lift_reward)
        actuation_cost.append(penalties)
        instantaneous_reward.append(reward)
        print(f'  Return = {reward.sum():.3f}, mean LQR interval = {1000 * mean_dt:.3f} ms', flush=True)
finally:
    stop_fan(ser_fan)
    lc_pool.shutdown()
    ser_encoder.close()
    ser_fan.close()

# %% Save the full histories as well as the fresh readings and window contributions
np.savez_compressed(
    result_path, time=time, reference=reference, fan_command=fan,
    history_columns=['lift_gf', 'wing_rad', 'wing_rad_s', 'motor_rad', 'target_rad',
                     'pulses', 'fan_command_pct', 'estimated_fan_pct', 'filtered_lift_gf'],
    episodes=episodes, episode_times=episode_times, episode_lift_ticks=episode_lift_ticks,
    episode_integral=episode_integral, plant_dt_lqr=plant_dt_lqr,
    fresh_lift_reward=fresh_lift_reward, instantaneous_reward=instantaneous_reward,
    actuation_cost=actuation_cost, window_time=window_time, cost_bin=cost_bin,
    episode_returns=np.sum(instantaneous_reward, axis=1), n_episodes=n_episodes,
    policy=policy, parameter_names=['kappa', 'zeta_deg', 'Kp', 'Ki'], lqr_pulse_weight=lqr_pulse_weight,
    dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt, pi_ticks=pi_ticks, pi_fac=pi_fac,
    times_per_sample=times_per_sample, alpha_cost=alpha_cost, pulse_weight=pulse_weight,
    pulse_switch_weight=pulse_switch_weight, controller_tau=initial_tau, controller_delay=controller_delay,
    controller_coeffs=initial_coeffs, zero_pitch=zero_pitch, cal_nb=cal_nb, polar_nb=polar_nb)
print(f'Saved {result_path}')
