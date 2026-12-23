"""Compare trials 9, 10 and 21 on the bench, with no training or policy updates.

Run this file on the Raspberry Pi with the usual calibration and hardware.
Each of four gusts is repeated three times per controller in a balanced order.
The original NPZ and planning CSVs are not required on the Pi.
"""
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


# %% Fixed policies and experimental design
# Full-precision rows from selected_policies[trial_numbers - 1]. Trial IDs are one-based.
source_archive = '8_twinaveragecost_sameDisturbance.npz'
trial_numbers = np.array([9, 10, 21])
parameter_names = ['kappa', 'zeta_deg', 'Kp', 'Ki']
policies = np.array([
    [0.8159132487863923, -2.363672952005177, 1.3443899125421266, 13.203856895623824],  # 9: Pure GP
    [0.9755534808490529, 0.5356731938815873, 1.5937052409023689, 2.7441805292094235],  # 10: Adaptive twin
    [0.9977385275389282, 2.213601196622635, 0.25676382577896173, 18.974349313956296],  # 21: Adaptive and fixed twins with GP
])

# Rows are gusts. Each group of three is one round, in execution order.
trial_order = np.array([
    [[10, 21, 9], [9, 10, 21], [21, 9, 10]],
    [[21, 10, 9], [10, 9, 21], [9, 21, 10]],
    [[9, 10, 21], [10, 21, 9], [21, 9, 10]],
    [[10, 9, 21], [21, 10, 9], [9, 21, 10]],
])
# Each pair gives the step time in seconds and the commanded duty in percent.
gust_steps = [
    [(0., 46), (4., 38)],
    [(0., 44), (7.5, 39), (10.5, 46)],
    [(0., 46), (3., 39), (6., 49), (8., 40), (9.5, 49)],
    [(0., 38), (2.5, 46), (4.5, 36), (8., 46), (10., 38), (11.5, 44)],
]

# %% Same timing, inverse polar, motor and lift processing as the archived run
cal_nb, polar_nb = 1, 1
basis_type = 'lc_reduced'
encoder_port, fan_port = '/dev/ttyUSB1', '/dev/ttyUSB0'
dt, duration = 0.005, 15.
base_pi_dt, lqr_dt = 0.1, 0.01
pi_fac = 3
pi_dt = base_pi_dt / pi_fac
lqr_steps = round(lqr_dt / dt)
lqr_pulse_weight = 0.01
initial_tau, controller_delay = 0.45, 0.61
initial_coeffs = np.array([-21.92, -207.44, 1.08, 10.04])
times_per_sample = 3
cost_bin = 0.2
alpha_cost, pulse_switch_weight, pulse_weight = 2., 1., 0.01
nmean_angle = 10
motor_resolution, delay_motor = 1600, 1000
motor_step = np.deg2rad(360. / motor_resolution)
angle_limit = np.deg2rad(15.)
hard_pitch_limit = np.deg2rad(17.)
max_pulses = 1
pi_rate_scale = 1.  # Target slew limit as a fraction of the motor's top speed, max_pulses * motor_step / lqr_dt (22.5 deg/s).
settling_time = 4.

time = np.arange(0., duration, dt)
# Schedule from the episode start so a 33.3 ms period never drifts on the 5 ms grid.
pi_slots = np.arange(len(time)) * pi_fac // round(base_pi_dt / dt)
pi_ticks = np.flatnonzero(np.diff(pi_slots, prepend=-1))
pi_end_ticks = np.r_[pi_ticks[1:] - 1, len(time) - 1]
reference = lift_reference(time, test_nb=1)


validation_profiles = np.zeros((len(gust_steps), len(time)), dtype=int)
for profile, steps in zip(validation_profiles, gust_steps):
    for start, duty in steps:
        profile[time >= start] = duty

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


nominal_duty = 40  # LQR linearization duty stays fixed across gusts.
trim = np.clip(np.interp(reference[0], [calibration_lift(a, nominal_duty) for a in angles], angles),
               -angle_limit, angle_limit)


A, B = wing_model(dt, motor_step)
Ad = np.linalg.matrix_power(A, lqr_steps)
Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
slope = (calibration_lift(trim + 1e-4, nominal_duty) - calibration_lift(trim - 1e-4, nominal_duty)) / 2e-4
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


# %% Real plant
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
    recent_lifts = deque([lift], maxlen=pi_fac)
    target = pitch
    controller = RateAwareLiftPI(*policy[2:4], rate_limit=pi_rate_limit, angle=pitch)
    estimated_fan = float(duty)
    model_duty = duty
    pending_duties = deque()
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
                estimated_fan += (change_time - start) / initial_tau * (model_duty - estimated_fan)
                start, model_duty = change_time, next_duty
            estimated_fan += (elapsed - start) / initial_tau * (model_duty - estimated_fan)
        state[0] = pitch
        sample_times[k] = elapsed

        command = int(fan_command[k])
        if previous_k < 0 or pi_slots[k] != pi_slots[previous_k]:
            if pending_reads:
                if all(read.done() for read in pending_reads):
                    new_lift = read_lift_gpt([read.result() for read in pending_reads], pitch)
                    if new_lift is not None:
                        lift = new_lift
                        recent_lifts.append(lift)
                        pi_lift = np.mean(recent_lifts)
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
            nominal_pitch = nominal_pitch_command(lift_ref, estimated_fan, initial_coeffs, kappa, zeta)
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
            pending_duties.append((elapsed + controller_delay, duty))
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


def pooled_tracking_mse(histories, lift_ticks, sample_times):
    """Binned tracking error of the bench episodes of one policy, with all their fresh readings averaged per cost_bin window."""
    errors, bins = [], []
    for history, ticks, times in zip(histories, lift_ticks, sample_times):
        fresh = np.asarray(ticks) == np.arange(len(reference))
        t = np.asarray(times)[fresh]
        errors.append(history[fresh, 0] - np.interp(t, time, reference))
        bins.append(np.floor(t / cost_bin).astype(int))
    errors, bins = np.concatenate(errors), np.concatenate(bins)
    total, count = np.bincount(bins, weights=errors), np.bincount(bins)
    used = count > 0
    return np.mean((total[used] / count[used])**2)


def actuation_cost(history):
    target_changes = np.diff(np.rad2deg(history[pi_end_ticks, 4]))
    pulse_changes = np.diff(history[::lqr_steps, 5])
    return (alpha_cost * np.mean(target_changes**2)
            + pulse_switch_weight * np.mean(pulse_changes**2)
            + pulse_weight * np.abs(history[:, 5]).sum())


# %% Storage in validation format: [policy, gust, repeat, tick, column]
output_dir = HERE / 'output_data'
output_dir.mkdir(exist_ok=True)
result_path = output_dir / f'compare_trials_9_10_21_{clock.strftime("%Y%m%d_%H%M%S")}.npz'
history_columns = ['lift_gf', 'wing_rad', 'wing_rad_s', 'motor_rad', 'target_rad',
                   'pulses', 'fan_command_pct', 'estimated_fan_pct', 'filtered_lift_gf']
n_policies, n_gusts, n_repeats = len(policies), len(gust_steps), trial_order.shape[1]
shape = (n_policies, n_gusts, n_repeats)
records = np.full((*shape, len(time), len(history_columns)), np.nan)
sample_times = np.full((*shape, len(time)), np.nan)
lift_ticks = np.full((*shape, len(time)), -1, dtype=int)
integrals = np.full_like(sample_times, np.nan)
plant_dt_lqr = np.full(shape, np.nan)
episode_costs = np.full(shape, np.nan)
tracking = np.full(shape[:2], np.nan)
costs = np.full(shape[:2], np.nan)
pulses = np.full(shape[:2], np.nan)


def save_results(completed_gusts):
    # Replace the checkpoint only after the new archive has been written.
    temp_path = result_path.with_suffix('.tmp.npz')
    np.savez_compressed(
        temp_path, time=time, reference=reference, history_columns=history_columns,
        source_archive=source_archive, trial_numbers=trial_numbers, trial_order=trial_order,
        selected_policies=policies, parameter_names=parameter_names, completed_gusts=completed_gusts,
        validation_profiles=validation_profiles, validation_repeats=n_repeats,
        validation_all_records=records, validation_all_times=sample_times, validation_all_ticks=lift_ticks,
        validation_all_integrals=integrals, validation_all_dt_lqr=plant_dt_lqr,
        validation_episode_costs=episode_costs, validation_costs=costs,
        validation_tracking=tracking, validation_pulses=pulses,
        mean_costs=costs[:, :completed_gusts].mean(axis=1),
        mean_pulses=pulses[:, :completed_gusts].mean(axis=1),
        dt=dt, lqr_dt=lqr_dt, pi_dt=pi_dt, pi_fac=pi_fac, base_pi_dt=base_pi_dt, pi_ticks=pi_ticks,
        times_per_sample=times_per_sample, pi_rate_limit=pi_rate_limit, lqr_pulse_weight=lqr_pulse_weight,
        use_binned_cost=True, pool_trial_lift=True, cost_bin=cost_bin, alpha_cost=alpha_cost,
        pulse_switch_weight=pulse_switch_weight, pulse_weight=pulse_weight,
        controller_tau=initial_tau, controller_delay=controller_delay, controller_coeffs=initial_coeffs,
        zero_pitch=zero_pitch, cal_nb=cal_nb, polar_nb=polar_nb)
    temp_path.replace(result_path)
    print(f'Saved {completed_gusts}/{n_gusts} gusts to {result_path}', flush=True)


# %% Bench comparison
with serial.Serial(encoder_port, 115200, timeout=1) as ser_encoder, serial.Serial(
        fan_port, 115200, timeout=1) as ser_fan:
    hx_list = setup_and_reset_balance(channel='A', gain=128)
    get_positionDegree(ser_encoder)
    get_positionDegree(ser_encoder)
    setToleranceMotor_arduino(ser_encoder, np.rad2deg(motor_step))

    with ThreadPoolExecutor(max_workers=len(hx_list)) as lc_pool:
        episode = 0
        try:
            for v, profile in enumerate(validation_profiles):
                for r, order in enumerate(trial_order[v]):
                    for trial in order:
                        p = trial_numbers.tolist().index(trial)
                        episode += 1
                        print(f'Episode {episode}/{trial_order.size} | gust {v+1} | round {r+1} | trial {trial}',
                              flush=True)
                        record, times, ticks, mean_dt, integral = plant_episode(policies[p], profile)
                        records[p, v, r] = record
                        sample_times[p, v, r] = times
                        lift_ticks[p, v, r] = ticks
                        integrals[p, v, r] = integral
                        plant_dt_lqr[p, v, r] = mean_dt
                        episode_costs[p, v, r] = (pooled_tracking_mse([record], [ticks], [times])
                                                  + actuation_cost(record))

                # Pool fresh readings within this gust only, then add mean actuation penalties.
                for p, trial in enumerate(trial_numbers):
                    runs = records[p, v]
                    tracking[p, v] = pooled_tracking_mse(runs, lift_ticks[p, v], sample_times[p, v])
                    costs[p, v] = tracking[p, v] + np.mean([actuation_cost(h) for h in runs])
                    pulses[p, v] = np.abs(runs[:, :, 5]).sum(axis=1).mean()
                    print(f'Gust {v+1}, trial {trial}: cost {costs[p, v]:.3f}, pulses {pulses[p, v]:.1f}')
                save_results(v + 1)
        finally:
            stop_fan(ser_fan)

# %% Equal weight for each gust
for p, trial in enumerate(trial_numbers):
    print(f'Trial {trial}: mean cost {costs[p].mean():.3f}, mean pulses {pulses[p].mean():.1f}')
print('Cost differences by gust (positive favors trial 21)')
print('Trial 10 minus trial 21:', np.round(costs[1] - costs[2], 3))
print('Trial 9 minus trial 21:', np.round(costs[0] - costs[2], 3))
