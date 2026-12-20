"""Randomized Kp sweep on the Raspberry Pi. The acquisition cell drives the rig."""
import sys
import time as clock
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from scipy.linalg import solve_discrete_are

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
TWIN_DIR = EXPERIMENT_DIR.parent / 'SIMULATION' / 'TWIN2'
sys.path[:0] = [str(EXPERIMENT_DIR), str(TWIN_DIR)]

from controller import LiftPI, pulse_command, wing_model
from lift_reference import lift_reference
from validation_fan import fan_disturbance


# %% Settings
kp_values = np.array([0., 0.5, 1., 1.5, 2., 2.5, 3.])
n_repeats = 5
seed = 7
kappa, zeta_deg = 1.712, 0.297
ki, R = 10., 0.01

# Same fixed inverse, timing, filtering and disturbance as experiment 10.
initial_tau = 1.3
initial_coeffs = np.array([0., 100., 0.3, 5.])
dt, duration = 0.005, 15.
base_pi_dt, lqr_dt = 0.1, 0.01
pi_fac = 3
pi_dt = base_pi_dt / pi_fac
lqr_steps = round(lqr_dt / dt)
alpha_cost, pulse_switch_weight = 2., 1.

cal_nb, polar_nb = 1, 1
basis_type = 'lc_reduced'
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
pi_slots = np.arange(len(time)) * pi_fac // round(base_pi_dt / dt)
pi_ticks = np.flatnonzero(np.diff(pi_slots, prepend=-1))
pi_end_ticks = np.r_[pi_ticks[1:] - 1, len(time) - 1]
reference = lift_reference(time, test_nb=1)
fan = np.rint(fan_disturbance(time, test_nb=1)).astype(int)
fan[fan == 30] = 35

# Randomize within each repeat so every gain is tested once in each block.
rng = np.random.default_rng(seed)
kp_order = np.concatenate([rng.permutation(kp_values) for _ in range(n_repeats)])
repeat_number = np.repeat(np.arange(1, n_repeats + 1), len(kp_values))
n_trials = len(kp_order)


# %% Per-episode metrics
def episode_metrics(record, sample_times, lift_ticks):
    # Compare both lift signals at exactly the same fresh measurement times.
    fresh = lift_ticks == np.arange(len(record))
    t = sample_times[fresh]
    if len(t) < 2:
        raise RuntimeError('No fresh lift reading after the initial measurement.')
    ref = np.interp(t, time, reference)
    error = record[fresh, 0] - ref
    filtered_error = record[fresh, 8] - ref
    mse = np.mean(error**2)
    filtered_mse = np.mean(filtered_error**2)

    # Decompose raw MSE into tracking of 1 s means and within-second fluctuations.
    # Weight by sample count so the two contributions add up to the raw MSE.
    bins = np.floor(t).astype(int)
    means = np.bincount(bins, weights=error) / np.maximum(1, np.bincount(bins))
    slow = means[bins]

    # Reproduce the two penalties in reinforcement_twinning_exp2.score().
    angle_changes = np.diff(np.rad2deg(record[pi_end_ticks, 4]))
    pulses = record[:, 5]
    pulse_changes = np.diff(pulses[::lqr_steps])
    penalty = (alpha_cost * np.mean(angle_changes**2)
               + pulse_switch_weight * np.mean(pulse_changes**2))
    directions = np.sign(pulses[pulses != 0])
    return dict(n_fresh=len(t), tracking_rmse=np.sqrt(mse), filtered_rmse=np.sqrt(filtered_mse),
                mean_error_rmse=np.sqrt(np.mean(slow**2)),
                fluctuation_rms=np.sqrt(np.mean((error - slow)**2)),
                measured_scores=mse + penalty, filtered_scores=filtered_mse + penalty,
                pulse_count=int(np.sum(np.abs(pulses))),
                reversals=np.count_nonzero(np.diff(directions)))


# %% Plant functions
def nominal_pitch_command(lift_ref, estimated_fan):
    a0, a1, a2, a3 = initial_coeffs
    inverse_pitch = (lift_ref - a0 - a2 * estimated_fan) / (a1 + a3 * estimated_fan)
    return np.clip(kappa * inverse_pitch + np.deg2rad(zeta_deg), -angle_limit, angle_limit)


def read_one(cell):
    return cell.get_raw_data(times=times_per_sample)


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


def plant_episode(kp):
    controller = LiftPI(kp, ki)
    setDelayMotor_arduino(ser_encoder, 10000)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch)
    setDelayMotor_arduino(ser_encoder, delay_motor)
    duty = int(np.rint(fan[0]))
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
    estimated_fan = float(duty)
    # Keep the replay grid even when the Arduino takes longer than one tick.
    history = np.empty((len(time), 9))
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
            estimated_fan += interval / initial_tau * (duty - estimated_fan)
        state[0] = pitch
        sample_times[k] = elapsed

        command = int(fan[k])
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
                        # Keep the previous tick so the metrics skip this batch.
                        rejected_lift_reads += 1
                    pending_reads = []
                else:
                    late_lift_reads += 1
            if not pending_reads and pi_slots[k] < pi_slots[-1]:
                # Start the next batch while the fast LQR loop keeps running.
                pending_reads = [lc_pool.submit(read_one, cell) for cell in hx_list]
            lift_ref = np.interp(elapsed, time, reference)
            nominal_pitch = nominal_pitch_command(lift_ref, estimated_fan)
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
    mean_dt_lqr = np.mean(np.diff(lqr_starts)) if len(lqr_starts) > 1 else np.nan
    return history, sample_times[source], lift_ticks[source], mean_dt_lqr


# %% Acquisition on the Raspberry Pi
if __name__ == '__main__':
    import serial
    from TOOLBOX.ENCODER.encoder import get_positionDegree
    from TOOLBOX.FAN_ARRAY.fan import set_allfans, stop_fan, stop_smoothfan
    from TOOLBOX.FUNCTIONS.functionBank import (
        gotoPitchAngle_arduino, moveOneStepWait_arduino, setDelayMotor_arduino,
        setToleranceMotor_arduino,
    )
    from TOOLBOX.LOAD_CELLS.calibration import setup_and_reset_balance
    from TOOLBOX.UTILS.utils import loadPolarData, rawToForce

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

    # Compute the LQR gain once for the fixed R.
    weight = np.array([[R]])
    P = solve_discrete_are(Ad, Bd, Q, weight)
    gain = np.linalg.solve(weight + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()
    lift_limit_gpt = 2. * np.max(np.abs(table))

    output_dir = HERE / 'output_data'
    output_dir.mkdir(exist_ok=True)
    result_path = output_dir / clock.strftime('kp_sweep_%Y%m%d_%H%M%S.npz')
    temp_path = result_path.with_suffix('.tmp.npz')
    episodes, episode_times, episode_lift_ticks, plant_dt_lqr, results = [], [], [], [], []
    print(f'Saving {n_trials} trials to {result_path}', flush=True)

    hx_list = setup_and_reset_balance(channel='A', gain=128)
    with serial.Serial(encoder_port, 115200, timeout=1) as ser_encoder, \
            serial.Serial(fan_port, 115200, timeout=1) as ser_fan, \
            ThreadPoolExecutor(max_workers=len(hx_list)) as lc_pool:
        get_positionDegree(ser_encoder)
        get_positionDegree(ser_encoder)
        setToleranceMotor_arduino(ser_encoder, np.rad2deg(motor_step))
        try:
            for i, kp in enumerate(kp_order):
                print(f'Trial {i + 1}/{n_trials}   Repeat {repeat_number[i]}/{n_repeats}'
                      f'   Kp = {kp:g}', flush=True)
                record, sample_times, lift_ticks, mean_dt_lqr = plant_episode(kp)
                stats = episode_metrics(record, sample_times, lift_ticks)
                results.append(stats)
                episodes.append(record)
                episode_times.append(sample_times)
                episode_lift_ticks.append(lift_ticks)
                plant_dt_lqr.append(mean_dt_lqr)
                print(f"RMSE raw {stats['tracking_rmse']:.2f} gf, filtered {stats['filtered_rmse']:.2f} gf"
                      f"   Pulses {stats['pulse_count']}, reversals {stats['reversals']}", flush=True)

                # Keep the last complete file available if the sweep is interrupted.
                np.savez_compressed(
                    temp_path, kp_values=kp_values, kp_order=kp_order, kp=kp_order[:i + 1],
                    repeat_number=repeat_number[:i + 1], n_repeats=n_repeats, seed=seed,
                    kappa=kappa, zeta_deg=zeta_deg, ki=ki, R=R, initial_tau=initial_tau,
                    initial_coeffs=initial_coeffs, alpha_cost=alpha_cost,
                    pulse_switch_weight=pulse_switch_weight, cal_nb=cal_nb, polar_nb=polar_nb,
                    time=time, reference=reference, fan_command=fan, dt=dt, lqr_dt=lqr_dt,
                    base_pi_dt=base_pi_dt, pi_dt=pi_dt, pi_fac=pi_fac, pi_ticks=pi_ticks,
                    times_per_sample=times_per_sample, plant_dt_lqr=plant_dt_lqr,
                    history_columns=['lift_gf', 'wing_rad', 'wing_rad_s', 'motor_rad', 'target_rad',
                                     'pulses', 'fan_command_pct', 'estimated_fan_pct', 'filtered_lift_gf'],
                    episodes=episodes, episode_times=episode_times, episode_lift_ticks=episode_lift_ticks,
                    **{key: [row[key] for row in results] for key in stats})
                temp_path.replace(result_path)
        finally:
            stop_fan(ser_fan)
        setDelayMotor_arduino(ser_encoder, 10000)
        gotoPitchAngle_arduino(ser_encoder, zero_pitch)


# %% Plot the saved results. Set result_path to an existing NPZ to rerun this cell alone.
if __name__ == '__main__':
    import matplotlib.pyplot as plt
    import numpy as np
    from pathlib import Path

    panels = [
        ('tracking_rmse', 'Raw lift RMSE (gf)'),
        ('filtered_rmse', 'Filtered lift RMSE (gf)'),
        ('mean_error_rmse', 'RMSE of 1 s mean error (gf)'),
        ('fluctuation_rms', 'Within-second fluctuations (gf RMS)'),
        ('pulse_count', 'Motor pulses'),
        ('reversals', 'Direction reversals'),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), sharex=True, constrained_layout=True)
    with np.load(result_path) as data:
        gains = data['kp']
        levels = np.unique(gains)
        for ax, (field, label) in zip(axes.flat, panels):
            values = data[field]
            means = [values[gains == level].mean() for level in levels]
            ax.scatter(gains, values, s=22, alpha=0.55, color='C0', label='Individual trials')
            ax.plot(levels, means, 'o-', color='C1', ms=5, label='Mean')
            ax.set(xticks=levels, ylabel=label)
            ax.grid(True, alpha=0.25)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel(r'$K_p$')
    fig.savefig(Path(result_path).with_suffix('.png'), dpi=150)
    plt.show()
