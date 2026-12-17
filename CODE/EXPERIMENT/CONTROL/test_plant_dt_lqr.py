"""Measure real PI-LQR plant loop periods on the Raspberry Pi. Running this file drives the rig."""
import sys
import time as clock
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_discrete_are


# %% Settings
n_episodes = 5
duration = 15.             # seconds per episode, excluding reset and settling
pi_dt = 0.1
dt_lqr = 0.005             # nominal LQR design period, seconds
pace_lqr = False           # False measures maximum throughput. True tests the nominal period.

# Fixed policy selected in the 17 December experiment. No policy search or assimilation.
kappa, zeta_deg = 1.36689267, -1.23190023
kp, ki, R = 0.01507516, 15.3720956, 0.1
fan_tau = 1.3
a0, a1, a2, a3 = 0., 100., 0.3, 5.

encoder_port, fan_port = '/dev/ttyUSB1', '/dev/ttyUSB0'
cal_nb, polar_nb = 1, 1
basis_type = 'lc_reduced'
times_per_sample, nmean_angle = 5, 10
motor_step = np.deg2rad(360. / 1600)
delay_motor = 1000
angle_limit, hard_pitch_limit = np.deg2rad([15., 17.])
settling_time = 4.


# %% Load cell acquisition and filtering from reinforcement_twinning_exp.py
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
        raise RuntimeError(f'Pitch safety limit reached at {np.rad2deg(pitch):.2f} deg')
    return pitch


# %% One plant episode
def plant_episode():
    controller = LiftPI(kp, ki)
    setDelayMotor_arduino(ser_encoder, 10000)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch)
    setDelayMotor_arduino(ser_encoder, delay_motor)
    duty = int(fan[0])
    set_allfans(ser_fan, duty, sleepTime=0.)
    clock.sleep(settling_time)

    pitch = np.mean([read_pitch() for _ in range(nmean_angle)])
    state = np.array([pitch, 0., pitch])
    lift = read_lift(list(lc_pool.map(read_one, hx_list)), pitch)
    estimated_fan = float(duty)
    pending_reads = []
    last_pi_slot = -1
    last_pi = previous_time = 0.
    starts, pulses = [], []
    t0 = clock.perf_counter()
    while True:
        tick_start = clock.perf_counter()
        if tick_start - t0 >= duration:
            break
        pitch = read_pitch()
        elapsed = clock.perf_counter() - t0
        if elapsed >= duration:
            break
        if starts:
            interval = elapsed - previous_time
            pitch_rate = (pitch - state[0]) / interval
            state[1] += 0.3 * (pitch_rate - state[1])
            estimated_fan += interval / fan_tau * (duty - estimated_fan)
        state[0] = pitch
        previous_time = elapsed

        # PI and fan commands follow wall time independently of the LQR speed.
        pi_slot = int(elapsed / pi_dt)
        if pi_slot > last_pi_slot:
            if pending_reads and all(read.done() for read in pending_reads):
                lift = read_lift([read.result() for read in pending_reads], pitch)
                pending_reads = []
            if not pending_reads and (pi_slot + 1) * pi_dt < duration:
                pending_reads = [lc_pool.submit(read_one, cell) for cell in hx_list]
            ref = np.interp(elapsed, time, reference)
            inverse = (ref - a0 - a2 * estimated_fan) / (a1 + a3 * estimated_fan)
            nominal = np.clip(kappa * inverse + np.deg2rad(zeta_deg), -angle_limit, angle_limit)
            interval_pi = pi_dt if last_pi_slot < 0 else elapsed - last_pi
            target = controller.command(lift, ref, interval_pi, angle_limit, nominal)
            last_pi_slot, last_pi = pi_slot, elapsed

        requested = pulse_command(state, target, gain, motor_step, angle_limit, 1)
        pulse = int(np.sign(requested))
        command = int(fan[time.searchsorted(elapsed, side='right') - 1])
        if command != duty:
            duty = command
            set_allfans(ser_fan, duty, sleepTime=0.)
        if pulse:
            moveOneStepWait_arduino(ser_encoder, -pulse)
            state[2] += motor_step * pulse

        starts.append(tick_start - t0)
        pulses.append(pulse)
        if pace_lqr:
            remaining = min(tick_start + dt_lqr, t0 + duration) - clock.perf_counter()
            if remaining > 0.:
                clock.sleep(remaining)

    read_pitch()
    stop_smoothfan(ser_fan, duty)
    for read in pending_reads:
        read.result()

    # Each interval includes the work and blocking pulse of the PRECEDING iteration.
    # Discard the last unmatched start. Never measure across an episode reset.
    return np.diff(starts), np.asarray(pulses[:-1], dtype=np.int8)


# %% Timing statistics and figure
def report(label, periods):
    if len(periods):
        median, p95, p99 = np.percentile(1000 * periods, [50, 95, 99])
        print(f'{label}   n={len(periods)}   median={median:.2f} ms   P95={p95:.2f} ms   '
              f'P99={p99:.2f} ms   above {1000 * dt_lqr:g} ms={100 * np.mean(periods > dt_lqr):.1f}%',
              flush=True)


def timing_figure(episode_dt, plant_dt_lqr, pulse):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True,
                             gridspec_kw={'width_ratios': [2, 1]}, constrained_layout=True)
    by_pulse = {'No pulse': plant_dt_lqr[pulse == 0], 'One pulse': plant_dt_lqr[pulse != 0]}
    groups = {str(i + 1): values for i, values in enumerate(episode_dt)}
    for ax, series in zip(axes, (groups, by_pulse)):
        series = {key: values * 1000 for key, values in series.items() if len(values)}
        positions = np.arange(1, len(series) + 1)
        ax.boxplot(list(series.values()), patch_artist=True, widths=0.55,
                   boxprops={'facecolor': '#a7d7e8'}, medianprops={'color': '#13455c', 'linewidth': 2},
                   flierprops={'markersize': 2, 'alpha': 0.35})
        ax.set_xticks(positions)
        ax.set_xticklabels(list(series))
        ax.scatter(positions, [np.percentile(values, 99) for values in series.values()],
                   marker='D', s=22, color='C1', label='99th percentile', zorder=3)
        ax.axhline(1000 * dt_lqr, color='k', linestyle='--', label=f'Nominal {1000 * dt_lqr:g} ms')
        ax.grid(axis='y', alpha=0.3)
    axes[0].set(xlabel='Plant episode', ylabel=r'Measured $\Delta t_{\rm LQR}$ (ms)')
    axes[0].legend()
    axes[1].set_xlabel('Motor command in the timed interval')
    return fig


# %% Bench setup and acquisition. Importing the file does not start the rig.
if __name__ == '__main__':
    import serial

    here = Path(__file__).resolve().parent
    experiment_dir = here.parent
    sys.path[:0] = [str(experiment_dir), str(experiment_dir.parent / 'SIMULATION' / 'TWIN2')]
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

    time = np.arange(0., duration, 0.005)
    reference = lift_reference(time, test_nb=1)
    fan = np.rint(fan_disturbance(time, test_nb=1)).astype(int)
    fan[fan == 30] = 35

    zero_pitch = float(np.load(experiment_dir / 'TOOLBOX' / 'ZERO_ENCODER' / 'zeroEncoder.npy').item())
    data_dir = experiment_dir / 'CALIBRATION' / 'data'
    weights = data_dir / 'weight_output' / f'CALIBRATION_{cal_nb}' / basis_type
    polar_dir = data_dir / 'polar' / f'polar_{polar_nb}'
    ridge_model = joblib.load(weights / 'ridge_model.joblib')
    scaler = joblib.load(weights / 'x_scaler.joblib')
    ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}
    duties = [30, 35, 40, 45, 50]
    pitch_list, _, force_polars, lift_no_flow, _ = loadPolarData(
        [0, *duties], 2, ridge_dict, removeOulier=True, folder_polar=str(polar_dir) + '/')

    # Same calibration slope and discrete LQR design as in the experiment.
    index = duties.index(fan[0])
    pitch = pitch_list[index]
    angles = np.deg2rad(pitch_list[0])
    polar = np.interp(angles, np.deg2rad(pitch), force_polars[index][0] - lift_no_flow(pitch))
    trim = np.clip(np.interp(reference[0], polar, angles), -angle_limit, angle_limit)
    slope = (np.interp(trim + 1e-4, angles, polar) - np.interp(trim - 1e-4, angles, polar)) / 2e-4
    Q = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2, 0.05 / np.deg2rad(12.)**2])
    A, B = wing_model(dt_lqr, motor_step)
    P = solve_discrete_are(A, B, Q, np.array([[R]]))
    gain = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A).ravel()

    episode_dt, episode_pulses = [], []
    hx_list = setup_and_reset_balance(channel='A', gain=128)
    load_history = deque(maxlen=10)
    outlier_threshold = np.full(len(hx_list), 1.8)
    outlier_threshold[3] = 50.
    with serial.Serial(encoder_port, 115200, timeout=1) as ser_encoder, \
            serial.Serial(fan_port, 115200, timeout=1) as ser_fan, \
            ThreadPoolExecutor(max_workers=len(hx_list)) as lc_pool:
        get_positionDegree(ser_encoder)
        get_positionDegree(ser_encoder)
        setToleranceMotor_arduino(ser_encoder, np.rad2deg(motor_step))
        try:
            for i in range(n_episodes):
                print(f'Running plant episode {i + 1}/{n_episodes}', flush=True)
                periods, pulses = plant_episode()
                episode_dt.append(periods)
                episode_pulses.append(pulses)
                report(f'Episode {i + 1}', periods)
        finally:
            stop_fan(ser_fan)

    # Store one row per real interval, without padding or interpolation.
    plant_dt_lqr = np.concatenate(episode_dt)
    pulse = np.concatenate(episode_pulses)
    episode = np.repeat(np.arange(1, n_episodes + 1), [len(values) for values in episode_dt])
    report('All episodes', plant_dt_lqr)
    report('No pulse', plant_dt_lqr[pulse == 0])
    report('One pulse', plant_dt_lqr[pulse != 0])

    output_dir = here / 'output_data'
    output_dir.mkdir(exist_ok=True)
    result = output_dir / clock.strftime('plant_dt_lqr_%Y%m%d_%H%M%S.npz')
    np.savez_compressed(result, plant_dt_lqr=plant_dt_lqr, episode=episode, pulse=pulse,
                        n_episodes=n_episodes, duration=duration, dt_lqr=dt_lqr, pi_dt=pi_dt,
                        pace_lqr=pace_lqr, kp=kp, ki=ki, R=R, kappa=kappa, zeta_deg=zeta_deg)
    fig = timing_figure(episode_dt, plant_dt_lqr, pulse)
    fig.savefig(result.with_suffix('.png'), dpi=150)
    print(f'Saved {result} and {result.with_suffix(".png")}')
    plt.show()
