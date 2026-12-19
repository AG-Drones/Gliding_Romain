"""Fixed-pitch fan step test on the Raspberry Pi. Running the acquisition cell drives the rig."""
import sys
import time as clock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares, minimize_scalar

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
TWIN_DIR = EXPERIMENT_DIR.parent / 'SIMULATION' / 'TWIN2'
sys.path[:0] = [str(EXPERIMENT_DIR), str(TWIN_DIR)]
from validation_fan import fan_disturbance


# %% Settings
n_episodes = 10
pitch_deg = 5.0                 # Relative to zeroEncoder.npy
settling_time = 6.0            # Seconds at the initial duty before recording
duration, dt = 15., 0.005
bin_dt = 0.05                  # Seconds per bin when averaging across episodes
delay_bounds = (0., 2.)        # Seconds
tau_bounds = (0.05, 5.)        # Seconds

cal_nb, polar_nb = 1, 1
basis_type = 'lc_reduced'
times_per_sample = 3
encoder_port, fan_port = '/dev/ttyUSB1', '/dev/ttyUSB0'
motor_step_deg = 360. / 1600
hard_pitch_limit = 17.
pitch_tolerance_deg = 0.6      # Stop if pitch drifts during the measurement

# Same training disturbance as reinforcement_twinning_exp2.py.
time = np.arange(0., duration, dt)
fan = np.rint(fan_disturbance(time, test_nb=1)).astype(int)
fan[fan == 30] = 35
step_ticks = np.flatnonzero(np.diff(fan)) + 1
step_times = time[step_ticks]
duties = fan[np.r_[0, step_ticks]]


# %% Fan model and identification
def effective_duty(t, changes, levels, delay, tau):
    """Exact response to each duty step, starting at equilibrium at levels[0]."""
    age = np.maximum(0., t[..., None] - changes - delay)
    return levels[0] + np.sum(-np.expm1(-age / tau) * np.diff(levels), axis=-1)


def identify(samples, sent_times, levels):
    # First average within each episode/bin so faster episodes carry no extra weight.
    episode = samples[:, 0].astype(int)
    t, lift = samples[:, 1], samples[:, 2]
    n = len(sent_times)
    centers = np.arange(bin_dt / 2, duration, bin_dt)
    index = episode * len(centers) + np.floor(t / bin_dt).astype(int)
    counts = np.bincount(index, minlength=n * len(centers)).reshape(n, -1)
    contributors = (counts > 0).sum(axis=0)
    valid = contributors > 0

    def average(values):
        total = np.bincount(index, weights=values, minlength=counts.size).reshape(counts.shape)
        per_episode = total / np.maximum(counts, 1)
        return per_episode[:, valid].sum(axis=0) / contributors[valid]

    mean_lift = average(lift)
    # Use the actual command times and the same sampling and averaging for the model.
    changes = sent_times[episode]

    def fit_at(delay, tau):
        duty = average(effective_duty(t, changes, levels, delay, tau))
        # At fixed pitch the twin lift law reduces to offset + gain * effective duty.
        design = np.column_stack((np.ones_like(duty), duty))
        coeffs = np.linalg.lstsq(design, mean_lift, rcond=None)[0]
        return design @ coeffs, duty, coeffs

    def residual(params):
        return fit_at(*params)[0] - mean_lift

    if len(mean_lift) < 5 or np.ptp(mean_lift) == 0:
        raise ValueError('Insufficient lift variation or samples for fan identification.')
    bounds = np.array([delay_bounds, tau_bounds]).T
    starts = np.linspace(*delay_bounds, 5)
    fits = [least_squares(residual, [start, np.clip(1., *tau_bounds)], bounds=bounds)
            for start in starts]
    delay, tau = min(fits, key=lambda fit: fit.cost).x
    predicted, duty, coeffs = fit_at(delay, tau)
    no_delay = minimize_scalar(lambda x: np.mean(residual((0., x))**2),
                               bounds=tau_bounds, method='bounded')
    return dict(mean_time=centers[valid], mean_lift_gf=mean_lift, contributors=contributors[valid],
                delay_s=delay, tau_s=tau, lift_offset_gf=coeffs[0], gain_gf_per_pct=coeffs[1],
                fitted_duty_pct=duty, fitted_lift_gf=predicted,
                rmse_gf=np.sqrt(np.mean((predicted - mean_lift)**2)),
                tau_no_delay_s=no_delay.x, lift_no_delay_gf=fit_at(0., no_delay.x)[0],
                rmse_no_delay_gf=np.sqrt(no_delay.fun))


# %% Bench calibration and fresh lift acquisition
import serial
from TOOLBOX.ENCODER.encoder import get_positionDegree
from TOOLBOX.FAN_ARRAY.fan import set_allfans, stop_fan, stop_smoothfan
from TOOLBOX.FUNCTIONS.functionBank import (
    gotoPitchAngle_arduino, setDelayMotor_arduino, setToleranceMotor_arduino,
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

calibration_duties = np.array([30, 35, 40, 45, 50])
ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}
pitch_list, _, force_polars, lift_no_flow, _ = loadPolarData(
    [0, *calibration_duties], 2, ridge_dict, removeOulier=True, folder_polar=str(polar_dir) + '/')
angles = np.deg2rad(pitch_list[0])
table = np.array([
    np.interp(angles, np.deg2rad(pitch), forces[0] - lift_no_flow(pitch))
    for pitch, forces in zip(pitch_list, force_polars)
])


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


def read_pitch_deg():
    pitch = get_positionDegree(ser_encoder) - zero_pitch
    if not np.isfinite(pitch) or abs(pitch) > hard_pitch_limit:
        raise RuntimeError(f'Invalid or unsafe pitch reading {pitch:.2f} deg')
    if abs(pitch - pitch_deg) > pitch_tolerance_deg:
        raise RuntimeError(f'Pitch drifted to {pitch:.2f} deg at a target of {pitch_deg:.2f} deg')
    return pitch


def read_one(cell):
    values = cell.get_raw_data(times=times_per_sample)
    return values, clock.perf_counter()


def fixed_pitch_episode(episode):
    # Position once, then leave the motor stationary to avoid exciting the balance.
    gotoPitchAngle_arduino(ser_encoder, zero_pitch + pitch_deg)
    clock.sleep(0.25)
    read_pitch_deg()
    set_allfans(ser_fan, int(duties[0]), sleepTime=0.)
    clock.sleep(settling_time)
    read_pitch_deg()

    rows, sent = [], []
    start = clock.perf_counter()
    pending = []
    while True:
        elapsed = clock.perf_counter() - start
        if elapsed >= duration:
            break
        if len(sent) < len(step_times) and elapsed >= step_times[len(sent)]:
            set_allfans(ser_fan, int(duties[len(sent) + 1]), sleepTime=0.)
            sent.append(elapsed)

        # The serial fan commands remain independent of the load-cell read time.
        if not pending:
            batch_start = clock.perf_counter() - start
            pending = [lc_pool.submit(read_one, cell) for cell in hx_list]
        if not all(task.done() for task in pending):
            clock.sleep(0.001)
            continue
        readings, ends = zip(*(task.result() for task in pending))
        pending = []
        batch_end = max(ends) - start
        pitch = read_pitch_deg()
        lift = read_lift_gpt(readings, np.deg2rad(pitch))
        if lift is not None and batch_end <= duration:
            rows.append([episode, (batch_start + batch_end) / 2, lift, pitch, batch_start, batch_end])

    for task in pending:
        task.result()
    if not rows or len(sent) != len(step_times):
        raise RuntimeError(f'Incomplete episode {episode + 1}')
    return rows, sent


# %% Run the fixed-pitch episodes
if n_episodes < 1 or not -15. <= pitch_deg <= 15.:
    raise ValueError('Choose at least one episode and a pitch between -15 and 15 degrees.')

output_dir = HERE / 'output_data'
output_dir.mkdir(exist_ok=True)
result_path = output_dir / clock.strftime('fan_delay_tau_%Y%m%d_%H%M%S.npz')
records, sent_times = [], []
hx_list = setup_and_reset_balance(channel='A', gain=128)
with serial.Serial(encoder_port, 115200, timeout=1) as ser_encoder, \
        serial.Serial(fan_port, 115200, timeout=1) as ser_fan, \
        ThreadPoolExecutor(max_workers=len(hx_list)) as lc_pool:
    get_positionDegree(ser_encoder)
    get_positionDegree(ser_encoder)
    setToleranceMotor_arduino(ser_encoder, motor_step_deg)
    setDelayMotor_arduino(ser_encoder, 10000)
    try:
        for i in range(n_episodes):
            rows, sent = fixed_pitch_episode(i)
            records.extend(rows)
            sent_times.append(sent)
            print(f'Episode {i + 1}/{n_episodes}   {len(rows)} fresh readings', flush=True)
        stop_smoothfan(ser_fan, int(duties[-1]))
    finally:
        stop_fan(ser_fan)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch)

samples = np.asarray(records)
sent_times = np.asarray(sent_times)
recording = dict(samples=samples, sample_columns=['episode_index', 'time_s', 'lift_gf', 'pitch_deg',
                 'batch_start_s', 'batch_end_s'], n_episodes=n_episodes, pitch_deg=pitch_deg,
                 time=time, fan_command=fan, duties=duties, step_times=step_times,
                 sent_times=sent_times, times_per_sample=times_per_sample, bin_dt=bin_dt,
                 cal_nb=cal_nb, polar_nb=polar_nb, settling_time=settling_time)
np.savez_compressed(result_path, **recording)


# %% Identify delay and tau from the ensemble mean
fit = identify(samples, sent_times, duties)
np.savez_compressed(result_path, **recording, **fit)
print(f"Delay = {fit['delay_s']:.3f} s, tau = {fit['tau_s']:.3f} s")
print(f"Lift RMSE = {fit['rmse_gf']:.2f} gf, without delay = {fit['rmse_no_delay_gf']:.2f} gf")
print(f'Saved {result_path}')


# %% Overlay measured and fitted lift, fan duty and encoder angle
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
for i in range(n_episodes):
    row = samples[samples[:, 0] == i]
    axes[0].plot(row[:, 1], row[:, 2], color='0.75', alpha=0.35, lw=0.7)
    axes[2].plot(row[:, 1], row[:, 3], lw=0.9, alpha=0.7)
t = fit['mean_time']
axes[0].plot(t, fit['mean_lift_gf'], color='C0', label='Mean measured lift')
axes[0].plot(t, fit['fitted_lift_gf'], color='C1', lw=2,
             label=f"Delay = {fit['delay_s']:.3f} s, tau = {fit['tau_s']:.3f} s")
axes[0].plot(t, fit['lift_no_delay_gf'], 'k--', label=f"No delay, tau = {fit['tau_no_delay_s']:.3f} s")
axes[0].set_ylabel('Lift (gf)')
axes[1].step(time, fan, where='post', label='Commanded duty')
axes[1].plot(t, fit['fitted_duty_pct'], label='Fitted effective duty')
axes[1].set_ylabel('Fan duty (%)')
axes[2].axhline(pitch_deg, color='k', ls='--', label='Pitch target')
axes[2].set(xlabel='Elapsed time (s)', ylabel='Measured pitch (deg)', xlim=(0., duration))
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend()
fig.savefig(result_path.with_suffix('.png'), dpi=150)
plt.show()

