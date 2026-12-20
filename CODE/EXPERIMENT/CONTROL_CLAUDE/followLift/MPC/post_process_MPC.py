"""Postprocess the MPC plots for one recorded run."""
import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import lfilter

from experiment_twin import polar_features, predict_wing
from reference_lift import L_ref_np

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parents[2]
sys.path.insert(0, str(EXPERIMENT_DIR / 'TOOLBOX'))
from UTILS.utils import hx_labels, loadPolarData, rawToForce

CAL_NUM = 1
BASIS_TYPE = 'lc'
SAMPLES_PER_BATCH = 5

parser = ArgumentParser(description=__doc__)
parser.add_argument('run_dir', nargs='?', type=Path, default=HERE / 'output' / 'run_001')
run_dir = parser.parse_args().run_dir

report = json.loads((run_dir / 'twin_report.json').read_text(encoding='utf-8'))
with np.load(run_dir / 'twin_samples.npz', allow_pickle=False) as archive:
    samples = {key: archive[key] for key in archive.files}

force_time = samples['force_t']
encoder_time = samples['encoder_t']
motor_time = samples['motor_t']
fan_time = samples['fan_t']
measured_pitch = np.rad2deg(samples['encoder_theta'])
trim = report['theta_trim_rad']
end_time = max(np.max(times, initial=0.) for times in (force_time, encoder_time, motor_time, fan_time))
reference_time = np.linspace(0., end_time, 1000)
reference = L_ref_np(reference_time) if report['reference_case'] == 'original' else None


def plot_axes(title, ylabel, xlabel='Time (s)'):
    _, ax = plt.subplots(num=title, constrained_layout=True)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.35)
    return ax


def plot_reference(ax):
    if reference is not None:
        ax.plot(reference_time, reference, 'k--', label='Reference')


def minmax(values):
    low, high = np.nanmin(values), np.nanmax(values)
    return (values - low) / (high - low) if high > low else np.zeros_like(values)


def find_controller_log():
    """Find the summary export that has the exact force timestamps of this run."""
    if not force_time.size:
        return None
    candidates = [*sorted(run_dir.glob('t_n*.npy')), *sorted(run_dir.parent.glob('*/t_n*.npy'))]
    for time_file in candidates:
        # These log files are object arrays written by the MPC experiment.
        runs = np.load(time_file, allow_pickle=True)
        for index, times in enumerate(runs):
            if np.array_equal(np.asarray(times, dtype=float), force_time):
                first_sample = sum(len(times) for times in runs[:index]) * SAMPLES_PER_BATCH
                return time_file, index, first_sample
    return None


controller_log = find_controller_log()
if controller_log is None:
    print('No matching controller summary found. Solver, cost and raw-channel plots require its .npy files.')
else:
    time_file, _, _ = controller_log
    print(f'Using controller logs from {time_file.parent}')


def controller_signal(name):
    if controller_log is None:
        return None
    time_file, run_index, first_sample = controller_log
    signal_file = time_file.with_name(name + time_file.name[1:])
    if not signal_file.is_file():
        return None
    try:
        values = np.load(signal_file, allow_pickle=True)
    except ModuleNotFoundError as error:
        if error.name.split('.')[0] not in {'jax', 'jaxlib'}:
            raise
        print(f'{signal_file.name} requires JAX to load the saved values.')
        return None
    if name in ('X', 'Xno'):
        end_sample = first_sample + SAMPLES_PER_BATCH * len(force_time)
        return np.asarray(values[:, first_sample:end_sample], dtype=float)
    return np.asarray(values[run_index], dtype=float)


# %% Lift, model lift, stage cost, pitch, fan duty and solver iterations
online_lift = controller_signal('L')
lift = samples['lift'] if online_lift is None else online_lift
ax = plot_axes('Measured lift', 'Lift (gf)')
plot_reference(ax)
ax.plot(force_time, lift, label='Measured lift')
ax.legend()

theta = np.clip(samples['force_theta'], -np.deg2rad(15.), np.deg2rad(15.))
duty = np.clip(samples['effective_duty'], 30., 50.)
twin_lift = polar_features(theta, duty) @ samples['polar_before']
online_model = controller_signal('Lmodel')
model_lift = twin_lift if online_model is None else online_model
ax = plot_axes('MPC lift model', 'Lift (gf)')
plot_reference(ax)
ax.plot(force_time, model_lift, label='MPC model' if online_model is not None else 'Twin lift estimate')
ax.legend()

stage_cost = controller_signal('J')
if stage_cost is not None:
    plot_axes('MPC stage cost', 'Stage cost').plot(force_time, stage_cost)

ax = plot_axes('Pitch and motor position', 'Angle (deg)')
ax.plot(encoder_time, measured_pitch, label='Measured pitch')
ax.step(motor_time, np.rad2deg(trim + samples['motor_angle']), where='post',
        label='Motor position estimate')
ax.legend()

fan_duty = samples['fan_duty']
ax = plot_axes('Fan duty', 'Fan duty (%)')
ax.step(np.r_[fan_time, end_time], np.r_[fan_duty, fan_duty[-1]], where='post',
        label='Commanded duty')
ax.plot(force_time, samples['effective_duty'], label='Estimated effective duty')
ax.legend()

iterations = controller_signal('MPCiterations')
if iterations is not None:
    plot_axes('MPC iterations', 'Iterations').plot(force_time, iterations)

# %% Lift normalization, raw force samples and pitch/force timing
if reference is not None and force_time.size:
    reference_at_samples = L_ref_np(force_time)
    valid = np.isfinite(lift) & np.isfinite(reference_at_samples)
    if np.count_nonzero(valid) >= 2:
        fit = np.column_stack([lift[valid], np.ones(np.count_nonzero(valid))])
        scale, offset = np.linalg.lstsq(fit, reference_at_samples[valid], rcond=None)[0]
        ax = plot_axes('Normalized lift (affine fit)', 'Lift (gf)')
        plot_reference(ax)
        ax.plot(force_time, scale * lift + offset, label='Normalized measurement')
        ax.legend()

raw_lift = controller_signal('Lraw')
if raw_lift is not None and raw_lift.size:
    ax = plot_axes('Lift samples in each batch', 'Lift (gf)')
    plot_reference(ax)
    for i, values in enumerate(raw_lift.T, start=1):
        ax.plot(force_time, values, label=f'Sample {i}')
    ax.plot(force_time, lift, color='black', linewidth=1.5, label='Processed lift')
    ax.legend()

if force_time.size and encoder_time.size:
    ax = plot_axes('Normalized pitch and model lift', 'Min-max normalized')
    if reference is not None:
        ax.plot(reference_time, minmax(reference), 'k--', label='Reference')
    ax.plot(encoder_time, minmax(measured_pitch), label='Measured pitch')
    ax.plot(force_time, minmax(model_lift), label='Model lift')
    ax.legend()

    ax = plot_axes('Normalized measured lift', 'Min-max normalized')
    if reference is not None:
        ax.plot(reference_time, minmax(reference), 'k--', label='Reference')
    ax.plot(force_time, minmax(lift), label='Measured lift')
    ax.legend()

# %% Signed motor commands and measured pitch rate
controls = controller_signal('u')
ax = plot_axes('Motor commands', 'Signed pulses')
if controls is not None:
    ax.step(force_time, controls[:, 0], where='post', label='Pulses per MPC action')
else:
    pulse_direction = np.sign(np.diff(samples['motor_angle']))
    ax.stem(motor_time[1:], pulse_direction, label='Acknowledged pulses')
ax.legend()

pitch_rate = controller_signal('ad')
if pitch_rate is not None:
    ax = plot_axes('Pitch and pitch rate', 'Pitch (deg)')
    ax.plot(encoder_time, measured_pitch, label='Measured pitch')
    rate_axis = ax.twinx()
    rate_line, = rate_axis.plot(force_time, pitch_rate, color='C1', label='Pitch rate')
    rate_axis.set_ylabel('Pitch rate (deg/s)')
    ax.legend(handles=[*ax.lines, rate_line])

# %% Calibrated lift replay, tare and raw load-cell diagnostics
if force_time.size and encoder_time.size:
    calibration_data = EXPERIMENT_DIR / 'CALIBRATION' / 'data'
    weight_dir = calibration_data / 'weight_output' / f'CALIBRATION_{CAL_NUM}' / BASIS_TYPE
    polar_dir = calibration_data / 'polar' / f'polar_{CAL_NUM}'
    ridge_model = joblib.load(weight_dir / 'ridge_model.joblib')
    scaler = joblib.load(weight_dir / 'x_scaler.joblib')
    ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': BASIS_TYPE}
    duty_grid = np.array([30, 35, 40, 45, 50])
    pitch_curves, _, force_curves, no_flow_lift, _ = loadPolarData(
        [0, *duty_grid], 2, ridge_dict, removeOulier=True, folder_polar=str(polar_dir) + '/')

    pitch_grid = np.sort(pitch_curves[0])
    lift_table = []
    for pitch, forces in zip(pitch_curves, force_curves):
        order = np.argsort(pitch)
        lift_table.append(np.interp(pitch_grid, pitch[order], (forces[0] - no_flow_lift(pitch))[order]))
    lift_polar = RegularGridInterpolator((duty_grid, pitch_grid), np.asarray(lift_table))
    pitch_at_force = np.rad2deg(samples['force_theta'])
    pitch_at_force = np.where(np.isfinite(pitch_at_force), pitch_at_force,
                              np.interp(force_time, encoder_time, measured_pitch))
    polar_points = np.column_stack([duty, np.clip(pitch_at_force, pitch_grid[0], pitch_grid[-1])])
    replayed_lift = lift_polar(polar_points)
    filtered_lift, _ = lfilter([0.2], [1., -0.8], replayed_lift, zi=[0.8 * replayed_lift[0]])

    ax = plot_axes('Calibrated lift replay', 'Lift (gf)')
    plot_reference(ax)
    ax.plot(force_time, lift, label='Measured lift')
    ax.plot(force_time, replayed_lift, label='Calibration polar')
    ax.plot(force_time, filtered_lift, label='Filtered polar estimate')
    ax.legend()

    tare_lift = no_flow_lift(pitch_at_force)
    order = np.argsort(pitch_at_force)
    plot_axes('No-flow lift offset', 'Lift offset (gf)', 'Pitch (deg)').plot(
        pitch_at_force[order], tare_lift[order])

    raw_channels = controller_signal('X')
    if raw_channels is not None and raw_channels.size:
        batch_count = min(len(force_time), raw_channels.shape[1] // SAMPLES_PER_BATCH)
        batch_time = force_time[:batch_count]
        batches = raw_channels[:, :batch_count * SAMPLES_PER_BATCH].reshape(
            len(hx_labels), batch_count, SAMPLES_PER_BATCH)
        _, axes = plt.subplots(4, 2, num='Raw load-cell channels', figsize=(9, 10),
                               sharex=True, constrained_layout=True)
        for channel, axis in enumerate(axes.flat):
            for i, values in enumerate(batches[channel].T, start=1):
                axis.plot(batch_time, values, label=f'Sample {i}')
            axis.set(title=hx_labels[channel], xlabel='Time (s)', ylabel='Raw signal')
            axis.grid(True, alpha=0.35)
        axes.flat[0].legend(fontsize='small')

        ax = plot_axes('Reconstructed lift in each batch', 'Lift (gf)')
        plot_reference(ax)
        for i in range(SAMPLES_PER_BATCH):
            force = rawToForce(batches[:, :, i], ridge_model, scaler=scaler, basis_type=BASIS_TYPE)
            ax.plot(batch_time, force[0] - tare_lift[:batch_count], label=f'Sample {i + 1}')
        ax.legend()

# %% Wing dynamics replay at the recorded encoder and motor timestamps
if encoder_time.size:
    predicted_pitch = predict_wing(
        encoder_time, motor_time, samples['motor_angle'], samples['wing_before'],
        samples['encoder_theta'][0] - trim,
    )
    ax = plot_axes('Wing dynamics replay', 'Pitch (deg)')
    ax.plot(encoder_time, measured_pitch, label='Measured pitch')
    ax.plot(encoder_time, np.rad2deg(trim + predicted_pitch), label='Wing model replay')
    ax.legend()

plt.show()
