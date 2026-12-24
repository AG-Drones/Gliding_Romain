# %% Setup and load the experiment
"""Plot a saved reinforcement-twinning bench experiment."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.transforms import Bbox
import numpy as np


if '__file__' in globals():
    HERE = Path(__file__).resolve().parent
else:
    control_dir = Path.cwd() / 'CODE' / 'EXPERIMENT' / 'CONTROL'
    HERE = control_dir if control_dir.is_dir() else Path.cwd()

#recording = HERE / 'data' / 'reinforcement_twinning_exp2_20261210_100822.npz' # 100822# '174701.npz' #171446.npz
#recording = HERE / 'data' / 'reinforcement_twinning_exp2_20261208_174701.npz' # 100822# '174701.npz' #171446.npz
recording = HERE / 'data' / '9_sameDis_long.npz' # _sameDisturbance # 100822# '174701.npz' #171446.npz
legacy_lift_filter_alpha = 0.5  # New measurement weight for recordings without filter settings.
calibration_data = None  # Set to a Path to override the calibration data directory.
calibration_basis = 'lc_reduced'  # Same basis as the bench script.
local_calibration = HERE.parent / 'CALIBRATION' / 'data'
romain_calibration = (
    HERE.parents[2].with_name('Gliding_Romain') / 'CODE' / 'EXPERIMENT' / 'CALIBRATION' / 'data'
)


if '__file__' in globals() and Path(sys.argv[0]).resolve() == Path(__file__).resolve():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path, nargs='?', default=recording)
    parser.add_argument('--calibration-data', type=Path, default=calibration_data,
                        help='Calibration data directory containing polar and weight_output.')
    args = parser.parse_args()
    recording = args.recording
    calibration_data = args.calibration_data

recording = recording.resolve()
with np.load(recording, allow_pickle=False) as archive:
    data = {name: archive[name] for name in archive.files}

cal_nb = int(data.get('cal_nb', 1))
polar_nb = int(data.get('polar_nb', 1))
polar_path = Path('polar') / f'polar_{polar_nb}'
weight_path = Path('weight_output') / f'CALIBRATION_{cal_nb}' / calibration_basis
calibration_label = f'Calibration {cal_nb}, polar {polar_nb}'
if calibration_data is None:
    calibration_data = next(
        (path for path in (local_calibration, romain_calibration)
         if (path / polar_path).is_dir() and (path / weight_path).is_dir()),
        None,
    )
elif not (calibration_data / polar_path).is_dir() or not (calibration_data / weight_path).is_dir():
    raise FileNotFoundError(f'{calibration_label} or its weights are missing from {calibration_data}')
if calibration_data is None:
    print(f'{calibration_label} was not found. Set calibration_data in the setup cell.')
else:
    polar_dir = calibration_data / polar_path

duties = [30, 35, 40, 45, 50]
repeats = 2
colors = {duty: f'C{i}' for i, duty in enumerate(duties)}

output_dir = recording.with_name(f'{recording.stem}_plots')
output_dir.mkdir(exist_ok=True)

def save(fig, filename):
    fig.savefig(output_dir / filename, dpi=150)


def cost_norm(values):
    low, high = np.nanmin(values), np.nanmax(values)
    if high > 10. * max(low, 100.):
        return SymLogNorm(linthresh=100., vmin=low, vmax=high)
    return Normalize(vmin=low, vmax=high)


def load_lift_polars():
    import joblib

    toolbox = str(HERE.parent / 'TOOLBOX')
    if toolbox not in sys.path:
        sys.path.insert(0, toolbox)
    from UTILS.utils import loadPolarData

    weight_dir = calibration_data / weight_path
    ridge_dict = {
        'model': joblib.load(weight_dir / 'ridge_model.joblib'),
        'scaler': joblib.load(weight_dir / 'x_scaler.joblib'),
        'basis_type': calibration_basis,
    }
    pitch_curves, _, forces, no_flow_lift, _ = loadPolarData(
        [0, *duties], repeats, ridge_dict, removeOulier=True,
        folder_polar=str(polar_dir) + '/',
    )
    polars = []
    for pitch, force in zip(pitch_curves, forces):
        order = np.argsort(pitch)
        lift = force[0] - no_flow_lift(pitch)
        polars.append((pitch[order], lift[order]))
    return polars


columns = {name: index for index, name in enumerate(data['history_columns'])}
lift_col = columns['lift_gf']
wing_col = columns['wing_rad']
target_col = columns['target_rad']
pulses_col = columns['pulses']
command_col = columns['fan_command_pct']
estimate_col = columns['estimated_fan_pct']

control_time = data['time']
reference = data['reference']
fan_commands = np.r_[data['fan_command'], data['validation_fan']]
fan_limits = (fan_commands.min() - 2, fan_commands.max() + 2)
episodes = data['episodes']
elapsed = data['episode_times']
# A held reading keeps the tick of its last acquisition.
control_ticks = np.arange(len(control_time))
fresh = data['episode_lift_ticks'] == control_ticks
baseline_validation_fresh = data['baseline_validation_lift_ticks'] == control_ticks
best_validation_fresh = data['best_validation_lift_ticks'] == control_ticks
baseline_validation = data['baseline_validation']
best_validation = data['best_validation']
best_validation_time = data['best_validation_time']
objective = data['objective_scores']
trials = np.arange(1, len(episodes) + 1)
tau_trials = data['tau_trials']
tau_history = data['tau_history']
coefficients = data['coefficient_history']
gp_only = bool(data['gp_only'])
gp_heteroscedastic = bool(data.get('gp_heteroscedastic', False))
adaptive = not gp_only and len(tau_trials) > 1
if gp_only:
    mode_name = 'Model-free GP'
elif data['use_gp_correction']:
    mode_name = 'Reinforcement twinning' if adaptive else 'Fixed-twin-assisted GP'
else:
    mode_name = 'Adaptive model-based' if adaptive else 'Fixed twin only'

selection = str(data.get('best_section', 'greedy'))
selected_label = f'Selected policy ({selection})'
best_trial = int(data['best_trial'].item())
best = episodes[best_trial]
best_time = elapsed[best_trial]
best_fresh = fresh[best_trial]
affine = bool(data.get('use_affine_feedforward', False))
optimize_r = bool(data.get('optimize_r', np.ptp(data['selected_r']) > 0))
if 'selected_gains' in data:
    gains = data['selected_gains']
else:
    pi_columns = slice(2, 4) if affine else slice(0, 2)
    gains = data['selected_policies'][:, pi_columns]
kp, ki = gains[best_trial]
r = data['selected_r'][best_trial]
slice_label = f'R={r:.4g}'
other_controls = ['R'] if optimize_r else []
if affine:
    params = dict(zip(data['parameter_names'], data['selected_parameters'][best_trial]))
    slice_label = f"κ={params['kappa']:.3f}, ζ={params['zeta_deg']:.3f}°, {slice_label}"
    other_controls = ['κ', 'ζ', *other_controls]
policy_label = f'Trial {best_trial + 1}, Kp={kp:.3f}, Ki={ki:.3f}, {slice_label}'
tested_label = 'Tested gains'
if other_controls:
    tested_label += f" (all tested {', '.join(other_controls)})"


# %% Averaged lift
# A trial runs n_per_trial plant episodes with the same policy. Its cost averages their fresh lift readings in
# windows of cost_bin seconds before squaring the error, so the mean plotted here is the signal the search scored.
plot_averaged_lift = True  # False plots the fresh readings of the first episode of each trial, as before.
lift_window = None  # Window length (s). None uses the cost_bin of the recording.
averaged_trial = None  # Trial number (from 1) for the averaged-lift figure. None uses the selected trial.

avg_window = float(data['cost_bin']) if lift_window is None and 'cost_bin' in data else float(lift_window or 0.5)
avg_bins = int(np.ceil((control_time[-1] + data['dt'].item()) / avg_window - 1e-9))
if 'all_episodes' in data:
    # Every plant episode, trial after trial. all_episode_trial gives the trial (from 0) that ran it.
    pool_episodes, pool_times = data['all_episodes'], data['all_episode_times']
    pool_ticks, pool_owner = data['all_episode_lift_ticks'], data['all_episode_trial']
else:
    print('This recording has one plant episode per trial: the lift is averaged per window only.')
    pool_episodes, pool_times = episodes, elapsed
    pool_ticks, pool_owner = data['episode_lift_ticks'], np.arange(len(episodes))
n_averaged = int(np.bincount(pool_owner).max())
lift_label = 'Lift (gf)'
if plot_averaged_lift:
    lift_note = f'mean per {avg_window:g} s window of {n_averaged} episode{"s" * (n_averaged > 1)}'
    lift_label = f'Lift (gf), {lift_note}'
    print(f'Averaged lift: {lift_note}.')


def window_means(index, values, size):
    """Mean of values in each window (NaN for a window without reading) and the number of readings per window."""
    count = np.bincount(index, minlength=size)
    total = np.bincount(index, weights=values, minlength=size)
    return np.divide(total, count, out=np.full(size, np.nan), where=count > 0), count


def averaged_lift(i):
    """Lift of trial i averaged per window over the fresh readings of all its episodes.

    Windows, reference averaging and error follow the cost of the bench script (a window without reading is
    skipped). The error of each episode alone is returned too, to compare the noise with and without averaging.
    """
    readings = []
    for j in np.flatnonzero(pool_owner == i):
        keep = pool_ticks[j] == control_ticks  # A held reading is not a new measurement.
        t = pool_times[j][keep]
        readings.append((t, pool_episodes[j][keep, lift_col], np.interp(t, control_time, reference)))
    t, y, ref = (np.concatenate(part) for part in zip(*readings))
    index = np.floor(t / avg_window).astype(int)
    size = max(avg_bins, index.max() + 1)
    lift, count = window_means(index, y, size)
    mean_ref, _ = window_means(index, ref, size)
    episode_lift, episode_error = [], []
    for t, y, ref in readings:
        index = np.floor(t / avg_window).astype(int)
        episode_lift.append(window_means(index, y, size)[0])
        episode_error.append(episode_lift[-1] - window_means(index, ref, size)[0])
    return dict(time=(np.arange(size) + 0.5) * avg_window, lift=lift, reference=mean_ref, error=lift - mean_ref,
                count=count, episode_lift=episode_lift, episode_error=episode_error)


def lift_trace(i):
    """(time, lift) of trial i: the lift averaged per window over its episodes, or its first episode's readings."""
    if plot_averaged_lift:
        average = averaged_lift(i)
        return average['time'], average['lift']
    return control_time[fresh[i]], episodes[i, fresh[i], lift_col]


def raw_trace(history, history_fresh):
    """(time, lift) of the fresh readings of one episode."""
    return control_time[history_fresh], history[history_fresh, lift_col]


def tracking_panel(ax, baseline, selected, disturbance, title, ylabel='Lift (gf)'):
    # baseline and selected are (time, lift) pairs. Both policies receive the same lift reference and fan command.
    ax.plot(*baseline, color='C0', label='Baseline')
    ax.plot(*selected, color='C1', label=selected_label)
    ax.plot(control_time, reference, 'k--', label='Imposed lift reference')
    ax.set(title=title, xlabel='Nominal control time (s)', ylabel=ylabel)
    fan_ax = ax.twinx()
    fan_ax.step(control_time, disturbance, where='post', color='C4', linestyle='-.',
                linewidth=1.5, label='Fan command')
    fan_ax.set_ylim(fan_limits)
    fan_ax.set_ylabel('Fan duty (%)', color='C4')
    fan_ax.tick_params(axis='y', colors='C4')
    fan_ax.legend(handles=[*ax.lines, *fan_ax.lines], ncol=4, fontsize=9, columnspacing=1.2)

#%%

plt.close('all')
# %% Search progress and tracking
fig, axes = plt.subplots(4, 1, figsize=(10, 11), constrained_layout=True)
fig.suptitle(f'{mode_name} on the test bench\n{policy_label}')
axes[0].plot(trials, objective, 'o', markersize=4, label='Measured objective')
axes[0].plot(trials, np.minimum.accumulate(objective), label='Best measured so far')
selection_scores = objective
if selection == 'posterior':
    # The final surrogate re-evaluates all tested policies after training.
    selection_scores = data['posterior_objectives']
    axes[0].plot(trials, selection_scores, 'x', markersize=5, label='Final posterior objective')
axes[0].scatter(best_trial + 1, selection_scores[best_trial], marker='*', s=110,
                color='C3', label=selected_label, zorder=3)
if np.all(selection_scores > 0.) and objective.min() > 0. and objective.max() > 10. * objective.min():
    axes[0].set_yscale('log')
axes[0].set(xlabel='Plant trial', ylabel='Search objective')
axes[0].legend(ncol=2)

if gp_only:
    rmse = data['tracking_rmse'] if 'tracking_rmse' in data else np.sqrt(
        np.mean((episodes[:, :, lift_col] - reference)**2, axis=1))
    axes[1].plot(trials, rmse, 'o-', markersize=4, label='Tested policy')
    axes[1].set(xlabel='Plant trial', ylabel='Lift RMSE (gf)')
else:
    axes[1].step(np.r_[tau_trials, len(trials)], np.r_[tau_history, tau_history[-1]],
                 where='post', label='Twin estimate' if adaptive else 'Fixed twin')
    axes[1].set(xlabel='Plant trials completed', ylabel='Fan time constant (s)')
axes[1].legend()

tracking_panel(axes[2], lift_trace(0), lift_trace(best_trial), data['fan_command'],
               'Training fan profile' + (f' (lift: {lift_note})' if plot_averaged_lift else ''))
# The validation runs are single episodes: they are never averaged.
tracking_panel(axes[3], raw_trace(baseline_validation, baseline_validation_fresh),
               raw_trace(best_validation, best_validation_fresh), data['validation_fan'],
               'Validation fan profile' + (' (single episode)' if plot_averaged_lift and n_averaged > 1 else ''))
for ax in axes:
    ax.grid(True, alpha=0.3)
save(fig, 'policy_searchcontinuous.png')

# %% Measured lift in trials with the most, median and fewest fresh readings
counts = fresh.sum(axis=1)
# Keep the three episodes distinct when many PI loops receive every reading.
ranked = np.argsort(counts, kind='stable')
fewest, middle, most = ranked[[0, len(ranked) // 2, -1]]

fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
for i, label in [(most, 'Most'), (middle, 'Nearest median'), (fewest, 'Fewest')]:
    ax.plot(control_time[fresh[i]], episodes[i, fresh[i], lift_col],
            label=f'{label} — trial {i + 1} ({counts[i]} samples)')
ax.plot(control_time, reference, 'k--', label='Imposed lift reference')
ax.set(title='Lift tracking by number of fresh measurements',
       xlabel='Nominal control time (s)', ylabel='Lift (gf)',
       xlim=(control_time[0], control_time[-1] + data['dt'].item()))
ax.grid(True, alpha=0.3)
ax.legend(ncol=2)
save(fig, 'policy_lift_sample_counts.png')

# %% Measured lift for the best, median and worst tested gains
costs = data['measured_scores']
cost_order = np.argsort(costs, kind='stable')
# For an even number of trials, use the upper middle trial.
gain_trials = cost_order[[0, len(cost_order) // 2, -1]]

fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
for i, rank, color in zip(gain_trials, ('Best', 'Median', 'Worst'), ('C0', 'C1', 'C3')):
    gain_p, gain_i = gains[i]
    label = (f'{rank} — trial {i + 1} (J={costs[i]:.1f})\n'
             f"Kp={gain_p:.3f}, Ki={gain_i:.3f}, R={data['selected_r'][i]:.4g}")
    if affine:
        controls = dict(zip(data['parameter_names'], data['selected_parameters'][i]))
        label += f"\nκ={controls['kappa']:.3f}, ζ={controls['zeta_deg']:.3f}°"
    # Align each new reading with the imposed reference at its control tick.
    ax.plot(*lift_trace(i), '.-', color=color, markersize=3, linewidth=1.3, label=label)
ax.plot(control_time, reference, 'k--', linewidth=2, label='Imposed lift reference')
ax.set(xlabel='Nominal control time (s)', ylabel=lift_label,
       xlim=(control_time[0], control_time[-1] + data['dt'].item()))
ax.grid(True, alpha=0.3)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=9)
save(fig, 'policy_lift_gain_comparison.png')

#%% Compare measured lift for three chosen trials
a, b, c = 5, 10, 20 # Trial numbers start at 1.

fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
for trial in (a, b, c):
    i = trial - 1
    gain_p, gain_i = gains[i]
    label = f'Trial {trial}'
    if affine:
        controls = dict(zip(data['parameter_names'], data['selected_parameters'][i]))
        label += f"  (κ={controls['kappa']:.3f}, ζ={controls['zeta_deg']:.3f}°)"
    label += f"\nKp={gain_p:.3f}, Ki={gain_i:.3f}, R={data['selected_r'][i]:.4g}"
    ax.plot(*lift_trace(i), '.-', markersize=3, linewidth=1.3, label=label)
ax.plot(control_time, reference, 'k--', linewidth=2, label='Imposed lift reference')
ax.set(title='Measured lift for selected trials', xlabel='Nominal control time (s)',
       ylabel=lift_label, xlim=(control_time[0], control_time[-1] + data['dt'].item()))
ax.grid(True, alpha=0.3)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=9)
save(fig, 'policy_lift_selected_trials.png')

# %% Averaged lift of one trial: its episodes, their mean per window and the tracking error behind the cost
trial = best_trial if averaged_trial is None else averaged_trial - 1
average = averaged_lift(trial)
used = average['count'] > 0
pooled_mse = np.mean(average['error'][used]**2)
single_mse = np.mean([np.mean(error[~np.isnan(error)]**2) for error in average['episode_error']])
trial_gain_p, trial_gain_i = gains[trial]
print(f'Trial {trial + 1}: binned tracking MSE {pooled_mse:.1f} gf² with the episodes averaged, '
      f'{single_mse:.1f} gf² on average for one episode ({np.mean(average["count"][used]):.1f} readings per window).')
if 'trial_episode_costs' in data and bool(data.get('pool_trial_lift', False)) and avg_window == data['cost_bin']:
    # The saved trial cost replaces the mean of the episode tracking terms by the averaged one.
    saved = data['measured_scores'][trial] - np.mean(data['trial_episode_costs'][trial])
    print(f'Saved cost difference (trial cost - mean episode cost) {saved:.3f}, this plot {pooled_mse - single_mse:.3f}.')

fig, (ax, ax_error) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True,
                                   gridspec_kw={'height_ratios': [3, 1.3]})
fig.suptitle(f'Trial {trial + 1}, Kp={trial_gain_p:.3f}, Ki={trial_gain_i:.3f}: lift averaged per {avg_window:g} s window\n'
             f'Binned tracking MSE {pooled_mse:.1f} gf² averaged, {single_mse:.1f} gf² for one episode')
for k, (episode_lift, episode_error) in enumerate(zip(average['episode_lift'], average['episode_error'])):
    ax.plot(average['time'], episode_lift, color=f'C{2 + k}', alpha=0.6, linewidth=1,
            label=f'Episode {k + 1} of the trial')
    ax_error.plot(average['time'], episode_error, '.', color=f'C{2 + k}', alpha=0.6)
ax.plot(average['time'], average['lift'], 'o-', color='C1', markersize=4, linewidth=2,
        label=f'Mean of the {len(average["episode_lift"])} episode{"s" * (len(average["episode_lift"]) > 1)}')
# Figure 5 only. Filter the pooled mean without changing the scored lift.
if 'controller_coeff_history' in data and 'lqr_dt' in data:
    lpf_tau = avg_window  # s, adjustable independently of the pitch speed limit
    pitch_rate = np.deg2rad(0.22) / float(data['lqr_dt'])
    _, a1, _, a3 = data['controller_coeff_history'][trial]
    duty = pool_episodes[pool_owner == trial, :, estimate_col].mean(axis=0)
    # The controller polar has slope dL/dpitch = a1 + a3 * duty (gf/rad).
    lift_rate = pitch_rate * np.abs(a1 + a3 * np.interp(average['time'], control_time, duty))
    filtered = np.full_like(average['lift'], np.nan)
    valid_bins = np.flatnonzero(used)
    filtered[valid_bins[0]] = average['lift'][valid_bins[0]]
    for prev, current in zip(valid_bins[:-1], valid_bins[1:]):
        dt_bin = average['time'][current] - average['time'][prev]
        change = -np.expm1(-dt_bin / lpf_tau) * (average['lift'][current] - filtered[prev])
        limit = lift_rate[current] * dt_bin
        filtered[current] = filtered[prev] + np.clip(change, -limit, limit)
    ax.plot(average['time'], filtered, color='C0', linewidth=2,
            label=f'Rate-limited LPF (τ={lpf_tau:g} s)')
    ax_error.plot(average['time'], filtered - average['reference'], color='C0',
                  linewidth=1.6, label='Filtered error')
ax.plot(control_time, reference, 'k--', label='Imposed lift reference')
ax.set(ylabel='Lift (gf)', xlim=(control_time[0], control_time[-1] + data['dt'].item()))
fan_ax = ax.twinx()
fan_ax.step(control_time, data['fan_command'], where='post', color='C4', linestyle='-.',
            linewidth=1.5, label='Fan command')
fan_ax.set_ylim(fan_limits)
fan_ax.set_ylabel('Fan duty (%)', color='C4')
fan_ax.tick_params(axis='y', colors='C4')
fan_ax.legend(handles=[*ax.lines, *fan_ax.lines], ncol=3, fontsize=9, columnspacing=1.2)
ax_error.bar(average['time'], average['error'], width=0.9 * avg_window, color='C1', alpha=0.7,
             label='Error of the mean')
ax_error.axhline(0., color='k', linewidth=0.8)
ax_error.set(xlabel='Nominal control time (s)', ylabel='Window error (gf)')
ax_error.legend(loc='upper right', fontsize=9)
for axis in (ax, ax_error):
    axis.grid(True, alpha=0.3)
save(fig, 'policy_lift_averaged_trial.png')

# %% Best gains: lift of every episode of the selected trial and their mean
# Each episode only has fresh readings at its own ticks, so every episode is interpolated linearly onto the control
# grid between its readings before averaging. The mean is plotted only where all episodes have readings.
best_ids = np.flatnonzero(pool_owner == best_trial)
episode_grid = []
fig, (ax, ax_spread) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True,
                                    gridspec_kw={'height_ratios': [3, 1.3]})
fig.suptitle(f'Lift of the {len(best_ids)} episode{"s" * (len(best_ids) > 1)} of the selected gains\n{policy_label}')
for k, j in enumerate(best_ids):
    keep = pool_ticks[j] == control_ticks  # A held reading is not a new measurement.
    t, y = pool_times[j][keep], pool_episodes[j][keep, lift_col]
    ax.plot(t, y, '.-', color=f'C{2 + k}', markersize=2.5, linewidth=0.8, alpha=0.7,
            label=f'Episode {k + 1} ({keep.sum()} readings)')
    episode_grid.append(np.where((control_time >= t[0]) & (control_time <= t[-1]),
                                 np.interp(control_time, t, y), np.nan))
episode_grid = np.array(episode_grid)
mean_lift = np.mean(episode_grid, axis=0)
if len(best_ids) > 1:
    ax.plot(control_time, mean_lift, color='C1', linewidth=2.2, label=f'Mean of the {len(best_ids)} episodes')
else:
    print('This recording has one plant episode per trial: the mean lift is that episode.')
ax.plot(control_time, reference, 'k--', linewidth=1.8, label='Imposed lift reference')
ax.set(ylabel='Lift (gf)', xlim=(control_time[0], control_time[-1] + data['dt'].item()))
fan_ax = ax.twinx()
fan_ax.step(control_time, data['fan_command'], where='post', color='C4', linestyle='-.',
            linewidth=1.5, label='Fan command')
fan_ax.set_ylim(fan_limits)
fan_ax.set_ylabel('Fan duty (%)', color='C4')
fan_ax.tick_params(axis='y', colors='C4')
fan_ax.legend(handles=[*ax.lines, *fan_ax.lines], ncol=3, fontsize=9, columnspacing=1.2)
mean_error = mean_lift - reference
ax_spread.plot(control_time, mean_error, color='C1', linewidth=1.5, label='Mean lift - reference')
if len(best_ids) > 1:
    spread = np.std(episode_grid, axis=0, ddof=1)
    ax_spread.fill_between(control_time, mean_error - spread, mean_error + spread, color='C1', alpha=0.25,
                           linewidth=0, label='± std between episodes')
    print(f'Selected gains: RMS of (mean lift - reference) {np.sqrt(np.nanmean(mean_error**2)):.2f} gf, '
          f'RMS std between episodes {np.sqrt(np.nanmean(spread**2)):.2f} gf.')
ax_spread.axhline(0., color='k', linewidth=0.8)
ax_spread.set(xlabel='Nominal control time (s)', ylabel='Error (gf)')
ax_spread.legend(loc='upper right', fontsize=9, ncol=2)
for axis in (ax, ax_spread):
    axis.grid(True, alpha=0.3)
save(fig, 'policy_lift_best_episodes.png')

# %% Saved surrogate slice and measured plant cost map
plot_gains = data['plot_gains']
predicted = data['surrogate_objective_mean']
kp_grid = np.unique(plot_gains[:, 0])
ki_grid = np.unique(plot_gains[:, 1])
grid = np.full((len(ki_grid), len(kp_grid)), np.nan)
grid[np.searchsorted(ki_grid, plot_gains[:, 1]),
     np.searchsorted(kp_grid, plot_gains[:, 0])] = predicted
predicted_best = plot_gains[np.nanargmin(predicted)]
surrogate_title = f'{mode_name} surrogate\n{slice_label}'
if not gp_only and data.get('use_twin_noise', False):
    surrogate_title += f", {int(data['N_MC'])} noisy twin rollouts per policy"

# Different settings of the other controls can give exactly the same PI gains.
trial_groups = {}
for trial, point in zip(trials, gains):
    trial_groups.setdefault(tuple(point), []).append(str(trial))
later = np.array([np.all(gains[i + 1:] == point, axis=1).sum() for i, point in enumerate(gains)])

def gain_map(cost_grid, grid_minimum, title, cost_label, minimum_label='Grid minimum', policy_label=selected_label):
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    mesh = ax.pcolormesh(kp_grid, ki_grid, cost_grid, shading='nearest', cmap='viridis')
    ax.scatter(*gains.T, c='white', edgecolors='black', s=26, label=tested_label,
               clip_on=False, zorder=3)
    for point, trial_numbers in trial_groups.items():
        right = point[0] > kp_grid[-2]
        top = point[1] > ki_grid[-2]
        ax.annotate(', '.join(trial_numbers), point, xytext=(-4 if right else 4, -4 if top else 4),
                    ha='right' if right else 'left', va='top' if top else 'bottom',
                    textcoords='offset points', fontsize=7, color='white')
    ax.scatter(*grid_minimum, color='C3', marker='*', s=125, label=minimum_label,
               clip_on=False, zorder=4)
    ax.scatter(kp, ki, color='gold', edgecolors='black', marker='*', s=145,
               label=policy_label, clip_on=False, zorder=4)
    # Nearest shading extends half a cell past the tested domain by default.
    ax.set(xlabel='Kp', ylabel='Ki', title=title,
           xlim=kp_grid[[0, -1]], ylim=ki_grid[[0, -1]])
    ax.legend()
    fig.colorbar(mesh, ax=ax, label=cost_label)
    return fig


fig = gain_map(grid, predicted_best, surrogate_title, 'Predicted objective')
save(fig, 'policy_surrogatecontinuous.png')

# Map the measured episode costs at the exact gains tested on the bench.
plant_cost = data['measured_scores']
fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)

# At repeated gains the earlier trial forms an outer ring around the later one.
diameters = 9 + 8 * later
points = ax.scatter(*gains.T, c=plant_cost, cmap='viridis', norm=cost_norm(plant_cost),
                    s=diameters**2, edgecolors='black', linewidths=0.6)

minimum = np.argmin(plant_cost)
ax.scatter(*gains[minimum], marker='*', s=320, facecolors='none', edgecolors='C3', linewidths=1.5, label=f'Lowest measured cost — trial {minimum + 1}')
ax.set(xlabel='Kp', ylabel='Ki', title=f'Measured plant cost — {mode_name}\n{tested_label}')
ax.margins(x=0.06, y=0.10)
ax.set_axisbelow(True)
ax.grid(True, alpha=0.25)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10))
fig.colorbar(points, ax=ax, label='Measured episode cost J')

# Place the cost labels around the markers without moving the measured points.
fig.canvas.draw()
pixels_per_point = fig.dpi / 72
occupied = []
for (x, y), diameter in zip(ax.transData.transform(gains), diameters):
    radius = (diameter / 2 + 1) * pixels_per_point
    occupied.append(Bbox.from_extents(x - radius, y - radius, x + radius, y + radius))
for point, cost, diameter in zip(gains, plant_cost, diameters):
    label = ax.annotate(f'{cost:.1f}', point, xytext=(0, 0), textcoords='offset points',
                        ha='center', va='center', fontsize=8,
                        arrowprops=dict(arrowstyle='-', color='0.4', lw=0.6,
                                        shrinkA=0, shrinkB=diameter / 2))
    box = label.get_window_extent().padded(1)
    for dx, dy in [(0, 15), (0, -15), (25, 0), (-25, 0), (23, 15), (-23, 15),
                   (23, -15), (-23, -15), (0, 28), (0, -28), (28, 28), (-28, 28),
                   (28, -28), (-28, -28), (23, 3), (-23, 3), (45, 0), (-45, 0)]:
        bounds = box.translated(dx * pixels_per_point, dy * pixels_per_point)
        if (ax.bbox.contains(*bounds.min) and ax.bbox.contains(*bounds.max)
                and not bounds.count_overlaps(occupied)):
            break
    else:
        dx, dy = 0, 15
        bounds = box.translated(0, dy * pixels_per_point)
    label.set_position((dx, dy))
    occupied.append(bounds)
save(fig, 'policy_measured_cost_map.png')

# The measured points project the full policies onto Kp and Ki. Only the grid
# holds the other controls at the selected values.
fig, (ax_pred, ax_meas) = plt.subplots(
    1, 2, sharex=True, sharey=True, figsize=(11, 5), constrained_layout=True)
norm = cost_norm(np.r_[predicted, objective])
mesh = ax_pred.pcolormesh(kp_grid, ki_grid, grid, shading='nearest', cmap='viridis', norm=norm)
ax_pred.scatter(*predicted_best, color='C3', marker='*', s=125, label='Grid minimum',
                clip_on=False, zorder=3)
ax_pred.set(xlabel='Kp', ylabel='Ki', title=surrogate_title,
            xlim=kp_grid[[0, -1]], ylim=ki_grid[[0, -1]])
ax_pred.legend()
ax_meas.scatter(*gains.T, c=objective, cmap='viridis', norm=norm,
                edgecolors='black', s=(6 + 6 * later)**2, clip_on=False, zorder=3)
ax_meas.scatter(kp, ki, color='gold', edgecolors='black', marker='*', s=145,
                label=selected_label, clip_on=False, zorder=4)
ax_meas.set(xlabel='Kp', title=f'Measured objective\n{tested_label}')
ax_meas.legend()
fig.colorbar(mesh, ax=(ax_pred, ax_meas), label='Episode objective')
save(fig, 'policy_plant_return_mapcontinuous.png')

# %% Fan duty on the validation run
fan_command = best_validation[:, command_col]
if 'controller_tau_history' in data:
    controller_tau = data['controller_tau_history'][best_trial]
elif affine:
    controller_tau = data['initial_tau'].item()
else:
    controller_tau = data['selected_policies'][best_trial, 2]
fan_label = 'Controller estimate'
if not gp_only and controller_tau == tau_history[-1]:
    fan_label += ' and twin output'

fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
ax.step(best_validation_time, fan_command, where='post', linewidth=2.5,
        label='Commanded fan duty')
ax.plot(best_validation_time, best_validation[:, estimate_col], '--',
        label=f'{fan_label} (τ = {controller_tau:.3f} s)')
if not gp_only and controller_tau != tau_history[-1]:
    # An affine controller keeps its initial inverse even when the twin adapts.
    fan_step = data['model_dt'].item() / tau_history[-1]
    fan_output = np.empty_like(fan_command, dtype=float)
    fan_output[0] = fan_command[0]
    for k in range(1, len(fan_command)):
        fan_output[k] = fan_output[k - 1] + fan_step * (fan_command[k - 1] - fan_output[k - 1])
    ax.plot(best_validation_time, fan_output, ':o', markevery=max(1, len(fan_output) // 25),
            markersize=4, markerfacecolor='none', label=f'Final twin output (τ = {tau_history[-1]:.3f} s)')
ax.set(title=f'Validation fan profile\n{policy_label}', xlabel='Elapsed time (s)',
       ylabel='Fan duty (%)')
ax.grid(True, alpha=0.3)
ax.legend()
save(fig, 'policy_fancontinuous.png')

# %% Lift-polar coefficients
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, constrained_layout=True)
for j, (ax, unit) in enumerate(zip(axes.flat, ('gf', 'gf/rad', 'gf/%', 'gf/(rad %)'))):
    ax.step(np.r_[tau_trials, len(trials)],
            np.r_[coefficients[:, j], coefficients[-1, j]], where='post')
    ax.set(xlabel='Plant trials completed', ylabel=f'a{j} ({unit})')
    ax.grid(True, alpha=0.3)
if gp_only:
    fig.suptitle('Controller polar coefficients' if data.get('feedforward', True)
                 else 'Initial polar coefficients (unused by GP)')
elif adaptive:
    fig.suptitle('Twin polar coefficient identification')
else:
    fig.suptitle('Fixed twin polar coefficients')
save(fig, 'policy_polarcontinuous.png')

# %% Calibration polars, model predictions and experimental lift
if calibration_data is not None:
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)

    # Plot each lift reading once, at the tick when it entered the history.
    samples = np.concatenate((episodes[fresh], baseline_validation[baseline_validation_fresh],
                              best_validation[best_validation_fresh]))
    scatter = ax.scatter(np.rad2deg(samples[:, wing_col]), samples[:, lift_col],
                         c=samples[:, estimate_col], cmap='cividis', s=7,
                         alpha=0.35, linewidths=0, zorder=1, label='Experiment lift')
    fig.colorbar(scatter, ax=ax, label='Controller estimate of effective fan duty (%)')

    if gp_only:
        model_label = 'controller' if data.get('feedforward', True) else 'initial model (unused)'
    else:
        model_label = 'initial twin' if adaptive else 'fixed twin'
    if data.get('use_calibration_coeffs', False):
        model_label += ' (calibration fit)'
    model_polars = [(model_label, ':', coefficients[0])]
    if adaptive and not np.array_equal(coefficients[0], coefficients[-1]):
        model_polars.append(('final twin', '--', coefficients[-1]))
    for duty, (pitch, lift) in zip(duties, load_lift_polars()):
        ax.plot(pitch, lift, 'o-', color=colors[duty], label=f'{duty}% calibration')
        grid = np.linspace(pitch.min(), pitch.max(), 100)
        angle_rad = np.deg2rad(grid)
        for label, linestyle, (a0, a1, a2, a3) in model_polars:
            twin_lift = a0 + a1 * angle_rad + a2 * duty + a3 * duty * angle_rad
            ax.plot(grid, twin_lift, linestyle, color=colors[duty], label=f'{duty}% {label}')
    ax.set(title=f'{calibration_label} — {mode_name}', xlabel='Pitch angle (deg)',
           ylabel='Lift (gf)')
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=1 + len(model_polars))
    save(fig, 'policy_polar_comparisoncontinuous.png')

# %% Measured lift over all training episodes
lift_data = episodes[:, :, lift_col][fresh]

plt.figure()
plt.plot(np.flatnonzero(fresh), lift_data)

# %% Calibration pitch sweeps
if calibration_data is not None:
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for duty in [0, *duties]:
        suffix = f'd{duty}_n{repeats}_polar.npy'
        times = np.load(polar_dir / f't_{suffix}', allow_pickle=False)
        angles = np.load(polar_dir / f'angle_{suffix}', allow_pickle=False)
        color = colors.get(duty, 'gray')
        label = f'{duty}% duty' if duty else '0% duty (tare)'
        for rep, (rep_time, rep_angle) in enumerate(zip(
            np.split(times - times[0], repeats), np.split(angles, repeats),
        )):
            ax.plot(rep_time, rep_angle, '.-', color=color, alpha=0.8,
                    label=label if rep == 0 else None)
    ax.set(title=f'{calibration_label} pitch sweeps', xlabel='Elapsed time (s)',
           ylabel='Pitch angle (deg)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, 'policy_calibration_pitch_sweeps.png')

# %% Lift, pitch, pulses and fan duty in the selected training trial
fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True, constrained_layout=True)
fig.suptitle(f'Selected training episode{f" (the first of the trial's {n_averaged})" * (n_averaged > 1)}\n{policy_label}')
lift_time = best_time[best_fresh]
measured_lift = best[best_fresh, lift_col]
axes[0].plot(lift_time, measured_lift, label='Measured lift')
if plot_averaged_lift and n_averaged > 1:
    axes[0].plot(*lift_trace(best_trial), 'o-', color='C5', markersize=3, linewidth=1.6,
                 label=f'Mean of the trial\'s {n_averaged} episodes per {avg_window:g} s')
if 'filtered_lift_gf' in columns and data.get('use_lift_filter', True):
    axes[0].plot(lift_time, best[best_fresh, columns['filtered_lift_gf']],
                 color='C4', linewidth=1.8, label='Filtered lift (PI input)')
elif 'filtered_lift_gf' not in columns:
    # Reconstruct the filter directly on the sequence of fresh readings.
    filter_alpha = float(data.get('lift_filter_alpha', legacy_lift_filter_alpha))
    filtered_lift = measured_lift.copy()
    for k in range(1, len(measured_lift)):
        previous = filtered_lift[k - 1]
        filtered_lift[k] = previous + filter_alpha * (measured_lift[k] - previous)
    axes[0].plot(lift_time, filtered_lift, color='C4',
                 linewidth=1.8, label=f'Filtered lift (offline, α={filter_alpha:g})')
axes[0].plot(best_time, reference, 'k--', label='Reference')
# Use the same pitch and estimated duty for calibration and both twin estimates.
lift_pitch_rad = best[best_fresh, wing_col]
lift_duty = best[best_fresh, estimate_col]
if calibration_data is not None:
    from scipy.interpolate import RegularGridInterpolator

    polars = load_lift_polars()
    pitch_grid = polars[0][0]
    lift_table = np.array([np.interp(pitch_grid, pitch, lift) for pitch, lift in polars])
    polar_lift = RegularGridInterpolator((duties, pitch_grid), lift_table,
                                        bounds_error=False, fill_value=np.nan)
    lift_pitch = np.rad2deg(lift_pitch_rad)
    expected_lift = polar_lift(np.column_stack((lift_duty, lift_pitch)))
    axes[0].plot(lift_time, expected_lift, color='C1',
                 label=f'{calibration_label} at recorded pitch and estimated duty')
if not gp_only:
    lift_features = np.column_stack((np.ones_like(lift_pitch_rad), lift_pitch_rad,
                                     lift_duty, lift_duty * lift_pitch_rad))
    if adaptive:
        initial_twin_lift = lift_features @ coefficients[0]
        axes[0].plot(lift_time, initial_twin_lift, color='C3',
                     linestyle=':', linewidth=1.8, label='Initial twin')
    final_twin_lift = lift_features @ coefficients[-1]
    axes[0].plot(lift_time, final_twin_lift, color='C2', linestyle='-.',
                 label='Final twin' if adaptive else 'Fixed twin')
axes[0].set_ylabel('Lift (gf)')
axes[0].legend(ncol=2, fontsize=9)

axes[1].plot(best_time, np.rad2deg(best[:, wing_col]), label='Measured pitch')
axes[1].step(best_time, np.rad2deg(best[:, target_col]), '--', where='post',
             label='Pitch target')
axes[1].set_ylabel('Pitch (deg)')
axes[1].legend()

axes[2].step(best_time, best[:, pulses_col], where='post', linewidth=0.8)
axes[2].set_ylabel('Signed pulses')

axes[3].step(best_time, best[:, command_col], where='post', label='Commanded duty')
axes[3].plot(best_time, best[:, estimate_col], label='Estimated effective duty')
axes[3].set(xlabel='Elapsed time (s)', ylabel='Fan duty (%)')
axes[3].legend()
for ax in axes:
    ax.grid(True, alpha=0.3)
save(fig, 'policy_alphacontinuous.png')

# %% Measured and reconstructed pitch in the selected training trial
code_dir = str(HERE.parents[1])
if code_dir not in sys.path:
    sys.path.insert(0, code_dir)
from SIMULATION.TWIN2.controller import wing_model

# Match the assimilation replay: record pitch before applying each signed pulse.
motor_step = np.deg2rad(360. / 1600)
A, B = wing_model(data['model_dt'].item(), motor_step)
state = best[0, [wing_col, columns['wing_rad_s'], columns['motor_rad']]].copy()
reconstructed_pitch = np.empty(len(best))
for k, pulse in enumerate(best[:, pulses_col]):
    reconstructed_pitch[k] = state[0]
    state = A @ state + B.ravel() * pulse

fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
ax.plot(best_time, np.rad2deg(best[:, wing_col]), label='Measured pitch')
ax.plot(best_time, np.rad2deg(reconstructed_pitch), '--', label='Reconstructed pitch')
ax.set(title=f'Pitch comparison for trial {best_trial + 1}',
       xlabel='Elapsed time (s)', ylabel='Pitch angle (deg)')
ax.grid(True, alpha=0.3)
ax.legend()
save(fig, 'policy_pitch_replay.png')

# %% Original objective terms at the recorded validation times
dt = data['dt'].item()
pi_steps = round(data['pi_dt'].item() / dt)
lqr_steps = round(data['lqr_dt'].item() / dt)
lift_cost = (best_validation[:, lift_col] - reference)**2
pitch_changes = np.diff(np.rad2deg(best_validation[::pi_steps, target_col]))
pulse_changes = np.diff(best_validation[::lqr_steps, pulses_col])
pitch_cost = data['alpha_cost'].item() * pitch_changes**2
pulse_cost = data['pulse_switch_weight'].item() * pulse_changes**2

fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
ax.plot(best_validation_time[best_validation_fresh], lift_cost[best_validation_fresh],
        label='Squared lift error')
ax.plot(best_validation_time[::pi_steps][1:], pitch_cost, '.-', label='Pitch target penalty')
ax.plot(best_validation_time[::lqr_steps][1:], pulse_cost, label='Pulse switching penalty')
ax.set(title=f'Validation stage costs\n{policy_label}', xlabel='Elapsed time (s)',
       ylabel='Stage cost')
ax.grid(True, alpha=0.3)
ax.legend()
save(fig, 'policy_cost_termscontinuous.png')

# %% Twin assimilation on held-out experimental episodes
assimilation_losses = data['assimilation_validation_losses']
if len(assimilation_losses):
    updates = tau_trials[1:]
    old, proposed = assimilation_losses.T
    accepted = data['assimilation_accepted']
    retained = np.where(accepted, proposed, old)
    fig, (ax_loss, ax_rmse) = plt.subplots(
        1, 2, figsize=(11, 4), constrained_layout=True)
    ax_loss.plot(updates, old, 'o--', label='Twin before update')
    ax_loss.plot(updates, retained, 'o-', label='Retained twin')
    if np.any(~accepted):
        ax_loss.scatter(updates[~accepted], proposed[~accepted], marker='x',
                        color='C3', label='Rejected proposal')
    ax_loss.set(ylabel='Assimilation loss', title='Held-out assimilation loss')

    tau_updates = data['tau_updates']
    before_rmse, after_rmse = tau_updates[:, 4:6].T
    ax_rmse.plot(updates, before_rmse, 'o--', label='Twin before update')
    ax_rmse.plot(updates, np.where(accepted, after_rmse, before_rmse),
                 'o-', label='Retained twin')
    ax_rmse.set(ylabel='Lift RMSE (gf)', title='Held-out replay error')
    for ax in (ax_loss, ax_rmse):
        ax.set(xlabel='Plant trials completed', xticks=updates)
        ax.grid(True, alpha=0.3)
        ax.legend()
    save(fig, 'policy_assimilation_losscontinuous.png')

# %% Mean plant LQR interval per training trial
if 'plant_dt_lqr' in data:
    nominal_lqr_ms = 1000 * data['lqr_dt'].item()
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    ax.plot(trials, 1000 * data['plant_dt_lqr'], 'o-', markersize=4, label='Plant mean')
    ax.axhline(nominal_lqr_ms, color='k', linestyle='--', label=f'Nominal ({nominal_lqr_ms:g} ms)')
    ax.set(xlabel='Plant trial', ylabel='Mean LQR interval (ms)')
    ax.locator_params(axis='x', integer=True)
    ax.ticklabel_format(axis='y', useOffset=False)
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, 'policy_plant_dt_lqr.png')
else:
    print('Skipping the LQR timing plot because this recording has no plant_dt_lqr data.')


# %% Figure A - Predicted cost before each trial
use_affine_calibration = bool(data.get('use_affine_calibration', True))

def replay_training_scores(stage, count, polars, episodes_per_trial):
    """Rebuild the overwritten twin costs on each earlier policy's own fan profile."""
    from collections import deque
    from scipy.linalg import solve_discrete_are
    from SIMULATION.TWIN2.controller import wing_model

    dt = float(data['dt'])
    ticks = data['pi_ticks']
    intervals = np.r_[data['pi_dt'], np.diff(ticks) * dt]
    lqr_steps = round(float(data['lqr_dt']) / dt)
    motor_step, limit = np.deg2rad([360. / 1600, 15.])
    A, B = wing_model(dt, motor_step)
    profiles = data['trial_fans'][:count]
    policies = data['selected_policies'][:count]
    kappa, zeta, kp, ki = policies[:, :4].T
    zeta, kp, ki = np.deg2rad([zeta, kp, ki])

    # The bench uses the calibration polar for the starting pitch and the LQR gain.
    angles = np.deg2rad(polars[0][0])
    table = np.array([np.interp(angles, np.deg2rad(pitch), lift) for pitch, lift in polars])
    trim = float(data['initial_state'][0])
    nominal = data['fan_command'][0]

    def calibration_lift(angle):
        return np.interp(nominal, duties, [np.interp(angle, angles, row) for row in table])

    slope = (calibration_lift(trim + 1e-4) - calibration_lift(trim - 1e-4)) / 2e-4
    Q = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2, 0.05 / np.deg2rad(12.)**2])
    R = np.array([[data['lqr_pulse_weight']]])
    Ad = np.linalg.matrix_power(A, lqr_steps)
    Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
    P = solve_discrete_are(Ad, Bd, Q, R)
    gain = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()
    initial_lift = np.array([np.interp(profiles[:, 0], duties, row) for row in table.T])
    start = np.clip([np.interp(reference[0], row, angles) for row in initial_lift.T], -limit, limit)

    def delayed(delay):
        offset = round(float(delay) / dt) if data['use_fan_delay'] else 0
        return profiles[:, np.maximum(0, np.arange(len(control_time)) - offset)]

    plant_command = delayed(data['delay_history'][stage])
    controller_command = delayed(data['controller_delay'])
    a0, a1, a2, a3 = coefficients[stage]
    c0, c1, c2, c3 = data['initial_coeffs']
    bins = np.floor(control_time[ticks] / data['cost_bin']).astype(int)

    def replay_episode(seed):
        # Shared noise and missed readings across policies, independent between episodes.
        rng = np.random.default_rng(seed)
        noise = np.zeros(len(control_time))
        if data['use_twin_noise']:
            noise = rng.normal(data['mu'], data['measurement_std'], len(control_time))
        read = np.ones(len(ticks), dtype=bool)
        if data['use_twin_read_gaps']:
            pmf = data['twin_read_gap_pmf']
            slots = np.r_[0, np.cumsum(rng.choice(len(pmf), len(ticks), p=pmf) + 1)]
            read[:] = False
            read[slots[slots < len(ticks)]] = True

        fan = profiles[:, 0].astype(float)
        estimate = fan.copy()
        state = np.column_stack([start, np.zeros(count), start])
        target, integral = start.copy(), np.zeros(count)
        recent = deque(maxlen=int(data['pi_fac']))
        errors = np.zeros((len(ticks), count))
        targets = np.empty_like(errors)
        pulses = np.zeros((len(control_time[::lqr_steps]), count))
        j = 0
        for k, ref in enumerate(reference):
            if j < len(ticks) and k == ticks[j]:
                if read[j]:
                    lift = a0 + a1 * state[:, 0] + a2 * fan + a3 * fan * state[:, 0] + noise[k]
                    errors[j] = lift - ref
                    recent.append(lift)
                    filtered = np.mean(recent, axis=0)
                error = (ref - filtered) / 40.
                inverse = (ref - c0 - c2 * estimate) / (c1 + c3 * estimate)
                proportional = np.clip(kappa * inverse + zeta, -limit, limit) + kp * error
                candidate = np.clip(integral + intervals[j] * error, -2., 2.)
                raw = proportional + ki * candidate
                step = data['pi_rate_limit'] * intervals[j]
                low, high = np.maximum(-limit, target - step), np.minimum(limit, target + step)
                freeze = (raw - np.clip(raw, low, high)) * ki * (candidate - integral) > 0.
                integral = np.where(freeze, integral, candidate)
                target = np.clip(proportional + ki * integral, low, high)
                targets[j] = target
                j += 1

            if k % lqr_steps == 0:
                raw = -np.sum((state - np.column_stack([target, np.zeros(count), target])) * gain, axis=1)
                low = np.maximum(-1, np.ceil((-limit - state[:, 2]) / motor_step - 1e-10))
                high = np.minimum(1, np.floor((limit - state[:, 2]) / motor_step + 1e-10))
                pulse = np.clip(np.clip(np.rint(raw), low, high), -1, 1)
                pulse[(np.abs(state[:, 0]) >= limit) & (pulse * state[:, 0] > 0.)] = 0.
                pulses[k // lqr_steps] = pulse
                state = state @ A.T + pulse[:, None] * B.ravel()
            else:
                state = state @ A.T
            fan += dt / tau_history[stage] * (plant_command[:, k] - fan)
            estimate += dt / data['initial_tau'] * (controller_command[:, k] - estimate)

        actuation = (data['alpha_cost'] * np.mean(np.diff(np.rad2deg(targets), axis=0)**2, axis=0)
                     + data['pulse_switch_weight'] * np.mean(np.diff(pulses, axis=0)**2, axis=0)
                     + data['pulse_weight'] * np.sum(np.abs(pulses), axis=0))
        return errors[read], bins[read], actuation

    costs = []
    for repeat in range(int(data['N_MC']) if data['use_twin_noise'] else 1):
        base_seed = [int(data['run_seed']), 4, repeat] if data['use_twin_noise'] else [0]
        trial_errors, trial_bins, penalties = [], [], []
        for episode in range(episodes_per_trial):
            seed = base_seed if episode == 0 else [*base_seed, 0, episode]
            errors, windows, actuation = replay_episode(seed)
            trial_errors.append(errors)
            trial_bins.append(windows)
            penalties.append(actuation)

        # Match twin_trial_costs: pool fresh readings within a trial, then average trial costs.
        windows = np.concatenate(trial_bins)
        samples = np.bincount(windows)
        used = samples > 0
        totals = np.array([np.bincount(windows, weights=e) for e in np.concatenate(trial_errors).T])
        tracking = np.mean((totals[:, used] / samples[used])**2, axis=1)
        costs.append(tracking + np.mean(penalties, axis=0))
    return np.mean(costs, axis=0)


def predictions_before_trials(indices, episodes_per_trial):
    from gp_surrogate import fit_calibrated_gp

    x = (data['selected_policies'] - data['policy_offset']) / data['policy_scale']
    measured = data['measured_scores']
    trend = np.empty(len(indices))
    combined = np.empty(len(indices))
    predictive_std = np.empty(len(indices))
    lengths = np.full(x.shape[1], float(data['initial_length_scale']))
    stages = np.searchsorted(tau_trials, indices, side='right') - 1
    polars = load_lift_polars() if np.any(stages < len(tau_trials) - 1) else None

    for stage in np.unique(stages):
        rows = np.flatnonzero(stages == stage)
        # Only the last version of the twin's training scores survives in the NPZ.
        training = (data['twin_scores'] if stage == len(tau_trials) - 1 else
                    replay_training_scores(stage, indices[rows[-1]], polars, episodes_per_trial))
        for row in rows:
            i = indices[row]  # Number of completed trials when this policy was selected.
            floor = data['gp_noise_floor_history'][i]
            predict, fitted = fit_calibrated_gp(
                x[:i], measured[:i], training[:i], lengths, float(data['alpha_gp']),
                int(data['gp_likelihood_steps']), noise_floor=floor**2 if np.isfinite(floor) else None,
                length_bounds=tuple(data['gp_length_bounds']),
                use_affine_calibration=use_affine_calibration,
                noise_variances=data['trial_noise_vars'][:i] if gp_heteroscedastic else None)
            if not np.allclose(fitted, data['gp_hyperparameter_history'][i], rtol=1e-4, atol=1e-6):
                return None

            # Candidates were evaluated on the shared fan bank, before the bench trial.
            chosen = np.argmax(data['expected_improvement'][i])
            virtual = data['candidate_twin_scores'][i, chosen]
            twin, correction, gp_std = predict(x[i:i + 1], np.array([virtual]))
            trend[row] = twin[0]
            combined[row] = twin[0] + correction[0]
            # A new trial has no jackknife estimate yet. Use the RMS of past noise
            # estimates for its interval in heteroscedastic mode, never the future observation.
            predictive_std[row] = np.hypot(gp_std[0], fitted[2])
    return trend, combined, predictive_std


# Replay the affine, rate-limited PI experiment with a fixed inverse and binned costs.
if (not gp_only and data['use_gp_correction'] and affine and not optimize_r
        and not data.get('ard_active', False) and not data.get('update_feedforward', False)
        and data.get('feedforward', True) and data.get('use_rate_aware_pi', False)
        and data.get('use_pi_average', False) and data.get('use_binned_cost', False)
        and calibration_data is not None and 'gp_noise_floor_history' in data
        and 'candidate_twin_scores' in data and 'trial_fans' in data
        and 'delay_history' in data and 'twin_read_gap_pmf' in data
        and len(trials) > int(data['n_initial'])):
    for folder in (str(HERE), str(HERE.parents[1])):
        if folder not in sys.path:
            sys.path.insert(0, folder)

    forecast_indices = np.arange(int(data['n_initial']), len(trials))
    episodes_per_trial = int(data['n_per_trial']) if data.get('pool_trial_lift', False) else 1
    predictions = predictions_before_trials(forecast_indices, episodes_per_trial)
    if predictions is None and episodes_per_trial > 1:
        # Older recordings used pool_trial_lift only on the bench. Check their saved GP fits too.
        predictions = predictions_before_trials(forecast_indices, 1)
    if predictions is None:
        print('Skipping Figure A because the replay differs from the saved GP fits.')
    else:
        twin_trend, twin_gp, predictive_std = predictions
        forecast_trials = trials[forecast_indices]
        measured_cost = data['measured_scores'][forecast_indices]
        fig, ax = plt.subplots(figsize=(12, 4.5), constrained_layout=True)
        ax.plot(forecast_trials, measured_cost, 'o-', color='#192e42', lw=1, ms=4.8, label='Measured')
        ax.plot(forecast_trials, twin_trend, '--', color='#105991', lw=1.5,
                label='Calibrated twin in joint fit' if use_affine_calibration else 'Twin without affine calibration')
        ax.plot(forecast_trials, twin_gp, 'o-', color='#b24a1f', lw=1.1, ms=5.5,
                mfc='white', mew=1.6, label='Twin + GP')
        half_width = 1.96 * predictive_std
        interval_label = ('95% predictive interval (past RMS noise)' if gp_heteroscedastic
                          else '95% predictive interval')
        ax.fill_between(forecast_trials, twin_gp - half_width, twin_gp + half_width,
                        color='#b24a1f', alpha=0.16, linewidth=0, label=interval_label)
        correction = twin_gp - twin_trend
        largest = np.argmax(np.abs(correction))
        ax.annotate(f'GP correction {correction[largest]:+.2f}',
                    xy=(forecast_trials[largest], twin_gp[largest]),
                    xytext=(12, -38), textcoords='offset points', color='#b24a1f',
                    arrowprops=dict(arrowstyle='->', color='#b24a1f'))
        ax.set_title('A    Predicted cost before each trial', loc='left', weight='bold')
        ax.set(xlabel='Trial', ylabel='Trial cost', xticks=forecast_trials)
        ax.margins(x=0.025, y=0.22)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(loc='lower right', ncol=3, frameon=False)
        save(fig, 'policy_predicted_cost_before_trial.png')

# %% Figure B - Final twin vs. measured cost
if not gp_only and 'twin_scores' in data and len(trials) >= 5:
    # Each final twin score uses the fan profile of the corresponding bench trial.
    twin_cost = data['twin_scores']
    plant_cost = data['measured_scores']
    highlight_trial = 5
    highlighted = trials == highlight_trial
    valid = np.isfinite(twin_cost) & np.isfinite(plant_cost)
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax.scatter(twin_cost[~highlighted], plant_cost[~highlighted], color='#105991', s=26, alpha=0.8)
    ax.scatter(twin_cost[highlighted], plant_cost[highlighted], color='#b24a1f', s=60, zorder=3)
    for mask, label, color, style in (
            (valid, 'All trials', '#465e70', '-'),
            (valid & ~highlighted, f'Excluding trial {highlight_trial}', '#007468', '--')):
        if mask.sum() < 2 or np.ptp(twin_cost[mask]) == 0:
            continue
        fit_line = np.polyfit(twin_cost[mask], plant_cost[mask], 1)
        correlation = np.corrcoef(twin_cost[mask], plant_cost[mask])[0, 1]
        span = np.array([twin_cost[valid].min(), twin_cost[valid].max()])
        ax.plot(span, np.polyval(fit_line, span), style, color=color,
                label=f'{label}   r = {correlation:.3f}')
    ax.annotate(f'Trial {highlight_trial}', xy=(twin_cost[highlight_trial - 1], plant_cost[highlight_trial - 1]),
                xytext=(-80, -12), textcoords='offset points', color='#b24a1f',
                arrowprops=dict(arrowstyle='->', color='#b24a1f'))
    ax.set_title('B    Final twin vs. measured cost', loc='left', weight='bold')
    ax.set(xlabel="Twin cost on each trial's fan profile", ylabel='Measured cost')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='upper left', frameon=False)
    save(fig, 'policy_final_twin_vs_measured_cost.png')

# %% Figure C - GP signal and noise during fitting
if (gp_only or data['use_gp_correction']) and 'gp_hyperparameter_history' in data:
    # Row i is the fit made before trial i+1. The final fit uses every completed trial.
    fits = np.vstack([data['gp_hyperparameter_history'], data['final_gp_hyperparameters']])
    available = np.flatnonzero(np.isfinite(fits[:, 0]) & np.isfinite(fits[:, 2]))
    if len(available):
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        noise_label = 'RMS trial noise' if gp_heteroscedastic else 'Fitted noise'
        ax.plot(available, fits[available, 2], '.-', color='#192e42', label=noise_label)
        if data.get('gp_noise_floor', False) and 'gp_noise_floor_history' in data:
            variances = data['trial_noise_vars']
            final_floor = (np.sqrt(data['gp_noise_floor_factor'] * np.nanmean(variances))
                           if np.isfinite(variances).any() else np.nan)
            floors = np.r_[data['gp_noise_floor_history'], final_floor]
            ax.plot(available, floors[available], '--', color='#465e70', label='Noise floor')
        ax.plot(available, fits[available, 0], 'o-', color='#b24a1f', ms=3.5, label='GP signal')
        ax.annotate(f'Final signal {fits[-1, 0]:.4f}', xy=(len(trials), fits[-1, 0]),
                    xytext=(-130, 45), textcoords='offset points', color='#b24a1f',
                    arrowprops=dict(arrowstyle='->', color='#b24a1f'))
        ax.set_title('C    GP signal and noise during fitting', loc='left', weight='bold')
        ax.set(xlabel='Number of trials available at fit', ylabel='Standard deviation in cost units')
        ax.locator_params(axis='x', integer=True)
        ax.grid(axis='y', alpha=0.3)
        ax.legend(loc='upper right', ncol=3, frameon=False)
        ax.margins(y=0.14)
        save(fig, 'policy_gp_signal_and_noise.png')

# %% Model-only cost map, on the same Kp-Ki slice as Figure 7
if not gp_only and 'plot_twin_scores' in data:
    # Raw final twin costs, before affine calibration and GP correction.
    twin_map_costs = data['plot_twin_scores']
    twin_grid = np.full((len(ki_grid), len(kp_grid)), np.nan)
    twin_grid[np.searchsorted(ki_grid, plot_gains[:, 1]),
              np.searchsorted(kp_grid, plot_gains[:, 0])] = twin_map_costs
    twin_best = plot_gains[np.nanargmin(twin_map_costs)]
    fig = gain_map(twin_grid, twin_best, f'Final twin only\n{slice_label}', 'Twin cost J',
                   minimum_label='Twin grid minimum', policy_label=f'Selected policy (trial {best_trial + 1})')
    save(fig, 'policy_twin_only_map.png')

# %% Show figures
print(f'Plots are saved to {output_dir}')
plt.show()