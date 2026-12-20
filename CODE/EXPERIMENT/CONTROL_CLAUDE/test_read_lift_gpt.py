# %% Load the five MPC runs (no hardware imports)
from collections import deque
from pathlib import Path
import ast
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
if (HERE / 'CODE' / 'EXPERIMENT' / 'CONTROL').is_dir():
    HERE = HERE / 'CODE' / 'EXPERIMENT' / 'CONTROL'
sys.path.insert(0, str(HERE.parent))
from TOOLBOX.UTILS.utils import loadPolarData, rawToForce

times_per_sample = 5
folder = (Path(r'C:\Users\poletti\VKI_VARIABLE_PITCH_AIRFOIL_main\VKI_VARIABLE_PITCH_AIRFOIL')
          / 'MPC' / 'CL_data' / 'constant_alpha' / 'gpt_ref'
          / 'original_stepminmax-2020_th1.5_nMPC60_tol0.001_wa0_wU0_tau1.6')
suffix = '_n5_MPC_fan_short_valley_then_ascent.npy'
X = np.load(folder / ('X' + suffix))  # 8 cells x 2135 readings, before any filtering
pitch_runs = np.load(folder / ('a' + suffix), allow_pickle=True)
motor_runs = np.load(folder / ('amot' + suffix), allow_pickle=True)
command_runs = np.load(folder / ('u' + suffix), allow_pickle=True)

# Lift was acquired BEFORE each command. The saved angles are AFTER the command.
# Undo the first command to recover the initial angle of each independent run.
pitch_deg = []
for pitch, motor, commands in zip(pitch_runs, motor_runs, command_runs):
    initial = motor[0] - commands[0][0] * (360. / 1600.)
    pitch_deg.append(np.r_[initial, pitch[:-1]])
pitch_deg = np.concatenate(pitch_deg).astype(float)
assert X.shape == (8, len(pitch_deg) * times_per_sample)
batches = X.reshape(8, -1, times_per_sample)
run_ends = np.cumsum([len(run) for run in pitch_runs])[:-1] * times_per_sample


# %% Reproduce the calibration used to record this MPC experiment
basis_type = 'lc_reduced'
calibration = HERE.parent / 'CALIBRATION' / 'data'
weights = calibration / 'weight_output' / 'CALIBRATION_37' / basis_type
polar_dir = calibration / 'polar' / 'polar_37'
ridge_model = joblib.load(weights / 'ridge_model.joblib')
scaler = joblib.load(weights / 'x_scaler.joblib')
ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}
pitch_list, _, force_polars, lift_no_flow, _ = loadPolarData(
    [0, 30, 35, 40, 45, 50], 2, ridge_dict, removeOulier=True, folder_polar=str(polar_dir) + '/')
table = np.array([
    np.interp(pitch_list[0], pitch, forces[0] - lift_no_flow(pitch))
    for pitch, forces in zip(pitch_list, force_polars)
])
lift_limit_gpt = 2. * np.max(np.abs(table))

# Importing the entire experiment would open the serial ports and start the rig.
# Load just the two filters with the calibration above.
experiment = HERE / 'reinforcement_twinning_exp2.py'
tree = ast.parse(experiment.read_text(encoding='utf-8-sig'))
filters = [node for node in tree.body if isinstance(node, ast.FunctionDef)
           and node.name in ('read_lift', 'read_lift_gpt')]
exec(compile(ast.Module(body=filters, type_ignores=[]), str(experiment), 'exec'))


# %% Replay both filters on the same raw batches, in acquisition order
# Match the experiment's ten-reading history, carried across runs.
load_history = deque(maxlen=10)
outlier_threshold = np.full(X.shape[0], 1.8)
outlier_threshold[3] = 50.
X_original = np.empty_like(batches)
lift_original = np.empty(len(pitch_deg))
lift_gpt = np.empty(len(pitch_deg))
for k, angle in enumerate(np.deg2rad(pitch_deg)):
    batch = batches[:, k, :]
    lift_original[k] = read_lift(batch, angle)
    # read_lift appends the corrected rows to its history before calibration.
    X_original[:, k, :] = np.asarray(load_history)[-times_per_sample:].T
    result = read_lift_gpt(batch, angle)
    lift_gpt[k] = np.nan if result is None else result
X_original = X_original.reshape(X.shape)

# Show the GPT per-cell rule for all eight traces. Only cells 1-4 enter lift.
center = np.median(batches, axis=2, keepdims=True)
deviation = np.abs(batches - center)
mad = np.median(deviation, axis=2, keepdims=True)
X_filtered = np.where(deviation > 3.5 * 1.4826 * mad, center, batches).reshape(X.shape)


def reconstruct_lift(cells):
    forces = rawToForce(cells, ridge_model, basis_type=basis_type, scaler=scaler)
    return forces[0].reshape(-1, times_per_sample) - lift_no_flow(pitch_deg)[:, None]


lift_raw = reconstruct_lift(X)
lift_original_samples = reconstruct_lift(X_original)
np.testing.assert_allclose(lift_original, np.median(lift_original_samples, axis=1), atol=1e-8)
lift_filtered = reconstruct_lift(X_filtered)
plausible = np.isfinite(lift_filtered) & (np.abs(lift_filtered) <= lift_limit_gpt)
keep = plausible.sum(axis=1) > times_per_sample // 2
expected = np.full(len(pitch_deg), np.nan)
expected[keep] = np.nanmedian(np.where(plausible[keep], lift_filtered[keep], np.nan), axis=1)
np.testing.assert_allclose(lift_gpt, expected, atol=1e-8, equal_nan=True)
print(f'{len(lift_gpt)} batches checked, {np.isnan(lift_gpt).sum()} rejected by read_lift_gpt')
print('Replaced readings per cell by read_lift    ', np.sum(X != X_original, axis=1))
print('Replaced readings per cell by read_lift_gpt', np.sum(X != X_filtered, axis=1))


def compare_filters(ax, x, raw, original, gpt, raw_label):
    # Mark the original filter where the two traces would be hard to distinguish.
    different = np.flatnonzero(~np.isclose(original, gpt, rtol=0., atol=1e-8))
    ax.plot(x, raw, color='tab:orange', lw=1.1, label=raw_label)
    ax.plot(x, original, color='seagreen', lw=1.1, label='read_lift',
            marker='o', ms=4, mfc='none', markevery=different)
    ax.plot(x, gpt, color='tab:blue', lw=0.9, label='read_lift_gpt')


# %% Figure 1 - all eight load cells, five readings per acquisition
sample = np.arange(1, X.shape[1] + 1)
fig, axes = plt.subplots(4, 2, sharex=True, figsize=(15, 10), constrained_layout=True)
for i, ax in enumerate(axes.flat):
    compare_filters(ax, sample, X[i], X_original[i], X_filtered[i], 'Raw')
    n_original = np.count_nonzero(X[i] != X_original[i])
    n_gpt = np.count_nonzero(X[i] != X_filtered[i])
    ax.set_title(f'Load cell {i + 1} (read_lift replaced {n_original}, read_lift_gpt replaced {n_gpt})')
    for end in run_ends:
        ax.axvline(end + 0.5, color='0.45', ls='--', lw=0.8)
    ax.grid(alpha=0.25)
    ax.margins(x=0.01)
axes[0, 0].legend(ncol=3, loc='upper left', fontsize=9)
fig.suptitle('Raw and filtered load-cell readings across five MPC runs')
fig.supxlabel('Reading number     |     Dashed lines separate runs. Green circles mark differences between filters.')
fig.supylabel('Load-cell output (counts)')


# %% Figure 2 - individual lift readings and the value returned to the controller
fig, (ax_raw, ax_batch) = plt.subplots(2, 1, sharex=True, figsize=(14, 8), constrained_layout=True)
compare_filters(ax_raw, sample, lift_raw.ravel(), lift_original_samples.ravel(),
                lift_filtered.ravel(), 'Raw lift')
# Keep the large spikes visible while preserving a linear scale near normal lift.
ax_raw.set_yscale('symlog', linthresh=125, linscale=2)
ax_raw.set_title('Reconstructed lift per reading (linear within ±125 gf)')
batch_end = sample[times_per_sample - 1::times_per_sample]
compare_filters(ax_batch, batch_end, np.median(lift_raw, axis=1), lift_original,
                lift_gpt, 'Raw batch median')
ax_batch.set_title(f'Lift per batch of {times_per_sample} readings')
ax_batch.set_xlabel('Reading number     |     Dashed lines separate runs. Green circles mark differences between filters.')
for ax in (ax_raw, ax_batch):
    for end in run_ends:
        ax.axvline(end + 0.5, color='0.45', ls='--', lw=0.8)
    ax.set_ylabel('Lift (gf)')
    ax.margins(x=0.01)
    ax.grid(alpha=0.25)
    ax.legend(ncol=3)
plt.show()
