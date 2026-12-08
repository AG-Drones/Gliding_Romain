"""Plot lift traces from a saved inverse-polar step experiment."""
import sys
from argparse import ArgumentParser
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parents[2]
sys.path.insert(0, str(EXPERIMENT_DIR / 'TOOLBOX'))

from UTILS.utils import loadPolarData, rawToForce


# Match these settings to the acquisition used to record the data.
CAL_NUM = 1
BASIS_TYPE = 'lc_reduced'
SAMPLES_PER_BATCH = 5
POLAR_REPETITIONS = 2
STEP_END_TIMES = (4., 8., 12.)
REFERENCE_LIFT = (20., 40., 20.)
RESULTS_DIR = HERE / 'stepResponse_dynamic'


def companion_files(time_file):
    suffix = time_file.name[2:]
    return time_file.with_name('X_' + suffix), time_file.with_name('angle_' + suffix)


parser = ArgumentParser(description=__doc__)
parser.add_argument(
    'time_file', type=Path, nargs='?',
    help='Saved t_*.npy file. Defaults to the newest complete recording beside the script.',
)
time_file = parser.parse_args().time_file
if time_file is None:
    time_file = max(
        (path for path in RESULTS_DIR.glob('t_*.npy')
         if all(companion.is_file() for companion in companion_files(path))),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        default=None,
    )
    if time_file is None:
        parser.error(f'No complete recording found in {RESULTS_DIR}. Pass a saved t_*.npy file.')

if not time_file.name.startswith('t_') or time_file.suffix != '.npy':
    parser.error('Pass the t_*.npy file for the recording.')
raw_file, angle_file = companion_files(time_file)
for data_file in (time_file, raw_file, angle_file):
    if not data_file.is_file():
        parser.error(f'Missing recording file {data_file}')

# The experiment writes object arrays so repetitions can have different lengths.
times_by_run = np.load(time_file, allow_pickle=True)
raw_by_run = np.load(raw_file, allow_pickle=True)
angles_by_run = np.load(angle_file, allow_pickle=True)
if len(times_by_run) != len(raw_by_run) or len(times_by_run) != len(angles_by_run):
    parser.error('The time, load-cell and angle files contain different numbers of runs.')

calibration_data = EXPERIMENT_DIR / 'CALIBRATION' / 'data'
weight_dir = calibration_data / 'weight_output' / f'CALIBRATION_{CAL_NUM}' / BASIS_TYPE
polar_dir = calibration_data / 'polar' / f'polar_{CAL_NUM}'
ridge_model = joblib.load(weight_dir / 'ridge_model.joblib')
scaler = joblib.load(weight_dir / 'x_scaler.joblib')
ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': BASIS_TYPE}
_, _, _, lift_no_flow, _ = loadPolarData(
    [0], POLAR_REPETITIONS, ridge_dict,
    removeOulier=True, folder_polar=str(polar_dir) + '/',
)

fig, ax = plt.subplots(num='Force vs time', figsize=(9, 5), constrained_layout=True)
for run, (times, angles, raw) in enumerate(zip(times_by_run, angles_by_run, raw_by_run), start=1):
    # Skip the padding row and pair each load-cell batch with its encoder measurement.
    n_batches = min(len(times), len(angles), (len(raw) - 1) // SAMPLES_PER_BATCH)
    if n_batches <= 0:
        continue

    n_raw = n_batches * SAMPLES_PER_BATCH
    batches = np.asarray(raw[1:1 + n_raw], dtype=float).reshape(n_batches, SAMPLES_PER_BATCH, -1)
    forces = rawToForce(batches.mean(axis=1).T, ridge_model, scaler=scaler, basis_type=BASIS_TYPE)
    pitch = np.asarray(angles[:n_batches], dtype=float)
    lift = forces[0] - lift_no_flow(pitch)
    ax.plot(np.asarray(times[:n_batches], dtype=float), lift, label=f'run {run}')

if not ax.lines:
    parser.error('The recording has no complete load-cell batches to plot.')
ax.hlines(REFERENCE_LIFT, [0., *STEP_END_TIMES[:-1]], STEP_END_TIMES,
          colors='black', linestyles='--', label='Reference')
ax.set(xlabel='t (s)', ylabel='L (g)')
ax.grid(True)
ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), ncol=2 if len(ax.lines) > 10 else 1)
plt.show()
