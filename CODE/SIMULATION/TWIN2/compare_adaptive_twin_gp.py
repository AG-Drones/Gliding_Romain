"""Compare adaptive-twin search with and without the plant GP correction."""
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np


seeds = (0, 1, 2)
n_trials = None  # Use the budget in test_policy_searchcontinuous.py.
names = ['Adaptive twin only', 'Adaptive twin + GP']
folder = Path(__file__).resolve().parent
search_script = folder / 'test_policy_searchcontinuous.py'
output_folder = folder / 'twin_gp_comparison'
output_folder.mkdir(exist_ok=True)

runs = []
with TemporaryDirectory(dir=output_folder) as temporary_folder:
    for seed in seeds:
        pair = []
        for mode, name in enumerate(names):
            print(f'Seed {seed}  {name}', flush=True)
            summary = Path(temporary_folder) / f'{seed}_{mode}.npz'
            command = [sys.executable, '-B', str(search_script), '--comparison-output', str(summary),
                       '--seed', str(seed)]
            if n_trials is not None:
                command.extend(['--trials', str(n_trials)])
            if mode == 0:
                command.append('--twin-only')
            subprocess.run(command, check=True, env=dict(os.environ, MPLBACKEND='Agg'))
            with np.load(summary) as data:
                pair.append(dict(data))
        np.testing.assert_array_equal(pair[0]['initial_controls'], pair[1]['initial_controls'])
        runs.append(pair)

checkpoints = runs[0][0]['checkpoints']
training_return = np.array([[run['training_return'] for run in pair] for pair in runs])
validation_return = np.array([[run['validation_return'] for run in pair] for pair in runs])
validation_lift_rmse = np.array([[run['validation_lift_rmse'] for run in pair] for pair in runs])
best_gains = np.array([[run['best_gains'] for run in pair] for pair in runs])
best_r = np.array([[run['best_r'] for run in pair] for pair in runs])
for seed, returns in zip(seeds, validation_return[:, :, -1]):
    print(f'Seed {seed}: validation return {returns[0]:.3f} (twin) vs {returns[1]:.3f} (twin + GP)')
paired_gain = validation_return[:, 1, -1] - validation_return[:, 0, -1]
print(f'Mean paired validation return difference (GP minus twin): {paired_gain.mean():+.3f}')

np.savez_compressed(output_folder / 'benchmark.npz', names=names, seeds=seeds, checkpoints=checkpoints,
                    training_return=training_return, validation_return=validation_return,
                    validation_lift_rmse=validation_lift_rmse, best_gains=best_gains, best_r=best_r)

fig, (ax_train, ax_validation) = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
trials = np.arange(1, training_return.shape[-1] + 1)
for mode, name in enumerate(names):
    color = f'C{mode}'
    ax_train.step(trials, training_return[:, mode].mean(axis=0), where='post', color=color, label=name)
    ax_validation.plot(checkpoints, validation_return[:, mode].mean(axis=0), 'o-', color=color, label=name)
ax_train.set_title('Selected policy on training profile')
ax_validation.set_title('Selected policy on validation profile')
for ax in (ax_train, ax_validation):
    ax.set(xlabel='Plant search episodes', ylabel=r'Episode return $\mathcal{R}=-J$')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
fig.savefig(output_folder / 'adaptive_twin_gp_comparison.png', dpi=160)
plt.show()
