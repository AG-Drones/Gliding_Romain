"""Print twin_read_gap_pmf from a saved bench run: how many PI slots pass between two fresh lift readings.

Usage: python estimate_read_gaps.py [path/to/run.npz]
Paste the printed array into twin_read_gap_pmf in reinforcement_twinning_exp2_claude.py.
Re-measure when pi_fac, times_per_sample or the load-cell read time change.
"""
import sys
from pathlib import Path

import numpy as np

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'data' / '1.npz'
run = np.load(path, allow_pickle=True)
ticks = run['episode_lift_ticks']
dt, base_pi_dt = float(run['dt']), float(run['base_pi_dt'])
pi_multiplier = int(run['pi_fac']) if bool(run['use_pi_average']) else 1
k = np.arange(ticks.shape[1])
pi_slots = k * pi_multiplier // round(base_pi_dt / dt)

gaps = np.concatenate([np.diff(pi_slots[np.flatnonzero(episode == k)]) for episode in ticks])
pmf = np.bincount(gaps, minlength=1)[1:] / len(gaps)
print(f'{path.name}: {len(ticks)} episodes, {pi_slots[-1] + 1} PI slots each, fresh fraction {1 / gaps.mean():.3f}')
print('twin_read_gap_pmf = np.array([' + ', '.join(f'{p:.4f}' for p in pmf) + '])')
