"""Post-process the results of reinforcement_twinning_exp2.py (display only, nothing is saved).

Usage:
    python postprocess_reinforcement_twinning_exp2.py [path/to/result.npz]

Without an argument the most recent file in ./output_data/ is used.
Only numpy and matplotlib are required (no hardware imports).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
output_dir = HERE / 'output_data'

# %% Load the data
if len(sys.argv) > 1:
    result_path = Path(sys.argv[1])
else:
    files = sorted(output_dir.glob('reinforcement_twinning_exp2_*.npz'))
    if not files:
        raise FileNotFoundError(f'No reinforcement_twinning_exp2_*.npz file in {output_dir}')
    result_path = files[-1]
print(f'Loading {result_path}')
data = np.load(result_path, allow_pickle=True)

time = data['time']
reference = data['reference']
episodes = np.asarray(data['episodes'])
best_trial = int(data['best_trial'])
best_section = str(data['best_section'])
objective_scores = np.asarray(data['objective_scores'], dtype=float)
selected_policies = np.asarray(data['selected_policies'])
selected_r = np.atleast_1d(data['selected_r'])
gp_only = bool(data['gp_only'])
use_gp_correction = bool(data['use_gp_correction'])
tau_trials = np.asarray(data['tau_trials'], dtype=float)
tau_history = np.asarray(data['tau_history'], dtype=float)

# history columns: 0 lift_gf, 1 wing_rad, 2 wing_rad_s, 3 motor_rad, 4 target_rad,
#                  5 pulses, 6 fan_command_pct, 7 estimated_fan_pct
baseline, best = episodes[0], episodes[best_trial]
baseline_validation = np.asarray(data['baseline_validation'])
best_validation = np.asarray(data['best_validation'])

n_trials = len(objective_scores)
trials = np.arange(1, n_trials + 1)
best_policy = np.asarray(data['best_policy'])
best_gains = best_policy[:2]
best_r = float(selected_r[best_trial])
twin_updated = len(tau_trials) > 1

# Optional extras that exp2 does not save by default (the simulation scripts have them):
#  - the true plant fan time constant (dashed 'Plant value' line): set PLANT_TAU, or save 'plant_tau'
#  - a validation run with Kp = Ki = 0: save it as 'zero_pi_validation' (same columns as the episodes)
PLANT_TAU = None
plant_tau = float(data['plant_tau']) if 'plant_tau' in data.files else PLANT_TAU
zero_pi_validation = np.asarray(data['zero_pi_validation']) if 'zero_pi_validation' in data.files else None


def t_of(history):
    """Time vector matching a history array."""
    return time[:len(history)]


# %% Best recorded training episode
fig, ax = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
ax[0].plot(t_of(best), best[:, 0], label='Measured lift')
ax[0].plot(t_of(best), reference[:len(best)], 'k--', label='Reference')
ax[0].legend()
ax[1].plot(t_of(best), np.rad2deg(best[:, 1]), label='Actual pitch')
ax[1].step(t_of(best), np.rad2deg(best[:, 4]), where='post', linestyle='--', label='Commanded pitch')
ax[1].legend()
ax[2].plot(t_of(best), best[:, 5])
ax[3].plot(t_of(best), best[:, 6], label='Fan command')
ax[3].plot(t_of(best), best[:, 7], label='Estimated effective fan')
ax[3].legend()
ax[0].set_ylabel('Lift (g)')
ax[1].set_ylabel('Pitch (deg)')
ax[2].set_ylabel('Motor pulses')
ax[3].set_ylabel('Duty (%)')
ax[3].set_xlabel('Time (s)')
ax[0].set_title(f'Best episode: trial {best_trial + 1} ({best_section}), {result_path.name}')
for axis in ax:
    axis.grid(True, alpha=0.3)
fig.tight_layout()

# %% Search summary and comparison with the baseline
fig, ax = plt.subplots(4, 1, figsize=(9, 10))
if gp_only:
    mode_name = 'GP only'
elif not use_gp_correction:
    mode_name = 'Adaptive twin only' if twin_updated else 'Fixed twin only'
else:
    mode_name = 'Reinforcement twinning' if twin_updated else 'GP + fixed model'

ax[0].plot(trials, objective_scores, 'o', label='Tested policy')
ax[0].plot(trials, np.minimum.accumulate(objective_scores), label='Best so far')
ax[0].set_xlabel('Plant trial')
ax[0].set_ylabel('Search objective')
ax[0].set_title(f'{mode_name}, best Kp={best_gains[0]:.3f}, Ki={best_gains[1]:.3f}, R={best_r:.4g}')

if gp_only:
    # Lift RMSE of every tested episode (the saved history holds the measured lift).
    tracking_rmse = [np.sqrt(np.mean((ep[:, 0] - reference[:len(ep)]) ** 2)) for ep in episodes]
    ax[1].plot(trials, tracking_rmse, label='Tested policy')
    ax[1].set_ylabel('Lift RMSE (gf)')
else:
    ax[1].step(np.append(tau_trials, n_trials), np.append(tau_history, tau_history[-1]),
               where='post', label='Twin estimate')
    if plant_tau is not None:
        ax[1].axhline(plant_tau, color='k', linestyle='--', label='Plant value')
    ax[1].set_ylabel('Fan time constant (s)')
ax[1].set_xlabel('Plant trial')

for axis, old, new, title in [(ax[2], baseline, best, 'Training fan profile'),
                              (ax[3], baseline_validation, best_validation, 'Validation fan profile')]:
    axis.plot(t_of(old), old[:, 0], label='Initial baseline policy')
    axis.plot(t_of(new), new[:, 0], label=f'Selected policy ({best_section})')
    if axis is ax[3] and zero_pi_validation is not None:
        axis.plot(t_of(zero_pi_validation), zero_pi_validation[:, 0], ':', color='C2', linewidth=1.2,
                  label='Zero PI with selected model and R')
    axis.plot(time, reference, 'k--', label='Reference')
    axis.set_ylabel('Lift (gf)')
    axis.set_xlabel('Time (s)')
    axis.set_title(title)
for axis in ax:
    axis.grid(True, alpha=0.3)
    axis.legend()
fig.tight_layout()

plt.show()
