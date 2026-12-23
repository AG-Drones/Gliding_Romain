# %% Choose the bench recording
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from compute_ensemble_rewards import compute_ensemble_rewards, latest_recording

recording = latest_recording()  # Or set recording = HERE / 'data' / 'repeat_policy_exp_YYYYMMDD_HHMMSS.npz'
show_sizes = [1, 2, 3, 5, 10, 15]
result = compute_ensemble_rewards(recording)
sizes = result['sizes']
t = result['window_time']
width = result['cost_bin']
reward = result['instantaneous_reward']
selected = np.unique([n for n in show_sizes if n in sizes] + [int(sizes[-1])])
colors = plt.cm.viridis(np.linspace(0.08, 0.88, len(selected)))
output_dir = recording.with_name(recording.stem + '_plots')
output_dir.mkdir(exist_ok=True)
print(f'Using {recording.name}')

# %% Each row is the instantaneous reward computed from the first N episodes
fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
mesh = ax.pcolormesh(t, sizes, reward, shading='nearest', cmap='viridis')
ax.set(xlabel='Elapsed time (s)', ylabel='Episodes pooled (N)', yticks=sizes,
       xlim=(0, t[-1] + width / 2))
fig.colorbar(mesh, ax=ax, label=f'Reward per {width:g} s window')
fig.savefig(output_dir / 'reward_all_ensemble_sizes.png', dpi=150)

# %% Overlay the lift and instantaneous reward for selected ensemble sizes
fig, (ax_lift, ax_reward) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
for n, color in zip(selected, colors):
    label = f'N = {n}'
    ax_lift.plot(t, result['mean_lift'][n - 1], color=color, label=label)
    ax_reward.plot(t, reward[n - 1], color=color, label=label)
ax_lift.plot(t, result['mean_reference'][-1], 'k--', label='Mean reference')
ax_lift.set_ylabel('Mean lift (gf)')
ax_lift.legend(ncol=4, fontsize=9)
ax_reward.set(xlabel='Elapsed time (s)', ylabel=f'Reward per {width:g} s window',
              xlim=(0, t[-1] + width / 2))
for ax in (ax_lift, ax_reward):
    ax.grid(True, alpha=0.25)
fig.savefig(output_dir / 'lift_and_instantaneous_reward.png', dpi=150)

# %% Pooled return versus averaging the individual episode returns
fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
for method, style, label in [('pooled', 'o-', 'Pool lift errors before squaring')]: #('average', 's--', 'Average individual returns')
    mean, std = result[method + '_mean'], result[method + '_std']
    line, = ax.plot(sizes, mean, style, label=label)
    ax.fill_between(sizes, mean - std, mean + std, color=line.get_color(), alpha=0.2)
ax.set(xlabel='Episodes pooled (N)', ylabel='Return (−J)', xticks=sizes)
ax.grid(True, alpha=0.25)
ax.legend(title="Mean ± 1 standard deviation across combinations")
fig.savefig(output_dir / 'return_vs_ensemble_size.png', dpi=150)
print(f'Plots saved to {output_dir}')
plt.show()
