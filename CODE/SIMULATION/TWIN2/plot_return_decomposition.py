"""Show how the final twin trend and GP correction reconstruct plant returns."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


folder = Path(__file__).resolve().parent
example_episode = 6  # Episode to show in the step-by-step comparison.
with np.load(folder / 'policy_searchcontinuous.npz') as data:
    if data['gp_only']:
        sys.exit('Use the archive from a twin-guided run to plot the twin and GP contributions.')
    plant = -data['measured_scores']
    twin = -data['twin_scores']
    inputs = (data['selected_policies'] - data['policy_offset']) / data['policy_scale']
    # Older archives used the default 0.3 before saving the setting explicitly.
    length_scales = np.full(inputs.shape[1], float(data.get('initial_length_scale', 0.3)))
    ard_history = data.get('ard_length_history', [])
    if len(ard_history):
        control_columns = [0, 1, 7] if data['optimize_r'] else [0, 1]
        length_scales[control_columns] = ard_history[-1]

if len(plant) < 2:
    sys.exit('At least two plant episodes are needed for the leave-one-out comparison.')

trend = np.column_stack([np.ones(len(twin)), twin])


def decompose(train, query_inputs, query_twin):
    beta = np.linalg.lstsq(trend[train], plant[train], rcond=None)[0]
    residual = plant[train] - trend[train] @ beta
    scale = max(float(np.std(residual)), 1e-6)
    gp = GaussianProcessRegressor(kernel=Matern(length_scales, nu=2.5),
                                  alpha=1e-4, optimizer=None)
    gp.fit(inputs[train], residual / scale)
    return beta[0] + beta[1] * query_twin, scale * gp.predict(query_inputs)


indices = np.arange(len(plant))
# Refit both the affine trend and the GP with one return left out at a time.
# The archived twin predictions and ARD scales are held fixed.
loo_mean, loo_twin, loo_gp = np.zeros((3, len(plant)))
for i in indices:
    train = indices != i
    loo_mean[i] = plant[train].mean()
    model, delta = decompose(train, inputs[i:i + 1], twin[i:i + 1])
    loo_twin[i], loo_gp[i] = model[0], delta[0]

reconstructed = loo_twin + loo_gp
labels = ['Mean of other returns', 'Raw twin', 'Calibrated twin', 'Twin + GP']
predictions = np.array([loo_mean, twin, loo_twin, reconstructed])
rmse = np.sqrt(np.mean((predictions - plant)**2, axis=1))
for label, error in zip(labels, rmse):
    print(f'{label:22s} leave-one-out RMSE = {error:.3f}')

i = min(example_episode, len(plant)) - 1
example_returns = [twin[i], loo_twin[i], reconstructed[i], plant[i]]
fig, (ax_example, ax_error) = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
ax_example.axhline(plant[i], color='0.6', linestyle=':', linewidth=1)
ax_example.plot(np.arange(3), example_returns[:3], color='0.65', linewidth=1.3)
ax_example.scatter(np.arange(4), example_returns, color=['0.55', 'C0', 'C1', 'k'], zorder=3)
for j, value in enumerate(example_returns):
    ax_example.annotate(f'{value:.2f}', (j, value), xytext=(0, 7),
                        textcoords='offset points', ha='center')
ax_example.set_xticks(np.arange(4), ['Raw\ntwin', 'Calibrated\ntwin', 'Twin\n+ GP', 'Measured\nplant'])
ax_example.set(title=f'Held-out episode {i + 1} (GP adds {loo_gp[i]:+.2f})',
               ylabel=r'Return $\mathcal{R}=-J$', xlim=(-0.4, 3.4))
ax_example.margins(y=0.18)
ax_example.grid(axis='y', alpha=0.25)

bars = ax_error.barh(labels, rmse, color=['0.75', '0.55', 'C0', 'C1'])
ax_error.bar_label(bars, fmt='%.2f', padding=4)
ax_error.invert_yaxis()
ax_error.margins(x=0.18)
ax_error.set(title=f'All {len(plant)} held-out predictions', xlabel='Return RMSE (lower is better)')
ax_error.grid(axis='x', alpha=0.25)
ax_error.set_axisbelow(True)
fig.savefig(folder / 'policy_return_decomposition.png', dpi=160)

# %% Return components by training episode
episodes = indices + 1
fig_components, ax_components = plt.subplots(figsize=(9, 4.5), layout='constrained')
ax_components.plot(episodes, loo_twin, color='C0', label='Affine twin return')
ax_components.plot(episodes, loo_gp, color='C1', label='GP correction')
ax_components.plot(episodes, plant, 'k--', label='Measured plant return')
ax_components.set(title='Return components by training episode (leave-one-out)',
                  xlabel='Training episode', ylabel=r'Return $\mathcal{R}=-J$')
ax_components.grid(alpha=0.3)
ax_components.legend()
fig_components.savefig(folder / 'policy_return_components.png', dpi=160)
plt.show()
