"""Reinforcement twinning alone, on the simulated bench.

One search with the plant, controller, noise, cost, twin fit and GP of bench_sim.py, which follow the bench script
reinforcement_twinning_exp2_claude_comparison.py. test_benchmark.py compares the methods over many seeds.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import bench_sim as sim

plt.close('all')
folder = Path(__file__).resolve().parent

# %% Settings
mode = 'rt'                    # 'rt', 'gp', 'fixed_twin', 'adaptive' or 'random'
run_seed = 0
sim.configure(
    n_trials=30,
    search_feedforward=False,  # False: search Kp and Ki (kappa = 1, zeta = 0). True: search kappa, zeta, Kp and Ki.
    ff_gust_preview=False,     # False: the feedforward does not know the gust.
    twin_pooled=True,          # True: the twin pools 3 episodes like the measured cost. False: current bench script.
    gp_log_cost=True,          # True: GP fitted on log(cost), as in test_benchmark.py. False: raw cost, as on the bench.
    pulse_weight=0.01, cost_bin=0.2)

# %% Search
log = sim.run_search(mode, run_seed, verbose=True)
policies, measured, recommended = log['policies'], log['measured'], log['recommended']
best_trial = int(recommended[-1])
true_costs = sim.true_cost(policies)
print(f'\nDeployed policy (trial {best_trial + 1}): kappa, zeta, Kp, Ki = {np.round(policies[best_trial], 3)}')
print(f'True cost on 30 unseen gusts: baseline {true_costs[0]:.2f}, deployed {true_costs[best_trial]:.2f}, '
      f'best tested {true_costs.min():.2f}')

# %% Baseline and deployed policy on one unseen gust, three repetitions each
gust = sim.test_gusts[0]
draws = sim.stack_draws([[run_seed, 30, r] for r in range(sim.n_per_trial)] * 2)
runs = sim.rollout(np.repeat(policies[[0, best_trial]], sim.n_per_trial, axis=0), np.tile(gust, (2 * sim.n_per_trial, 1)),
                   draws, slow=np.tile(sim.slow_lift([run_seed, 31]), (2 * sim.n_per_trial, 1)), full=True)

np.savez_compressed(folder / f'policy_search_{mode}.npz', mode=mode, run_seed=run_seed, policies=policies, measured=measured,
                    true_costs=true_costs, recommended=recommended, twin_history=log['twin_history'], gusts=log['gusts'],
                    own=log['own'], bank=log['bank'], gp=log['gp'], ei=log['ei'], noise_vars=log['noise_vars'],
                    time=sim.time, reference=sim.reference, validation_gust=gust, lift=runs['lift'], fresh=runs['fresh'],
                    true_lift=runs['true_lift_trace'], pitch=runs['wing_trace'], pi_ticks=sim.pi_ticks)

# %% Search progress
trials = np.arange(1, len(measured) + 1)
fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, constrained_layout=True)
axes[0].errorbar(trials, measured, np.sqrt(log['noise_vars']), fmt='o', markersize=4, label='Measured trial cost')
axes[0].plot(trials, true_costs, 'k_', markersize=10, label='True cost of the tested policy')
axes[0].step(trials, true_costs[recommended], where='post', color='C3', label='True cost of the deployed policy')
axes[0].axvline(sim.n_initial + 0.5, color='0.6', linestyle=':')
axes[0].set(ylabel='Cost (gf²)', ylim=(0, np.percentile(true_costs, 90) * 1.5), title=f'{sim.MODES[mode]}, seed {run_seed}')
axes[1].plot(trials, policies[:, 2], 'o-', markersize=4, label='Kp')
axes[1].plot(trials, policies[:, 3] / 10, 's-', markersize=4, label='Ki / 10')
axes[1].set(xlabel='Trial', ylabel='Tested gains')
for axis in axes:
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
fig.savefig(folder / 'policy_searchcontinuous.png', dpi=150)

# %% Lift on the unseen gust
fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)
slot_time = sim.time[sim.pi_ticks]
for row, (axis, name) in enumerate(zip(axes, ('Baseline', 'Deployed policy'))):
    index = slice(row * sim.n_per_trial, (row + 1) * sim.n_per_trial)
    readings = np.where(runs['fresh'][index], runs['lift'][index], np.nan)
    axis.plot(slot_time, readings.T, '.', color='0.7', markersize=2)
    axis.plot(sim.time, runs['true_lift_trace'][index].mean(axis=0), color=f'C{row}', label=f'{name}: mean lift without sensor noise')
    axis.plot(sim.time, sim.reference, 'k--', label='Reference')
    axis.set(ylabel='Lift (gf)', ylim=(-40, 90))
    axis.legend(fontsize=8, loc='upper left')
axes[2].step(sim.time, gust, where='post', color='C4', label='Fan command')
axes[2].plot(sim.time, runs['air_trace'][0], color='C4', alpha=0.5, label='Airflow at the wing')
axes[2].set(xlabel='Time (s)', ylabel='Duty (%)')
axes[2].legend(fontsize=8)
for axis in axes:
    axis.grid(alpha=0.3)
fig.savefig(folder / 'policy_lift.png', dpi=150)

# %% Twin: lift polar and predicted against true cost
if log['twin'] is not None:
    twin = log['twin']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    pitch = np.deg2rad(np.linspace(-6, 13, 60))
    for color, duty in zip(('C0', 'C1', 'C2'), (35., 42., 50.)):
        axes[0].plot(np.rad2deg(pitch), sim.plant_lift(pitch, np.full(60, duty)), color=color, label=f'Plant, {duty:.0f} %')
        axes[0].plot(np.rad2deg(pitch), sim.twin_lift(pitch, duty, sim.prior_coeffs), ':', color=color)
        axes[0].plot(np.rad2deg(pitch), sim.twin_lift(pitch, duty, twin.coefficients), '--', color=color)
    axes[0].set(xlabel='Pitch (deg)', ylabel='Lift (gf)', title='Polar: plant (solid), initial twin (dotted), final twin (dashed)')
    axes[0].legend(fontsize=8)
    first = sim.Twin(run_seed).costs(policies)
    for axis, cost, title in ((axes[1], first, 'Initial twin'), (axes[2], twin.costs(policies), 'Final twin')):
        axis.scatter(cost, true_costs, c=trials, cmap='viridis')
        axis.set(xlabel='Twin cost (gf²)', ylabel='True cost (gf²)', title=title)
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.savefig(folder / 'policy_twin.png', dpi=150)
plt.show()
