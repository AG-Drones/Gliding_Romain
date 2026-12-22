"""Benchmark on the simulated bench: reinforcement twinning against the other surrogates.

    rt          Reinforcement twinning   b0 + b1 T_k + GP, twin updated
    gp          Model-free GP            GP on the measured cost only
    fixed_twin  GP + fixed twin          b0 + b1 T_0 + GP, twin never updated
    adaptive    Adaptive twin only       lowest cost of the updated twin, no GP
    random      Random search            reference without any model

Plant, controller, noise, cost and search loop are in bench_sim.py and follow the bench script
reinforcement_twinning_exp2_claude_comparison.py. For a given seed every method gets the same initial policies,
candidate sets, gusts and sensor noise, so the methods are compared in pairs.
Score: true expected cost, on 30 gusts that no search sees, of the policy the method would deploy after each trial.
Run in Spyder with the settings below, or from a terminal with --four-parameters, --bench-twin, --raw-cost, --seeds, --workers.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t as student, wilcoxon
import bench_sim

# %% Settings
n_seeds, first_seed = 20, 0
n_workers = 2                  # Parallel processes. 1 runs in this process.
modes = ['rt', 'gp', 'fixed_twin', 'adaptive', 'random']
settings = dict(
    search_feedforward=False,  # False: search Kp and Ki (kappa = 1, zeta = 0). True: search kappa, zeta, Kp and Ki.
    twin_pooled=True,          # True: the twin pools 3 episodes like the measured cost. False: current bench script.
    gp_log_cost=True,          # True: GPs fitted on log(cost), needed for a fair model-free GP. False: raw cost, as on the bench.
    n_trials=30)
report_trials = (10, 30)       # Trials at which the methods are compared
folder = Path(__file__).resolve().parent


def run_seed(task):
    """All methods for one seed. Returns only what the statistics and figures need."""
    seed, modes_, settings_ = task
    bench_sim.configure(**settings_)
    result = {}
    for mode in modes_:
        log = bench_sim.run_search(mode, seed)
        costs = bench_sim.true_cost(log['policies'], chunk=15)
        history = log['twin_history'] if len(log['twin_history']) else np.full((len(costs), 6), np.nan)
        result[mode] = dict(policies=log['policies'], measured=log['measured'], true_costs=costs,
                            recommended=log['recommended'], twin=history, own=log['own'], bank=log['bank'],
                            noise_vars=log['noise_vars'], gp=log['gp'],
                            replay_rmse=[[u['trial'], u['old_rmse'], u['new_rmse'], u['accepted']] for u in log['updates']])
    return seed, result


def paired_tests(deployed):
    """RT against each method at the report trials: mean paired difference, 95 % CI and Holm-corrected Wilcoxon p."""
    rows = []
    for trial in report_trials:
        block = []
        for mode in modes:
            if mode == 'rt':
                continue
            difference = deployed['rt'][:, trial - 1] - deployed[mode][:, trial - 1]
            half = student.ppf(0.975, len(difference) - 1) * difference.std(ddof=1) / np.sqrt(len(difference))
            p = wilcoxon(difference).pvalue if np.any(difference) else 1.
            block.append([trial, mode, difference.mean(), half, int(np.sum(difference < 0)), p])
        order = np.argsort([row[-1] for row in block])
        corrected, running = np.empty(len(block)), 0.
        for rank, index in enumerate(order):
            running = max(running, min(1., (len(block) - rank) * block[index][-1]))
            corrected[index] = running
        rows += [row + [value] for row, value in zip(block, corrected)]
    return rows


def main():
    global n_seeds, n_workers
    if len(sys.argv) > 1:
        parser = ArgumentParser()
        parser.add_argument('--four-parameters', action='store_true')
        parser.add_argument('--bench-twin', action='store_true')
        parser.add_argument('--raw-cost', action='store_true')
        parser.add_argument('--seeds', type=int, default=n_seeds)
        parser.add_argument('--workers', type=int, default=n_workers)
        args = parser.parse_args()
        settings.update(search_feedforward=args.four_parameters, twin_pooled=not args.bench_twin,
                        gp_log_cost=not args.raw_cost)
        n_seeds, n_workers = args.seeds, args.workers
    bench_sim.configure(**settings)
    n_trials = settings['n_trials']
    tag = ('four_parameters' if settings['search_feedforward'] else 'two_gains') + ('' if settings['twin_pooled'] else '_bench_twin')
    tag += '' if settings['gp_log_cost'] else '_raw_cost'
    tasks = [(first_seed + s, modes, settings) for s in range(n_seeds)]
    if n_workers > 1:
        with ProcessPoolExecutor(n_workers) as pool:
            results = []
            for seed, result in pool.map(run_seed, tasks):
                results.append(result)
                print(f'Seed {seed} done', flush=True)
    else:
        results = [run_seed(task)[1] for task in tasks]
    best_policy, best_cost = bench_sim.best_known()
    stack = lambda key: {m: np.array([r[m][key] for r in results]) for m in modes}
    true_costs, recommended = stack('true_costs'), stack('recommended')
    deployed = {m: np.take_along_axis(true_costs[m], recommended[m], axis=1) for m in modes}
    tests = paired_tests(deployed)

    # %% Save
    arrays = {f'{key}_{m}': value for key in ('policies', 'measured', 'true_costs', 'recommended', 'twin', 'own', 'bank', 'noise_vars', 'gp')
              for m, value in stack(key).items()}
    arrays.update({f'replay_rmse_{m}': np.array([r[m]['replay_rmse'] for r in results], dtype=float) for m in modes})
    arrays.update({f'deployed_{m}': value for m, value in deployed.items()})
    np.savez_compressed(folder / f'benchmark_{tag}.npz', modes=modes, best_policy=best_policy, best_cost=best_cost,
                        seeds=np.arange(first_seed, first_seed + n_seeds), report_trials=report_trials,
                        **{k: v for k, v in settings.items()}, **arrays)
    with open(folder / f'benchmark_{tag}.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['method', 'seed', 'after_trials', 'kappa', 'zeta_deg', 'Kp', 'Ki', 'true_cost', 'excess_over_best_known'])
        for m in modes:
            for s in range(n_seeds):
                for trial in report_trials:
                    policy = arrays[f'policies_{m}'][s, recommended[m][s, trial - 1]]
                    cost = deployed[m][s, trial - 1]
                    writer.writerow([m, first_seed + s, trial, *np.round(policy, 4), round(cost, 3), round(cost - best_cost, 3)])

    # %% Report
    print(f'\n{tag}: best known policy {np.round(best_policy, 2)}, true cost {best_cost:.2f}')
    for m in modes:
        print(f'{bench_sim.MODES[m]:24s}' + '  '.join(
            f'after {t}: {deployed[m][:, t - 1].mean():6.2f} +- {deployed[m][:, t - 1].std(ddof=1):5.2f}' for t in report_trials))
    print('RT minus method (negative: RT better), 95 % CI, seeds won by RT, Holm-corrected Wilcoxon p')
    for trial, m, mean, half, wins, _, p in tests:
        print(f'  after {trial:2d}  {bench_sim.MODES[m]:22s} {mean:+6.2f} +- {half:4.2f}   {wins}/{n_seeds}   p = {p:.3f}')

    # %% Figures
    trials = np.arange(1, n_trials + 1)
    styles = dict(rt=('C0', '-'), gp=('C1', '--'), fixed_twin=('C2', '-.'), adaptive=('C3', ':'), random=('0.5', (0, (1, 3))))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for m in modes:
        mean = deployed[m].mean(axis=0)
        half = student.ppf(0.975, n_seeds - 1) * deployed[m].std(axis=0, ddof=1) / np.sqrt(n_seeds)
        color, line = styles[m]
        axes[0].plot(trials, mean, color=color, linestyle=line, label=bench_sim.MODES[m])
        axes[0].fill_between(trials, mean - half, mean + half, color=color, alpha=0.12)
        axes[1].plot(trials, np.median(deployed[m], axis=0), color=color, linestyle=line, label=bench_sim.MODES[m])
    for axis, title in zip(axes, ('Mean over seeds, 95 % CI', 'Median over seeds')):
        axis.axhline(best_cost, color='k', linewidth=0.8, label='Best known')
        axis.axvline(bench_sim.n_initial + 0.5, color='0.7', linewidth=0.8)
        axis.set(xlabel='Trials', ylabel='True cost of the deployed policy (gf²)', title=title,
                 xlim=(3, n_trials), ylim=(best_cost - 1, np.mean(deployed['random'][:, 5]) + 8))
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.savefig(folder / f'benchmark_{tag}_convergence.png', dpi=150)

    fig, axes = plt.subplots(1, len(modes), figsize=(3 * len(modes), 3.4), sharex=True, sharey=True, constrained_layout=True)
    for axis, m in zip(axes, modes):
        final = arrays[f'policies_{m}'][np.arange(n_seeds), recommended[m][:, -1]]
        image = axis.scatter(final[:, 2], final[:, 3], c=deployed[m][:, -1], cmap='viridis', edgecolor='k', linewidth=0.4,
                             vmin=best_cost, vmax=best_cost + 12)
        axis.plot(best_policy[2], best_policy[3], 'r*', markersize=11)
        axis.set(title=bench_sim.MODES[m], xlabel='Kp')
        axis.grid(alpha=0.3)
    axes[0].set_ylabel('Ki (deg/s)')
    fig.colorbar(image, ax=axes, label='True cost')
    fig.suptitle('Final policy of every seed (star: best known)')
    fig.savefig(folder / f'benchmark_{tag}_final_policies.png', dpi=150)


if __name__ == '__main__':
    main()
    plt.show()
