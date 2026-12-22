# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 17:18:04 2026

@author: poletti
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 12
})

folder = Path(r"C:\Users\poletti\OneDrive - vki.ac.be\Documents\ChatGPT\Gliding\CODE\SIMULATION\TWIN2\parametricStudyModel")
data = np.load(folder / "benchmark_tests.npz")
names = ['G.P.', 'G.P. with fixed model', 'G.P. with adaptive model']

for key, ylabel, filename in [
    ("mse", "Lift MSE (gf²)", "violin_lift_mse.pdf"),
    ("error_std", "Tracking-error std (gf)", "violin_tracking_error_std.pdf"),
]:
    # Pool all test scenarios and training runs, keeping methods separate.
    values = data[key].reshape(-1, len(names))

    fig, ax = plt.subplots(figsize=(9, 5))
    violins = ax.violinplot(values, showmeans=True, showextrema=False)

    for j, body in enumerate(violins["bodies"]):
        body.set_facecolor(f"C{j}")
        body.set_edgecolor("black")
        body.set_alpha(0.65)

    violins["cmeans"].set_color("black")
    ax.set_xticks(np.arange(1, len(names) + 1), labels=names)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(folder / filename, dpi=200)

data.close()
plt.show()

#%%
with np.load(folder / "benchmark_tests.npz") as data:
    time = data["time"]
    references = data["references"]
    fans = data["fan_commands"]
    histories = data["histories"]
    names = data["names"]
    test_names = data["test_names"]
    bootstrap_indices = data["bootstrap_indices"]

n_runs = histories.shape[1]
weights = np.array([
    np.bincount(indices, minlength=n_runs)
    for indices in bootstrap_indices
]) / n_runs

fig, axes = plt.subplots(
    5, 2, figsize=(14, 15), sharex=True, layout="constrained"
)

for case, ax in enumerate(axes.flat):

    for method, name in enumerate(names):
        lift = histories[case, :, method, :, 0]
        mean = lift.mean(axis=0)
        low, high = np.quantile(weights @ lift, [0.025, 0.975], axis=0)

        ax.plot(time, mean, color=f"C{method}", linewidth=1, label=name)
        ax.fill_between(
            time, low, high, color=f"C{method}", alpha=0.18
        )

    gust_ax = ax.twinx()
    gust_ax.plot(
        time, fans[case], ":", color="0.4",
        linewidth=1, label="Fan command"
    )
    gust_ax.set_ylim(fans.min() - 2, fans.max() + 2)
    gust_ax.set_ylabel("Duty (%)", color="0.4", fontsize=8)

    ax.set_title(f"{case + 1}. {test_names[case]}", fontsize=10)
    ax.set_ylabel("Lift (gf)")
    ax.grid(True, alpha=0.3)

    if case == 0:
        lines, labels = ax.get_legend_handles_labels()
        gust_lines, gust_labels = gust_ax.get_legend_handles_labels()
        ax.legend(
            lines + gust_lines, labels + gust_labels,
            fontsize=7, ncol=2
        )
    ax.plot(time, references[case], "k--", linewidth=1.5, label="Reference")

for ax in axes[-1]:
    ax.set_xlabel("Time (s)")

fig.suptitle(
    "Lift mean and pointwise 95% confidence intervals across runs\n"
    "Dotted grey = fan command"
)
fig.savefig(folder / "benchmark_test_profiles_CI95.pdf", dpi=200)
plt.show()


#%% Gain evolution

folder = Path(r"./")
with np.load(folder / "benchmark.npz") as data:
    tested = data["selected_gains"]
    best = data["incumbent_gains"]
    names = data["names"]
    bootstrap_indices = data["bootstrap_indices"]
names = ['G.P.','G.P. with static model','G.P. with adaptive model']

# Dimensions: run, method, training trial, gain (Kp or Ki).
mean = best.mean(axis=0)
bootstrap_means = best[bootstrap_indices].mean(axis=1)
low, high = np.quantile(bootstrap_means, [0.025, 0.975], axis=0)

n_runs = best.shape[0]
trials = np.arange(1, best.shape[2] + 1)

fig, axes = plt.subplots(
    2, len(names), figsize=(13, 6), sharex=True, sharey="row"
)

for method, name in enumerate(names):
    for row in range(2):
        ax = axes[row, method]

        ax.scatter(
            np.tile(trials, n_runs),
            tested[:, method, :, row].ravel(),
            color="0.6", alpha=0.35, s=12, label="Tested gains"
        )
        ax.step(
            trials, mean[method, :, row], where="post",
            color=f"C{method}", linewidth=2, label="Best-so-far mean"
        )
        ax.fill_between(
            trials, low[method, :, row], high[method, :, row],
            step="post", color=f"C{method}", alpha=0.18, label="95% CI"
        )

        ax.set_xticks(np.arange(0,55,5))
        ax.grid(True, alpha=0.3)

    axes[0, method].set_title(name)
    axes[0, method].legend(fontsize=8)
    axes[1, method].set_xlabel("Plant training trial")

axes[0, 0].set_ylabel(r"$K_p$ (deg)")
axes[1, 0].set_ylabel(r"$K_i$ (deg/s)")
fig.tight_layout()
fig.savefig(folder / "gain_evolution.pdf", dpi=200)
plt.show()


#%%

fig, ax = plt.subplots(5, 2, figsize=(14, 15), sharex=True, layout='constrained')
for case, axis in enumerate(ax.flat):
    axis.plot(time, test_references[case], 'k--', linewidth=1.5, label='Reference')
    for mode, name in enumerate(names):
        measured = test_histories[case, :, mode, :, 0]
        mean = measured.mean(axis=0)
        spread = measured.std(axis=0)
        axis.plot(time, mean, color=f'C{mode}', linewidth=1, label=name)
        axis.fill_between(time, mean - spread, mean + spread, color=f'C{mode}', alpha=0.1)
    gust_axis = axis.twinx()
    gust_axis.plot(time, test_fans[case], ':', color='0.4', linewidth=1, label='Fan command')
    gust_axis.set_ylim(duties[0] - 2., duties[-1] + 2.)
    gust_axis.set_ylabel('Duty (%)', color='0.4', fontsize=8)
    axis.set_title(f'{case + 1}. {test_names[case]}', fontsize=10)
    axis.set_ylabel('Lift (gf)')
    axis.grid(True, alpha=0.3)
    if case == 0:
        lines, labels = axis.get_legend_handles_labels()
        gust_lines, gust_labels = gust_axis.get_legend_handles_labels()
        axis.legend(lines + gust_lines, labels + gust_labels, fontsize=7, ncol=2)
for axis in ax[-1]:
    axis.set_xlabel('Time (s)')
fig.suptitle('Unseen scenarios: lift mean +/- SD across trained seeds; dotted grey = fan command')
fig.savefig(folder / 'benchmark_test_profiles.png', dpi=150)
plt.show()