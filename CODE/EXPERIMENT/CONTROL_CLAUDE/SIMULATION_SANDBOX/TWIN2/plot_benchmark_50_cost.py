"""Plot the training cost from the saved 50-trial benchmark."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 11})

folder = Path(__file__).resolve().parent / "parametricStudyModel"
with np.load(folder / "benchmark_50.npz") as data:
    names = data["names"]
    incumbent_costs = data["incumbent_costs"]
    bootstrap_indices = data["bootstrap_indices"]
    confidence = float(data["confidence"])


def band(axis, values, label):
    trials = np.arange(1, values.shape[-1] + 1)
    bootstrap_means = values[bootstrap_indices].mean(axis=1)
    lo, hi = np.quantile(bootstrap_means, [(1 - confidence) / 2, (1 + confidence) / 2], axis=0)
    line, = axis.plot(trials, values.mean(axis=0), label=label)
    axis.fill_between(trials, lo, hi, color=line.get_color(), alpha=0.15)


fig, ax = plt.subplots(figsize=(6, 3.6))
for mode, name in enumerate(names):
    band(ax, incumbent_costs[:, mode], name)

n_trials = incumbent_costs.shape[-1]
ax.set_xlabel("Plant episodes")
ax.set_ylabel(r"$-\mathcal{R}$")
ax.set_xticks([1, *range(10, n_trials, 10), n_trials])
ax.set_xlim(1, n_trials)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig(folder / "benchmark_50_cost.pdf", dpi=150)
plt.show()
