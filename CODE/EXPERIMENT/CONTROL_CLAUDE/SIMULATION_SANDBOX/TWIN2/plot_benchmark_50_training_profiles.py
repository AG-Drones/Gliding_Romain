"""Plot the lift reference and fan command used in the saved training run."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 11})

folder = Path(__file__).resolve().parent / "parametricStudyModel"
with np.load(folder / "benchmark_50.npz") as data:
    time = data["time"]
    reference = data["reference"]
    fan = data["fan"]

fig, ax_lift = plt.subplots(figsize=(7, 3.5), layout="constrained")
ax_fan = ax_lift.twinx()

lift_line, = ax_lift.plot(time, reference, color="C0", label=r"Reference lift $L_{\mathrm{r}}$")
fan_line, = ax_fan.step(time, fan, where="post", color="C1", label=r"Fan command $d_f$")
nominal_line = ax_fan.axhline(fan[0], color="0.35", linestyle="--",
                             label=rf"Nominal duty ({fan[0]:g}\%)")

ax_lift.set_xlabel(r"Time $t$ (s)")
ax_lift.set_ylabel(r"Reference lift $L_{\mathrm{ref}}$ (gf)", color="C0")
ax_fan.set_ylabel(r"Fan duty (\%)", color="C1")
ax_lift.tick_params(axis="y", labelcolor="C0")
ax_fan.tick_params(axis="y", labelcolor="C1")
ax_lift.set_xlim(time[0], time[-1])
ax_fan.set_ylim(25, 55)
ax_lift.grid(True, alpha=0.3)
ax_lift.legend(handles=[lift_line, fan_line, nominal_line], loc="lower center",
               bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=9, frameon=False)

fig.savefig(folder / "benchmark_50_training_profiles.pdf")
plt.show()
