"""Plot polar errors, coefficient histories, and calibration MSE for a saved run."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize


folder = Path(__file__).resolve().parent
benchmark_path = folder / "parametricStudyModel" / "benchmark.npz"
seed_index = None  # None uses the archive's plot seed.
n_points = 101
alpha_deg = np.linspace(-15., 15., n_points)
alpha_rad = np.deg2rad(alpha_deg)
duty = np.linspace(30., 50., n_points)

with np.load(benchmark_path) as benchmark:
    seed_index = int(benchmark["plot_seed"]) if seed_index is None else seed_index
    seed_id = int(benchmark["first_seed"]) + seed_index
    mode = list(benchmark["names"]).index("Reinforcement twinning")
    n_trials = int(benchmark["n_trials"])
    trials = np.rint(np.linspace(0, n_trials, 4)).astype(int)
    initial_coeffs = benchmark["trial_coeffs"][:, mode, :1]
    model_coeffs = benchmark["model_coeffs"][:, mode]
    # Row k in model_coeffs is the accepted model after trial k + 1.
    coefficient_histories = np.concatenate([initial_coeffs, model_coeffs], axis=1)
    coefficient_history = coefficient_histories[seed_index]
    snapshots = coefficient_history[trials]
    coefficient_conversion = benchmark["coefficient_conversion"]
    calibration_coeffs_deg = benchmark["true_coeffs_deg"]
    plant_tau = float(benchmark["plant_tau"])
    model_taus = benchmark["model_taus"][:, mode]
    initial_tau = np.full((len(model_taus), 1), float(benchmark["initial_tau"]))
    tau_histories = np.concatenate([initial_tau, model_taus], axis=1)

with np.load(folder / "polar.npz") as calibration:
    angles = calibration["angle_grid"]
    duties = calibration["duty_grid"]
    table = calibration["lift_table"]

# Match the simulated plant's interpolation along angle and then duty.
lift_at_angles = np.array([np.interp(alpha_rad, angles, row) for row in table])
lift_calibration = np.column_stack([np.interp(duty, duties, column)
                                   for column in lift_at_angles.T])
alpha, fan_duty = np.meshgrid(alpha_rad, duty)


def polar_error(coefficients):
    a0, a1, a2, a3 = coefficients
    lift_model = a0 + a1 * alpha + a2 * fan_duty + a3 * fan_duty * alpha
    return lift_model - lift_calibration


errors = [polar_error(coefficients) for coefficients in snapshots]
limit = max(np.max(np.abs(errors)), 1e-12)
norm = Normalize(-limit, limit)
fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.8), sharex=True, sharey=True, layout="constrained")
for ax, trial, error in zip(axes.flat, trials, errors):
    image = ax.pcolormesh(alpha_deg, duty, error, shading="nearest", cmap="RdBu_r", norm=norm)
    label = "Initial model (trial 0)" if trial == 0 else f"After trial {trial}"
    rmse = np.sqrt(np.mean(error**2))
    ax.set_title(f"{label} | Grid RMSE {rmse:.2f} gf")
    ax.set_xlim(-15., 15.)
    ax.set_ylim(30., 50.)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
    ax.set_yticks([30, 35, 40, 45, 50])

fig.supxlabel(r"Wing angle $\alpha$ (deg)")
fig.supylabel("Effective fan duty (%)")
fig.suptitle(f"Reinforcement twinning polar error, seed {seed_id}")
fig.colorbar(image, ax=axes, label=r"$L_{\mathrm{model}}-L_{\mathrm{calibration}}$ (gf)")
fig.savefig(benchmark_path.with_name(f"benchmark_50_polar_error_seed_{seed_id}.png"), dpi=200)

# Display the coefficients for the polar written with the angle in degrees.
coeffs_deg = coefficient_history / coefficient_conversion
trial_counts = np.arange(n_trials + 1)
units = ["gf", "gf/deg", "gf/%", "gf/(deg %)"]

fig_coeffs, axes_coeffs = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True, layout="constrained")
for j, ax in enumerate(axes_coeffs.flat):
    ax.step(trial_counts, coeffs_deg[:, j], where="post", color="C0", label="Twin fit from episodes")
    calibration_value = calibration_coeffs_deg[j]
    ax.axhline(calibration_value, color="0.25", linestyle="--", label="Fit to all calibration data")
    ax.annotate(f"{calibration_value:.8f}", (0.98, calibration_value),
                xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=9, color="0.25")
    ax.set_ylabel(fr"$a_{j}$ ({units[j]})")
    ax.set_xlim(0, n_trials)
    ax.margins(y=0.12)
    ax.grid(alpha=0.25)
axes_coeffs[0, 0].legend(loc="center right", fontsize=9)
fig_coeffs.supxlabel("Plant search trials completed")
fig_coeffs.suptitle(f"Lift polar coefficient evolution, seed {seed_id}")
fig_coeffs.savefig(benchmark_path.with_name(f"benchmark_50_polar_coefficients_seed_{seed_id}.png"), dpi=200)

# Compute each seed's MSE first, then estimate the standard error of the mean.
positive_alpha = alpha_deg > 0.
twinning_cost = np.array([
    [np.mean(polar_error(coefficients)[:, positive_alpha]**2/len(positive_alpha)) for coefficients in history]
    for history in coefficient_histories
])
def mean_and_half_width(values):
    mean = values.mean(axis=0)
    if len(values) == 1:
        return mean, np.zeros_like(mean)
    return mean, 1.96 * values.std(axis=0, ddof=1) / np.sqrt(len(values))

fontsize = 18
mean_cost, half_width = mean_and_half_width(twinning_cost)
lo, hi = mean_cost - half_width, mean_cost + half_width
fig_cost, ax_cost = plt.subplots(figsize=(8.5, 4.1), layout="constrained")
ax_params = ax_cost.twinx()
ax_cost.step(trial_counts, mean_cost, where="post", color="C0", linewidth=2.2)
ax_cost.fill_between(trial_counts, lo, hi, step="post", color="C0", alpha=0.2)
ax_cost.set_yscale("log")
if np.min(lo) <= 0.:
    ax_cost.set_yscale("symlog", linthresh=10.)
ax_cost.set_xlabel("Plant episodes",fontsize=fontsize)
ax_cost.set_ylabel(r"$J_p$ (gf$^2$)", color="C0",fontsize=fontsize)
ax_cost.tick_params(axis="y", labelcolor="C0")
ax_cost.set_xticks(np.unique(np.r_[np.arange(0, n_trials, 10), n_trials]))
ax_cost.set_xlim(0, n_trials * 1.07)
ax_cost.grid(True, alpha=0.3)

# Express all five parameters as ratios so they can share the right axis.
calibration_coeffs_rad = calibration_coeffs_deg * coefficient_conversion
polar_ratios = coefficient_histories / calibration_coeffs_rad
tau_ratio = tau_histories / plant_tau
parameter_ratios = np.concatenate([polar_ratios, tau_ratio[..., None]], axis=-1)
mean_params, param_half_width = mean_and_half_width(parameter_ratios)
param_lo, param_hi = mean_params - param_half_width, mean_params + param_half_width
parameter_labels = [r"$a_0$", r"$a_1$", r"$a_2$", r"$a_3$", r"$\tau$"]
ax_params.axhline(1., color="0.5", linewidth=0.8, linestyle=":")
for j, label in enumerate(parameter_labels):
    color = f"C{j + 1}"
    style = "--" if label == r"$\tau$" else "-."
    ax_params.step(trial_counts, mean_params[:, j], where="post", color=color, linestyle=style)
    ax_params.fill_between(trial_counts, param_lo[:, j], param_hi[:, j],
                           step="post", color=color, alpha=0.12, linewidth=0)
    ax_params.annotate(label, (n_trials, mean_params[-1, j]), xytext=(4, 0),
                       textcoords="offset points", color=color, va="center")
ax_params.set_ylabel(r"Ratio to reference ($a_j/a_{j,\mathrm{cal}}$, $\tau/\tau_{\mathrm{plant}}$)",fontsize=fontsize)

fig_cost.savefig(benchmark_path.with_name(f"{benchmark_path.stem}_polar_cost_CI95.pdf"), dpi=200)
plt.show()
