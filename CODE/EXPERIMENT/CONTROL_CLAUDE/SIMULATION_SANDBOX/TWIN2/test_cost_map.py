"""Plot a plant cost map and three final benchmark cost surrogates."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from scipy.linalg import solve_discrete_are
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from controller import LiftPI, wing_model


folder = Path(__file__).resolve().parent
benchmark_path = folder / "parametricStudyModel" / "benchmark.npz"
seed_index = 0
n_kp, n_ki = 21, 21
plant_panel = "benchmark"  # Set to "original" to reproduce the old noiseless plant map.
plant_controller_mode = 0  # Benchmark plant reference: 0 = GP only, 1 = fixed model, 2 = RT.
n_noise_repeats = 10
kp_grid = np.linspace(0., 2., n_kp)
ki_grid = np.linspace(0., 10., n_ki)
gain_pairs = np.array([(kp, ki) for kp in kp_grid for ki in ki_grid])

with np.load(folder / "polar.npz") as polar:
    duties, angles, lift_table = (polar[key] for key in ("duty_grid", "angle_grid", "lift_table"))


def fan_response(fan, dt, tau):
    tau = np.asarray(tau)
    duty = np.full((len(fan), *tau.shape), fan[0])
    for k in range(len(fan) - 1):
        duty[k + 1] = duty[k] + dt * (fan[k] - duty[k]) / tau
    return duty


def polar_at_duty(duty):
    return np.column_stack([np.interp(duty, duties, column) for column in lift_table.T])


def episode_costs(policies, reference, fan, dt, pi_dt, lqr_dt, motor_step,
                  angle_limit, max_pulses, response_tau, feedforward, coefficients=None,
                  noise=None, plant_lift_scale=1.):
    """Evaluate the plant calibration or a twin and compute the benchmark cost."""
    pi_steps, lqr_steps = round(pi_dt / dt), round(lqr_dt / dt)
    pi_samples = np.arange(0, len(reference), pi_steps)
    duty = fan_response(fan, dt, response_tau)
    initial_polar = polar_at_duty(fan[:1])[0]
    trim = np.interp(reference[0], initial_polar, angles)
    initial_state = np.array([trim, 0., trim])

    A, B = wing_model(dt, motor_step)
    Ad = np.linalg.matrix_power(A, lqr_steps)
    Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
    slope = (np.interp(trim + 1e-4, angles, initial_polar)
             - np.interp(trim - 1e-4, angles, initial_polar)) / 2e-4
    Q = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2,
                 0.05 / np.deg2rad(12.)**2])
    R = np.zeros((1, 1))
    P = solve_discrete_are(Ad, Bd, Q, R)
    gain = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()
    B = B.ravel()

    count = len(policies)
    zero = np.zeros(count)
    pitch = np.zeros((len(pi_samples), count))
    if feedforward == "table":
        estimated = fan_response(fan, dt, policies[0, 2])[pi_samples]
        estimated_polars = polar_at_duty(estimated)
        original_pitch = [np.interp(desired, polar, angles)
                          for desired, polar in zip(reference[pi_samples], estimated_polars)]
        pitch[:] = np.asarray(original_pitch)[:, None]
    elif feedforward == "model":
        estimated = fan_response(fan, dt, policies[:, 2])[pi_samples]
        c0, c1, c2, c3 = policies[:, 3:].T
        pitch = np.clip((reference[pi_samples, None] - c0 - c2 * estimated)
                        / (c1 + c3 * estimated), -angle_limit, angle_limit)

    if coefficients is None:
        plant_polars = plant_lift_scale * polar_at_duty(duty)
    else:
        a0, a1, a2, a3 = coefficients

    controllers = [LiftPI(kp, ki) for kp, ki in policies[:, :2]]
    state = np.tile(initial_state, (count, 1))
    target_state = state.copy()
    targets_at_updates = []
    squared_error = np.zeros(count)
    if noise is None:
        noise = np.zeros(len(reference))

    for k, desired in enumerate(reference):
        alpha = state[:, 0]
        if coefficients is None:
            lift = np.interp(alpha, angles, plant_polars[k])
        else:
            lift = a0 + a1 * alpha + a2 * duty[k] + a3 * duty[k] * alpha
        lift = lift + noise[k]
        squared_error += (lift - desired)**2

        if k % pi_steps == 0:
            targets = np.array([pi.command(value, desired, pi_dt, angle_limit, nominal)
                                for pi, value, nominal in zip(controllers, lift, pitch[k // pi_steps])])
            targets_at_updates.append(targets)
            target_state = np.column_stack([targets, zero, targets])

        pulses = zero
        if k % lqr_steps == 0:
            raw = -np.sum((state - target_state) * gain, axis=1)
            motor = state[:, 2]
            lo = np.maximum(-max_pulses, np.ceil((-angle_limit - motor) / motor_step - 1e-10))
            hi = np.minimum(max_pulses, np.floor((angle_limit - motor) / motor_step + 1e-10))
            pulses = np.clip(np.rint(raw), lo, hi)
            outward = (np.abs(alpha) >= angle_limit) & (pulses * alpha > 0.)
            pulses[outward] = 0.
        state = state @ A.T + pulses[:, None] * B

    lift_mse = squared_error / len(reference)
    pitch_mse = np.mean(np.diff(np.rad2deg(targets_at_updates), axis=0)**2, axis=0)
    return lift_mse + pitch_mse


def grid_policies(benchmark, pairs, mode):
    if mode == 2 and benchmark["model_feedforward"] and benchmark["update_feedforward"]:
        context = np.r_[benchmark["model_taus"][seed_index, mode, -1],
                        benchmark["model_coeffs"][seed_index, mode, -1]]
    else:
        context = np.r_[float(benchmark["initial_tau"]), benchmark["initial_coeffs"][seed_index]]
    return np.column_stack([pairs, np.tile(context, (len(pairs), 1))])


def benchmark_costs(benchmark, policies, mode, plant=False, noise=None):
    settings = {key: float(benchmark[key]) for key in
                ("dt", "pi_dt", "lqr_dt", "motor_step", "angle_limit", "max_pulses")}
    tau = float(benchmark["plant_tau"]) if plant else benchmark["model_taus"][seed_index, mode, -1]
    coefficients = None if plant else benchmark["model_coeffs"][seed_index, mode, -1]
    feedforward = "model" if mode > 0 and benchmark["model_feedforward"] else "none"
    return episode_costs(policies, benchmark["reference"], benchmark["fan"], **settings,
                         response_tau=tau, feedforward=feedforward, coefficients=coefficients,
                         noise=noise, plant_lift_scale=float(benchmark["plant_lift_scale"]))


def final_surrogates(benchmark, pairs):
    """Rebuild the three fitted cost means from all archived plant trials."""
    archive = benchmark["selected_policies"][seed_index]
    measured_costs = benchmark["measured_costs"][seed_index]
    offset, scale = benchmark["policy_offset"], benchmark["policy_scale"]
    gp = GaussianProcessRegressor(kernel=Matern([0.3, 0.3], nu=2.5),
                                  alpha=1e-4, optimizer=None, normalize_y=True)
    gp.fit((archive[0, :, :2] - offset[:2]) / scale[:2], measured_costs[0])
    means = [gp.predict((pairs - offset[:2]) / scale[:2])]

    for mode in (1, 2):
        queries = grid_policies(benchmark, pairs, mode)
        # Replay archived controllers with the feedforward parameters they actually used.
        virtual = benchmark_costs(benchmark, np.vstack([archive[mode], queries]), mode)
        virtual_train, virtual_grid = np.split(virtual, [len(archive[mode])])
        trend = np.column_stack([np.ones(len(virtual_train)), virtual_train])
        beta = np.linalg.lstsq(trend, measured_costs[mode], rcond=None)[0]
        residual = measured_costs[mode] - trend @ beta
        residual_scale = max(float(np.std(residual)), 1e-6)
        gp = GaussianProcessRegressor(kernel=Matern(np.full(len(offset), 0.3), nu=2.5),
                                      alpha=1e-4, optimizer=None)
        gp.fit((archive[mode] - offset) / scale, residual / residual_scale)
        correction = gp.predict((queries - offset) / scale)
        means.append(beta[0] + beta[1] * virtual_grid + residual_scale * correction)
    return np.array(means)


with np.load(benchmark_path) as benchmark:
    seed_id = int(benchmark["first_seed"]) + seed_index
    names = benchmark["names"]
    if plant_panel == "original":
        time = np.arange(0., 15., 0.005)
        plant_grid = np.column_stack([gain_pairs, np.full(len(gain_pairs), 1.3)])
        plant_map = episode_costs(plant_grid, np.full(time.size, 40.), np.where(time >= 5., 50., 40.),
                                 dt=0.005, pi_dt=0.2, lqr_dt=0.005, motor_step=np.deg2rad(0.225),
                                 angle_limit=np.deg2rad(12.), max_pulses=1, response_tau=2.6,
                                 feedforward="table")
        plant_title = "Original plant map\n40 gf reference, noiseless"
    else:
        mode = plant_controller_mode
        plant_grid = grid_policies(benchmark, gain_pairs, mode)
        rng = np.random.default_rng([seed_id, 4])
        noise_traces = rng.normal(float(benchmark["mu"]), float(benchmark["sigma"]),
                                  size=(n_noise_repeats, len(benchmark["time"])))
        # Apply noise to the measured lift inside the feedback loop and reuse each trace across gains.
        plant_map = np.mean([benchmark_costs(benchmark, plant_grid, mode, plant=True, noise=noise)
                             for noise in noise_traces], axis=0)
        plant_title = f"Plant on training profile\n{names[mode]} controller"
    surrogate_maps = final_surrogates(benchmark, gain_pairs)
    ki_training_max = benchmark["gain_bounds"][1, 1]

maps = np.vstack([plant_map, surrogate_maps])
vmin, vmax = maps.min(), maps.max()
norm = LogNorm(vmin, vmax) if vmin > 0 else Normalize(vmin, vmax)
titles = [plant_title, *[f"{name}\nFinal surrogate on training profile" for name in names]]

fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), sharex=True, sharey=True, layout="constrained")
for index, (ax, title, costs) in enumerate(zip(axes.flat, titles, maps)):
    image = ax.pcolormesh(kp_grid, ki_grid, costs.reshape(n_kp, n_ki).T,
                          shading="nearest", norm=norm, cmap="viridis", rasterized=True)
    ax.scatter(*gain_pairs[np.argmin(costs)], marker="*", s=85, color="red",
               edgecolors="white", linewidths=0.7)
    ax.set_title(title)
    ax.set_xlim(kp_grid[0], kp_grid[-1])
    ax.set_ylim(ki_grid[0], ki_grid[-1])
    if index > 0 and ki_grid[-1] > ki_training_max:
        ax.axhline(ki_training_max, color="white", alpha=0.8, linestyle=":", linewidth=1.)
    ax.label_outer()

fig.supxlabel(r"$K_p$")
fig.supylabel(r"$K_i$")
fig.suptitle(f"Plant cost and final cost surrogates, benchmark seed {seed_id}")
fig.colorbar(image, ax=axes, label=r"Episode cost $J$" + (" (log scale)" if vmin > 0 else ""))
fig.savefig(benchmark_path.with_name("benchmark_50_cost_maps.pdf"))
plt.show()
