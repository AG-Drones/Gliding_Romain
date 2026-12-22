"""Compare controllers across random initial lift models, with bootstrap mean CIs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from controller import LiftPI, wing_model
from validation_fan import fan_disturbance
from lift_reference import lift_reference

# %% Settings

n_seeds, n_initial, n_trials = 10, 6, 18
n_candidates, plot_points = 100, 15
first_seed, plot_seed = 0, 0
model_seed, bootstrap_seed = 2026, 2027
relative_error, confidence, n_bootstrap = 0.8, 0.95, 5000
names = ['GP only', 'GP + fixed model', 'Reinforcement twinning']
n_modes = len(names)
gain_bounds = np.array([[0., 2.], [0., 8.]])
baseline_gains = np.array([0., 0.])
plant_tau, initial_tau = 2.6, 1.3
# Supplied calibration fit uses alpha in degrees; simulation/controller angles use radians.
true_coeffs_deg = np.array([-18.74120496, -6.44590534, 0.89575596, 0.27039588])
coefficient_conversion = np.array([1., 180. / np.pi, 1., 180. / np.pi])
true_coeffs = true_coeffs_deg * coefficient_conversion
plant_lift_scale = 1.
theta, mu, sigma = 1, 0., 10.
update_trials, tau_bounds, accept_margin = (6, 12), (0.3, 8.), 1e-3
# Model modes use polar feedforward; False gives all modes pure PI.
model_feedforward = True
# Reinforcement twinning also applies accepted updates to subsequent controllers.
update_feedforward = True
# Scaling of the recorded feedforward coefficients in the GP input, not search bounds.
coefficient_scales = np.array([40., 300., 2., 10.])
dt, duration, pi_dt, lqr_dt = 0.005, 15., 0.2, 0.005
motor_step, angle_limit = np.deg2rad([0.225, 15.])
max_pulses = 1
reference_case, training_case, validation_case = 1, 1, 2
folder = Path(__file__).resolve().parent
output_folder = folder / 'parametricStudyModel'
output_folder.mkdir(exist_ok=True)
time = np.arange(0., duration, dt)
reference = lift_reference(time, test_nb=reference_case)
fan = fan_disturbance(time, test_nb=training_case)
validation_fan = fan_disturbance(time, test_nb=validation_case)
polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']

# One initial model per independent run, shared by the fixed-model and twinning modes.
# Draw each coefficient within +/-80%, rejecting non-positive lift slopes over the duty range.
model_rng = np.random.default_rng(model_seed)
initial_coeffs_by_seed = np.zeros((n_seeds, 4))
for seed in range(n_seeds):
    while True:
        candidate = true_coeffs * (1. + model_rng.uniform(-relative_error, relative_error, 4))
        if np.all(candidate[1] + candidate[3] * duties[[0, -1]] > 0.):
            initial_coeffs_by_seed[seed] = candidate
            break
initial_relative_errors = initial_coeffs_by_seed / true_coeffs - 1.
with open(output_folder / 'initial_models.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['seed', 'initial_tau_s', 'a0_gf', 'a1_gf_per_deg',
        'a2_gf_per_percent', 'a3_gf_per_deg_per_percent',
        'relative_error_a0', 'relative_error_a1', 'relative_error_a2', 'relative_error_a3'])
    for seed in range(n_seeds):
        writer.writerow([first_seed + seed, initial_tau,
            *(initial_coeffs_by_seed[seed] / coefficient_conversion), *initial_relative_errors[seed]])

# Resample whole independent runs, preserving pairing between methods and test scenarios.
bootstrap_indices = np.random.default_rng(bootstrap_seed).integers(
    0, n_seeds, size=(n_bootstrap, n_seeds))


def mean_ci(values):
    means = np.asarray(values)[bootstrap_indices].mean(axis=1)
    low, high = np.quantile(means, [(1. - confidence) / 2., (1. + confidence) / 2.], axis=0)
    return np.mean(values, axis=0), low, high


def plant_lift(alpha, duty):
    return np.interp(duty, duties, [np.interp(alpha, angles, row) for row in table])


def twin_lift(alpha, duty, coefficients):
    a0, a1, a2, a3 = coefficients
    return a0 + a1 * alpha + a2 * duty + a3 * duty * alpha


# %% Common mechanical controller and physical initial state
trim = np.interp(reference[0], [plant_lift(a, fan[0]) for a in angles], angles)
initial_state = np.array([trim, 0., trim])
A, B = wing_model(dt, motor_step)
pi_steps, lqr_steps = round(pi_dt / dt), round(lqr_dt / dt)
Ad = np.linalg.matrix_power(A, lqr_steps)
Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
slope = (plant_lift(trim + 1e-4, fan[0]) - plant_lift(trim - 1e-4, fan[0])) / 2e-4
Q = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2,
             0.05 / np.deg2rad(12.)**2])
R = np.array([[0.]])
P = solve_discrete_are(Ad, Bd, Q, R)
gain = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()
lower, upper = gain_bounds[:, 0], gain_bounds[:, 1]
gain_span = upper - lower
# A policy records [Kp, Ki, controller_tau, controller_a0, ..., controller_a3].
# Only Kp and Ki are searched. The extra inputs distinguish feedforward versions.
policy_offset = np.r_[lower, initial_tau, true_coeffs]
policy_scale = np.r_[gain_span, tau_bounds[1] - tau_bounds[0], coefficient_scales]
kp_plot = np.linspace(lower[0], upper[0], plot_points)
ki_plot = np.linspace(lower[1], upper[1], plot_points)
plot_gains = np.array([(kp, ki) for kp in kp_plot for ki in ki_plot])


def pack_policies(gains, controller_tau, controller_coeffs):
    gains = np.atleast_2d(gains)
    return np.column_stack([gains, np.full(len(gains), controller_tau),
                            np.tile(controller_coeffs, (len(gains), 1))])


def new_candidates(rng):
    points = rng.uniform(lower, upper, size=(n_candidates, 2))
    points[:4] = [(lower[0], lower[1]), (lower[0], upper[1]),
                  (upper[0], lower[1]), (upper[0], upper[1])]
    points[4:8, 0], points[8:12, 0] = lower[0], upper[0]
    points[12:16, 1], points[16:20, 1] = lower[1], upper[1]
    return points


def episode(policies, response_tau, coefficients, fan_command, feedforward,
            plant=False, noise_seed=0, lift_command=None, start_state=None):
    """Roll out policies, optionally with a new reference and initial state."""
    lift_command = reference if lift_command is None else lift_command
    policies = np.atleast_2d(policies)
    count = len(policies)
    state = np.tile(initial_state if start_state is None else start_state, (count, 1))
    actual_fan = fan_command[0]
    estimated_fan = np.full(count, actual_fan)
    controllers = [LiftPI(*policy[:2]) for policy in policies]
    targets = state[:, 0].copy()
    history = np.zeros((count, time.size, 8))
    noise = np.zeros((count, time.size))
    if plant:
        noise = np.random.default_rng(noise_seed).normal(mu, sigma, size=noise.shape)
    zero = np.zeros(count)
    controller_coeffs = policies[:, 3:]
    for k, command in enumerate(fan_command):
        if plant:
            aerodynamic_lift = plant_lift_scale * np.array([plant_lift(a, actual_fan) for a in state[:, 0]])
        else:
            aerodynamic_lift = twin_lift(state[:, 0], actual_fan, coefficients)
        measured_lift = aerodynamic_lift + noise[:, k]
        if k % pi_steps == 0:
            nominal = zero
            if feedforward:
                nominal = np.clip((lift_command[k] - controller_coeffs[:, 0]
                    - controller_coeffs[:, 2] * estimated_fan)
                    / (controller_coeffs[:, 1] + controller_coeffs[:, 3] * estimated_fan),
                    -angle_limit, angle_limit)
            targets = np.array([controller.command(measured_lift[j], lift_command[k],
                pi_dt, angle_limit, nominal[j]) for j, controller in enumerate(controllers)])
        pulses = zero
        if k % lqr_steps == 0:
            # Vectorized form of controller.pulse_command, with the same limits and rounding.
            raw = -np.sum((state - np.column_stack([targets, zero, targets])) * gain, axis=1)
            low = np.maximum(-max_pulses, np.ceil((-angle_limit - state[:, 2]) / motor_step - 1e-10))
            high = np.minimum(max_pulses, np.floor((angle_limit - state[:, 2]) / motor_step + 1e-10))
            pulses = np.clip(np.rint(raw), low, high)
            pulses = np.where((np.abs(state[:, 0]) >= angle_limit) & (pulses * state[:, 0] > 0.), 0., pulses)
        history[:, k] = np.column_stack([measured_lift, state, targets, pulses,
                                        np.full(count, actual_fan), estimated_fan])
        state = state @ A.T + pulses[:, None] * B.ravel()
        actual_fan += dt * (command - actual_fan) / response_tau
        estimated_fan += dt * (command - estimated_fan) / policies[:, 2]
    return history


def score(history):
    lift_cost = np.mean((history[..., 0] - reference)**2, axis=-1)
    angle_changes = np.diff(np.rad2deg(history[..., ::pi_steps, 4]), axis=-1)
    return lift_cost + np.mean(angle_changes**2, axis=-1)


def replay_angles(pulses):
    state = initial_state.copy()
    result = np.zeros(len(pulses))
    for k, pulse in enumerate(pulses):
        result[k] = state[0]
        state = A @ state + B.ravel() * pulse
    return result


def replay_matrix(tau, fan_command, free_angles):
    b = dt / tau
    airflow = fan_command[0] + lfilter([0., b], [1., -(1. - b)], fan_command - fan_command[0])
    alpha = np.asarray(free_angles).ravel()
    duty = np.broadcast_to(airflow, np.asarray(free_angles).shape).ravel()
    return np.column_stack([np.ones(alpha.size), alpha, duty, duty * alpha])


def fit_polar(tau, free_angles, measured_lift):
    matrix = replay_matrix(tau, fan, free_angles)
    coefficients = np.linalg.lstsq(matrix, measured_lift, rcond=None)[0]
    return coefficients, float(np.mean((matrix @ coefficients - measured_lift)**2))


def replay_loss(tau, coefficients, free_angles, measured_lift, fan_command):
    prediction = replay_matrix(tau, fan_command, free_angles) @ coefficients
    return float(np.mean((prediction - measured_lift)**2))


def twin_costs(policies, tau, coefficients, feedforward):
    return score(episode(policies, tau, coefficients, fan, feedforward))


def surrogate(policies, measured_scores, virtual_scores, points, query_scores, gp_only=False):
    if gp_only:
        training_gains = (np.asarray(policies)[:, :2] - lower) / gain_span
        query_gains = (np.asarray(points)[:, :2] - lower) / gain_span
        gp = GaussianProcessRegressor(kernel=Matern([0.3, 0.3], nu=2.5),
                                      alpha=1e-4, optimizer=None, normalize_y=True)
        gp.fit(training_gains, measured_scores)
        return gp.predict(query_gains, return_std=True)

    trend = np.column_stack([np.ones(len(policies)), virtual_scores])
    query_trend = np.column_stack([np.ones(len(points)), query_scores])
    beta = np.linalg.lstsq(trend, measured_scores, rcond=None)[0]
    residual = measured_scores - trend @ beta
    scale = max(float(np.std(residual)), 1e-6)
    gp = GaussianProcessRegressor(kernel=Matern(np.full(7, 0.3), nu=2.5),
                                  alpha=1e-4, optimizer=None)
    gp.fit((np.asarray(policies) - policy_offset) / policy_scale, residual / scale)
    correction, std = gp.predict((points - policy_offset) / policy_scale, return_std=True)
    return query_trend @ beta + scale * correction, scale * std


# %% Matched initial gains, candidate pools, plant noise and reporting conditions
initial_gains = np.zeros((n_seeds, n_initial, 2))
candidate_pools = np.full((n_seeds, n_trials, n_candidates, 2), np.nan)
selected_policies = np.zeros((n_seeds, n_modes, n_trials, 7))
incumbent_policies = np.zeros_like(selected_policies)
incumbent_trials = np.zeros((n_seeds, n_modes, n_trials), dtype=int)
measured_costs = np.zeros((n_seeds, n_modes, n_trials))
incumbent_costs = np.zeros_like(measured_costs)
validation_costs = np.zeros_like(measured_costs)
training_rmse = np.zeros_like(measured_costs)
validation_rmse = np.zeros_like(measured_costs)
trial_taus = np.zeros_like(measured_costs)
trial_coeffs = np.zeros((*measured_costs.shape, 4))
model_taus = np.zeros_like(measured_costs)
model_coeffs = np.zeros_like(trial_coeffs)
ei_history = np.full((n_seeds, n_modes, n_trials, n_candidates), np.nan)
candidate_twin_scores = np.full_like(ei_history, np.nan)
records = np.zeros((n_seeds, n_modes, n_trials, time.size, 8))
validation_records = np.zeros((n_seeds, n_modes, time.size, 8))
diagnostics = np.zeros((n_seeds, time.size, 8))
replay_rmse = np.zeros((n_seeds, 2, n_trials))  # Fixed model, updated model
surrogate_mean = np.zeros((n_seeds, n_modes, len(plot_gains)))
surrogate_std = np.zeros_like(surrogate_mean)
updates, coefficient_fits = [], []
for seed in range(n_seeds):
    seed_id = first_seed + seed
    starting_coeffs = initial_coeffs_by_seed[seed]
    print(f'Run {seed_id}: initial polar (degrees) = '
          f'{np.round(starting_coeffs / coefficient_conversion, 4)}', flush=True)
    rng = np.random.default_rng(seed_id)
    initial_gains[seed] = np.vstack([baseline_gains,
        rng.uniform(lower, upper, size=(n_initial - 1, 2))])
    for trial in range(n_initial, n_trials):
        candidate_pools[seed, trial] = new_candidates(rng)
    # A common diagnostic episode, excluded from identification and policy selection.
    diagnostic_policy = pack_policies(initial_gains[seed, 1], initial_tau, starting_coeffs)
    diagnostic = episode(diagnostic_policy, plant_tau, None, validation_fan,
                         False, plant=True, noise_seed=[seed_id, 2])[0]
    diagnostics[seed] = diagnostic
    diagnostic_angles = replay_angles(diagnostic[:, 5])
    fixed_replay_rmse = np.sqrt(replay_loss(initial_tau, starting_coeffs,
        diagnostic_angles, diagnostic[:, 0], validation_fan))
    reporting_cache = {}
    for mode, name in enumerate(names):
        feedforward = model_feedforward and mode > 0
        learn_feedforward = feedforward and mode == 2 and update_feedforward
        tau, coefficients = initial_tau, starting_coeffs.copy()
        policies, costs, episodes, free_angles, virtual_costs = [], [], [], [], []
        for trial in range(n_trials):
            trial_taus[seed, mode, trial] = tau
            trial_coeffs[seed, mode, trial] = coefficients
            controller_tau = tau if learn_feedforward else initial_tau
            controller_coeffs = coefficients if learn_feedforward else starting_coeffs
            if trial < n_initial:
                policy = pack_policies(initial_gains[seed, trial], controller_tau, controller_coeffs)[0]
                virtual_score = 0. if mode == 0 else twin_costs([policy], tau, coefficients, feedforward)[0]
            else:
                proposals = pack_policies(candidate_pools[seed, trial], controller_tau, controller_coeffs)
                virtual = np.zeros(n_candidates) if mode == 0 else twin_costs(proposals, tau, coefficients, feedforward)
                points = np.vstack([policies, proposals])
                mean, std = surrogate(policies, np.array(costs), virtual_costs,
                                      points, np.r_[virtual_costs, virtual], gp_only=mode == 0)
                improvement = np.min(mean[:trial]) - mean[trial:]
                std = np.maximum(std[trial:], 1e-12)
                z = improvement / std
                ei = improvement * norm.cdf(z) + std * norm.pdf(z)
                repeated = np.any(np.all(np.isclose(proposals[:, None, :],
                    np.asarray(policies)[None, :, :], rtol=0., atol=1e-10), axis=2), axis=1)
                ei[repeated] = -np.inf
                index = int(np.argmax(ei))
                policy, virtual_score = proposals[index], virtual[index]
                ei_history[seed, mode, trial] = ei
                candidate_twin_scores[seed, mode, trial] = virtual

            record = episode([policy], plant_tau, coefficients, fan, feedforward,
                             plant=True, noise_seed=[seed_id, 0, trial])[0]
            policies.append(policy.copy())
            costs.append(float(score(record)))
            episodes.append(record)
            free_angles.append(replay_angles(record[:, 5]))
            virtual_costs.append(float(virtual_score))
            selected_policies[seed, mode, trial] = policy
            records[seed, mode, trial] = record

            if mode == 2 and trial + 1 in update_trials:
                train_angles, val_angles = free_angles[::2], free_angles[1::2]
                train_y = np.concatenate([record[:, 0] for record in episodes[::2]])
                val_y = np.concatenate([record[:, 0] for record in episodes[1::2]])
                fit = minimize_scalar(lambda value: fit_polar(value, train_angles, train_y)[1],
                                      bounds=tau_bounds, method='bounded')
                fitted_coeffs, _ = fit_polar(fit.x, train_angles, train_y)
                old_loss = replay_loss(tau, coefficients, val_angles, val_y, fan)
                new_loss = replay_loss(fit.x, fitted_coeffs, val_angles, val_y, fan)
                previous_tau = tau
                positive_slope = np.all(fitted_coeffs[1] + fitted_coeffs[3] * duties[[0, -1]] > 0.)
                if new_loss < old_loss - accept_margin and positive_slope:
                    tau, coefficients = float(fit.x), fitted_coeffs.copy()
                    # Re-score the same complete controllers that produced the archived observations.
                    virtual_costs = twin_costs(policies, tau, coefficients, feedforward).tolist()
                updates.append([seed_id, trial + 1, previous_tau, fit.x, tau,
                                np.sqrt(old_loss), np.sqrt(new_loss)])
                coefficient_fits.append(fitted_coeffs.copy())
                print(f'Seed {seed_id}: update at trial {trial + 1}, tau={tau:.3f}', flush=True)

            # Keep and validate the full deployed controller, including its original feedforward.
            best_trial = int(np.argmin(costs))
            incumbent = policies[best_trial]
            key = (feedforward, *incumbent)
            if key not in reporting_cache:
                reporting_cache[key] = episode([incumbent], plant_tau, coefficients, validation_fan,
                    feedforward, plant=True, noise_seed=[seed_id, 1])[0]
            validation_record = reporting_cache[key]
            incumbent_policies[seed, mode, trial] = incumbent
            incumbent_trials[seed, mode, trial] = best_trial
            measured_costs[seed, mode, trial] = costs[-1]
            incumbent_costs[seed, mode, trial] = costs[best_trial]
            validation_costs[seed, mode, trial] = score(validation_record)
            training_rmse[seed, mode, trial] = np.sqrt(np.mean((episodes[best_trial][:, 0] - reference)**2))
            validation_rmse[seed, mode, trial] = np.sqrt(np.mean((validation_record[:, 0] - reference)**2))
            model_taus[seed, mode, trial] = tau
            model_coeffs[seed, mode, trial] = coefficients
            if mode == 1:
                replay_rmse[seed, 0, trial] = fixed_replay_rmse
            if mode == 2:
                replay_rmse[seed, 1, trial] = np.sqrt(replay_loss(tau, coefficients,
                    diagnostic_angles, diagnostic[:, 0], validation_fan))

        validation_records[seed, mode] = validation_record
        controller_tau = tau if learn_feedforward else initial_tau
        controller_coeffs = coefficients if learn_feedforward else starting_coeffs
        plot_policies = pack_policies(plot_gains, controller_tau, controller_coeffs)
        virtual = np.zeros(len(plot_gains)) if mode == 0 else twin_costs(plot_policies, tau, coefficients, feedforward)
        surrogate_mean[seed, mode], surrogate_std[seed, mode] = surrogate(
            policies, np.array(costs), virtual_costs, plot_policies, virtual, gp_only=mode == 0)
        print(f'Seed {seed_id:2d}  {name:24s} training={training_rmse[seed, mode, -1]:.3f} gf  '
              f'validation={validation_rmse[seed, mode, -1]:.3f} gf', flush=True)

# %% Save measured histories, model/controller versions and final surrogate fields
np.savez_compressed(output_folder / 'benchmark.npz', names=names, gain_bounds=gain_bounds,
    initial_gains=initial_gains, candidate_pools=candidate_pools,
    selected_policies=selected_policies, selected_gains=selected_policies[..., :2],
    incumbent_policies=incumbent_policies, incumbent_gains=incumbent_policies[..., :2],
    incumbent_trials=incumbent_trials, measured_costs=measured_costs,
    incumbent_costs=incumbent_costs, validation_costs=validation_costs,
    training_rmse=training_rmse, validation_rmse=validation_rmse,
    trial_taus=trial_taus, trial_coeffs=trial_coeffs,
    model_taus=model_taus, model_coeffs=model_coeffs,
    controller_tau_history=selected_policies[..., 2], controller_coeff_history=selected_policies[..., 3:],
    tau_updates=updates, coefficient_fits=coefficient_fits,
    expected_improvement=ei_history, candidate_twin_scores=candidate_twin_scores,
    records=records, validation_records=validation_records, diagnostics=diagnostics,
    replay_rmse=replay_rmse, surrogate_mean=surrogate_mean, surrogate_std=surrogate_std,
    plot_gains=plot_gains, time=time, reference=reference, fan=fan, validation_fan=validation_fan,
    plant_tau=plant_tau, initial_tau=initial_tau, initial_coeffs=initial_coeffs_by_seed,
    true_coeffs_deg=true_coeffs_deg, true_coeffs=true_coeffs,
    coefficient_conversion=coefficient_conversion, initial_relative_errors=initial_relative_errors,
    relative_error=relative_error, model_seed=model_seed, confidence=confidence,
    n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed, bootstrap_indices=bootstrap_indices,
    plant_lift_scale=plant_lift_scale, theta=theta, mu=mu, sigma=sigma,
    n_seeds=n_seeds, n_initial=n_initial, n_trials=n_trials, n_candidates=n_candidates,
    first_seed=first_seed, plot_seed=plot_seed, model_feedforward=model_feedforward,
    update_feedforward=update_feedforward,
    policy_offset=policy_offset, policy_scale=policy_scale,
    reference_case=reference_case, training_case=training_case, validation_case=validation_case,
    dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt, motor_step=motor_step, angle_limit=angle_limit,
    max_pulses=max_pulses, noise_model='Independent Gaussian',
    policy_columns=['Kp', 'Ki', 'controller_tau', 'controller_a0', 'controller_a1', 'controller_a2', 'controller_a3'])

# %% Mean learning curves, with pointwise confidence intervals across runs
def band(axis, values, label):
    mean, low, high = mean_ci(values)
    trials = np.arange(1, n_trials + 1)
    axis.plot(trials, mean, label=label)
    axis.fill_between(trials, low, high, alpha=0.15)


fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for mode, name in enumerate(names):
    band(ax[0, 0], training_rmse[:, mode], name)
    band(ax[0, 1], validation_rmse[:, mode], name)
band(ax[1, 0], model_taus[:, 2], names[2])
ax[1, 0].axhline(initial_tau, color='C1', linestyle='--', label='Fixed model')
ax[1, 0].axhline(plant_tau, color='k', linestyle=':', label='Plant value')
band(ax[1, 1], replay_rmse[:, 0], 'Fixed model')
band(ax[1, 1], replay_rmse[:, 1], names[2])
for axis, title, ylabel in zip(ax.flat,
    ['Best policy: training', 'Best policy: validation', 'Identified fan time constant',
     'Free replay on a separate reporting episode'],
    ['Lift RMSE (gf)', 'Lift RMSE (gf)', 'Time constant (s)', 'Prediction RMSE (gf)']):
    axis.set_title(title)
    axis.set_xlabel('Plant search trials')
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(output_folder / 'benchmark.png', dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for mode, name in enumerate(names):
    band(ax[0], incumbent_costs[:, mode], name)
    band(ax[1], validation_costs[:, mode], name)
for axis, profile in zip(ax, ['Training', 'Validation']):
    axis.set_title(f'Best policy: {profile} cost')
    axis.set_xlabel('Plant search trials')
    axis.set_ylabel('Combined cost J')
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(output_folder / 'benchmark_cost.png', dpi=150)

fig, ax = plt.subplots(n_modes, 2, figsize=(11, 8), sharex=True, sharey=True)
for mode, name in enumerate(names):
    policy = incumbent_policies[plot_seed, mode, -1]
    best_trial = incumbent_trials[plot_seed, mode, -1]
    for column, (history, profile) in enumerate([
        (records[plot_seed, mode, best_trial], 'Training'),
        (validation_records[plot_seed, mode], 'Validation')]):
        ax[mode, column].plot(time, reference, 'k--', label='Reference')
        ax[mode, column].plot(time, history[:, 0], color=f'C{mode}', label='Lift')
        ax[mode, column].set_title(f'{name}: Kp={policy[0]:.3f}, Ki={policy[1]:.3f} | {profile}')
        ax[mode, column].set_ylabel('Lift (gf)')
        ax[mode, column].grid(True, alpha=0.3)
        ax[mode, column].legend(fontsize=8)
for axis in ax[-1]:
    axis.set_xlabel('Time (s)')
fig.suptitle(f'Best full controllers from seed {first_seed + plot_seed}')
fig.tight_layout()
fig.savefig(output_folder / 'benchmark_lift.png', dpi=150)

trials = np.arange(1, n_trials + 1)
fig, ax = plt.subplots(2, n_modes, figsize=(12, 6), sharex=True, sharey='row')
for mode, name in enumerate(names):
    for row, parameter in enumerate(['Kp', 'Ki']):
        axis = ax[row, mode]
        axis.step(trials, selected_policies[plot_seed, mode, :, row], where='post',
                  color='0.6', linestyle=':', marker='.', label='Tested')
        axis.step(trials, incumbent_policies[plot_seed, mode, :, row], where='post',
                  color=f'C{mode}', label='Best so far')
        axis.set_ylabel(parameter)
        axis.set_xticks(trials[::2])
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    ax[0, mode].set_title(name)
    ax[1, mode].set_xlabel('Plant search trials')
fig.suptitle(f'Gain evolution for seed {first_seed + plot_seed}')
fig.tight_layout()
fig.savefig(output_folder / 'benchmark_gains.png', dpi=150)

fig, ax = plt.subplots(1, n_modes, figsize=(14, 4), sharex=True, sharey=True, layout='constrained')
for mode, name in enumerate(names):
    mean = surrogate_mean[plot_seed, mode]
    image = ax[mode].pcolormesh(kp_plot, ki_plot, mean.reshape(plot_points, plot_points).T,
                              shading='nearest', cmap='viridis')
    tested = selected_policies[plot_seed, mode]
    final_controller = np.r_[model_taus[plot_seed, mode, -1], model_coeffs[plot_seed, mode, -1]]
    if not model_feedforward or not update_feedforward or mode == 0:
        final_controller = np.r_[initial_tau, initial_coeffs_by_seed[plot_seed]]
    current = np.all(np.isclose(tested[:, 2:], final_controller, rtol=0., atol=1e-10), axis=1)
    if np.any(~current):
        ax[mode].scatter(tested[~current, 0], tested[~current, 1], marker='x', c='gray',
                         s=30, label='Earlier feedforward')
    ax[mode].scatter(tested[current, 0], tested[current, 1], c='white', edgecolors='black',
                     s=30, label='Tested: current feedforward')
    ax[mode].scatter(*plot_gains[int(np.argmin(mean))], c='red', edgecolors='black',
                     marker='*', s=130, label='Lowest predicted cost on grid')
    ax[mode].set_title(name)
    ax[mode].set_xlabel('Kp')
    ax[mode].legend(fontsize=7)
    fig.colorbar(image, ax=ax[mode], label='Surrogate mean cost J')
ax[0].set_ylabel('Ki')
fig.suptitle(f'Final surrogate slices: seed {first_seed + plot_seed} (separate colour scales)')
fig.savefig(output_folder / 'benchmark_surrogate.png', dpi=150)

fig, ax = plt.subplots(n_modes, 1, figsize=(9, 7), sharex=True)
for mode, name in enumerate(names):
    history = validation_records[plot_seed, mode]
    ax[mode].plot(time, validation_fan, 'k--', label='Command')
    ax[mode].plot(time, history[:, 6], label='Actual fan')
    if model_feedforward and mode > 0:
        controller_tau = incumbent_policies[plot_seed, mode, -1, 2]
        ax[mode].plot(time, history[:, 7],
                      label=f'Best controller estimate (tau={controller_tau:.3f} s)')
    if mode > 0:
        tau = model_taus[plot_seed, mode, -1]
        b = dt / tau
        prediction = validation_fan[0] + lfilter([0., b], [1., -(1. - b)],
                                                validation_fan - validation_fan[0])
        ax[mode].plot(time, prediction, ':', color='C2',
                      label=f'Final prediction model (tau={tau:.3f} s)')
    ax[mode].set_title(name)
    ax[mode].set_ylabel('Duty (%)')
    ax[mode].grid(True, alpha=0.3)
    ax[mode].legend(fontsize=8)
ax[-1].set_xlabel('Time (s)')
fig.tight_layout()
fig.savefig(output_folder / 'benchmark_fan.png', dpi=150)

fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
for j, axis in enumerate(ax.flat):
    band(axis, model_coeffs[:, 1, :, j], names[1])
    band(axis, model_coeffs[:, 2, :, j], names[2])
    axis.axhline(true_coeffs[j], color='k', linestyle=':', label='Calibration fit')
    axis.set_ylabel(f'a{j}')
    axis.set_xlabel('Plant search trials')
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
fig.suptitle('Bilinear polar coefficients: alpha in rad, duty in percent')
fig.tight_layout()
fig.savefig(output_folder / 'benchmark_coefficients.png', dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
final_coeffs = model_coeffs[plot_seed, 2, -1]
for axis, duty in zip(ax, [duties[0], duties[len(duties)//2], duties[-1]]):
    axis.plot(np.rad2deg(angles), [plant_lift(a, duty) for a in angles], 'k.-', label='Calibration')
    axis.plot(np.rad2deg(angles), twin_lift(angles, duty, initial_coeffs_by_seed[plot_seed]),
              '--', label='Initial model')
    axis.plot(np.rad2deg(angles), twin_lift(angles, duty, final_coeffs), label='Twinned model')
    axis.set_title(f'Duty {duty:g}%')
    axis.set_xlabel('Angle (deg)')
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
ax[0].set_ylabel('Lift (gf)')
fig.suptitle(f'Polar comparison for seed {first_seed + plot_seed}')
fig.tight_layout()
fig.savefig(output_folder / 'benchmark_polar.png', dpi=150)

for mode, name in enumerate(names):
    print(f'{name:24s}: mean final training RMSE={training_rmse[:, mode, -1].mean():.3f} gf, '
          f'validation RMSE={validation_rmse[:, mode, -1].mean():.3f} gf')


#%% 

fig, ax = plt.subplots(1, 1, figsize=(11, 8))
band(ax, training_rmse[:, 0], 'GP only')
band(ax, training_rmse[:, 1], 'GP + fixed model')
band(ax, training_rmse[:, 2], 'Reinforcement twinning')
ax.legend()

# %% Ten unseen lift/gust scenarios: frozen controllers, no further training
test_names = ['Up/down steps + delayed lull', 'Staircase + alternating gusts',
    'Triangular ramps + slow gust', 'Slow sine + opposing gust',
    'Fast sine + repeated gust steps', 'Frequency sweep + gust pulses',
    'Short lift pulses + abrupt gusts', 'Ramp reversals + multisine gust',
    'Multisine lift + random gust', 'Near-limit lift + sustained lull']
t = np.maximum(time - 1., 0.)
active = time >= 1.
test_references = np.array([
    np.select([time < 2., time < 7., time < 11.], [20., 45., 25.], default=40.),
    np.select([time < 1.5, time < 4.5, time < 7.5, time < 10.5],
              [20., 30., 45., 60.], default=35.),
    np.interp(time, [0., 1., 4., 8., 12., 15.], [20., 20., 55., 15., 60., 25.]),
    40. - 20. * np.cos(2 * np.pi * 0.12 * t),
    35. - 15. * np.cos(2 * np.pi * 0.45 * t),
    35. - 15. * np.cos(2 * np.pi * (0.08 * t + 0.5 * 0.06 * t**2)),
    np.select([(time >= 2.) & (time < 2.6), (time >= 5.) & (time < 6.),
               (time >= 9.) & (time < 9.8), (time >= 12.) & (time < 13.2)],
              [55., 40., 60., 30.], default=20.),
    np.interp(time, [0., 1., 3., 4., 6.5, 7.5, 10., 11.5, 15.],
              [20., 20., 50., 25., 60., 20., 45., 15., 35.]),
    35. - 10. * np.cos(2 * np.pi * 0.17 * t) - 5. * np.cos(2 * np.pi * 0.43 * t),
    np.interp(time, [0., 1., 3., 5., 9., 11., 13., 15.],
              [20., 20., 32., 34., 34., 25., 50., 40.])])
test_rng = np.random.default_rng(2026)
gust_knots = np.arange(2., 16.)
test_fans = np.array([
    np.select([time < 2., time < 4., time < 9., time < 12.],
              [40., 50., 30., 45.], default=40.),
    np.select([time < 1., time < 3., time < 6., time < 10.],
              [40., 45., 30., 50.], default=35.),
    40. + 8. * np.sin(2 * np.pi * 0.12 * t),
    40. + active * 9. * np.cos(2 * np.pi * 0.12 * t),
    40. + 10. * np.sign(np.sin(2 * np.pi * 0.22 * t)),
    40. + active * (10. * np.exp(-((time - 3.5) / 0.6)**2)
        - 10. * np.exp(-((time - 7.) / 0.8)**2) + 8. * np.exp(-((time - 11.5) / 0.4)**2)),
    np.select([time < 2., time < 4., time < 5., time < 8., time < 9., time < 12.],
              [40., 30., 40., 50., 40., 32.], default=45.),
    40. + 5. * np.sin(2 * np.pi * 0.13 * t) + 3. * np.sin(2 * np.pi * 0.6 * t)
        + 2. * np.sin(2 * np.pi * 1.2 * t),
    np.interp(time, np.r_[0., 1., gust_knots],
              np.r_[40., 40., test_rng.uniform(30., 50., len(gust_knots))]),
    np.select([time < 2., time < 10., time < 12.], [40., 30., 50.], default=35.)])
test_fans = np.clip(test_fans, duties[0], duties[-1])
n_tests = len(test_names)
test_histories = np.zeros((n_tests, n_seeds, n_modes, time.size, 8))
test_initial_states = np.zeros((n_tests, 3))
for case in range(n_tests):
    pitch = np.interp(test_references[case, 0],
        [plant_lift(a, test_fans[case, 0]) for a in angles], angles)
    test_initial_states[case] = [pitch, 0., pitch]
    for mode in range(n_modes):
        # Keep the complete winning controller from each training seed, including its polar.
        test_histories[case, :, mode] = episode(incumbent_policies[:, mode, -1],
            plant_tau, None, test_fans[case], model_feedforward and mode > 0,
            plant=True, noise_seed=[first_seed, 3, case],
            lift_command=test_references[case], start_state=test_initial_states[case])
    print(f'Unseen test {case + 1:2d}/{n_tests}: {test_names[case]}', flush=True)

# Standard deviation is that of the tracking error, not the varying lift itself.
test_errors = test_histories[..., 0] - test_references[:, None, None, :]
test_mse = np.mean(test_errors**2, axis=-1)
test_rmse = np.sqrt(test_mse)
test_error_std = np.std(test_errors, axis=-1)
test_bias = np.mean(test_errors, axis=-1)
test_mse_reduction = test_mse[..., :2] - test_mse[..., 2, None]
test_improvement_pct = 100. * test_mse_reduction / test_mse[..., :2]
test_mean_mse = test_mse.mean(axis=(0, 1))
test_overall_improvement_pct = 100. * (test_mean_mse[:2] - test_mean_mse[2]) / test_mean_mse[:2]
test_mse_mean, test_mse_ci_low, test_mse_ci_high = mean_ci(np.swapaxes(test_mse, 0, 1))
test_std_mean, test_std_ci_low, test_std_ci_high = mean_ci(np.swapaxes(test_error_std, 0, 1))
test_improvement_mean, test_improvement_ci_low, test_improvement_ci_high = mean_ci(
    np.swapaxes(test_improvement_pct, 0, 1))
overall_mse_mean, overall_mse_ci_low, overall_mse_ci_high = mean_ci(test_mse.mean(axis=0))
overall_std_mean, overall_std_ci_low, overall_std_ci_high = mean_ci(test_error_std.mean(axis=0))
bootstrap_overall_mse = test_mse.mean(axis=0)[bootstrap_indices].mean(axis=1)
bootstrap_overall_improvement = 100. * (bootstrap_overall_mse[:, :2]
    - bootstrap_overall_mse[:, 2, None]) / bootstrap_overall_mse[:, :2]
overall_improvement_ci_low, overall_improvement_ci_high = np.quantile(
    bootstrap_overall_improvement, [(1. - confidence) / 2., (1. + confidence) / 2.], axis=0)
np.savez_compressed(output_folder / 'benchmark_tests.npz', names=names, test_names=test_names,
    time=time, references=test_references, fan_commands=test_fans, histories=test_histories,
    initial_states=test_initial_states, policies=incumbent_policies[:, :, -1],
    seed_ids=np.arange(first_seed, first_seed + n_seeds),
    mse=test_mse, rmse=test_rmse, error_std=test_error_std, bias=test_bias,
    mse_reduction=test_mse_reduction, improvement_pct=test_improvement_pct,
    overall_improvement_pct=test_overall_improvement_pct,
    mse_mean=test_mse_mean, mse_ci_low=test_mse_ci_low, mse_ci_high=test_mse_ci_high,
    error_std_mean=test_std_mean, error_std_ci_low=test_std_ci_low, error_std_ci_high=test_std_ci_high,
    improvement_mean=test_improvement_mean, improvement_ci_low=test_improvement_ci_low,
    improvement_ci_high=test_improvement_ci_high,
    overall_mse_mean=overall_mse_mean, overall_mse_ci_low=overall_mse_ci_low, overall_mse_ci_high=overall_mse_ci_high,
    overall_error_std_mean=overall_std_mean, overall_error_std_ci_low=overall_std_ci_low,
    overall_error_std_ci_high=overall_std_ci_high,
    overall_improvement_ci_low=overall_improvement_ci_low, overall_improvement_ci_high=overall_improvement_ci_high,
    initial_coeffs=initial_coeffs_by_seed, true_coeffs_deg=true_coeffs_deg, true_coeffs=true_coeffs,
    coefficient_conversion=coefficient_conversion, initial_relative_errors=initial_relative_errors,
    relative_error=relative_error, model_seed=model_seed, confidence=confidence,
    n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed, bootstrap_indices=bootstrap_indices,
    ci_method='Pointwise percentile bootstrap of paired independent runs',
    plant_tau=plant_tau, plant_lift_scale=plant_lift_scale, theta=theta, mu=mu, sigma=sigma,
    dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt, angle_limit=angle_limit,
    model_feedforward=model_feedforward, update_feedforward=update_feedforward,
    noise_seed_prefix=[first_seed, 3])

with open(output_folder / 'benchmark_tests.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['test', 'profile', 'seed', 'method', 'Kp', 'Ki', 'controller_tau_s',
                     'lift_MSE_gf2', 'lift_RMSE_gf', 'tracking_error_std_gf', 'bias_gf'])
    for case in range(n_tests):
        for seed in range(n_seeds):
            for mode, name in enumerate(names):
                writer.writerow([case + 1, test_names[case], first_seed + seed, name,
                    *incumbent_policies[seed, mode, -1, :3], test_mse[case, seed, mode],
                    test_rmse[case, seed, mode], test_error_std[case, seed, mode], test_bias[case, seed, mode]])

with open(output_folder / 'benchmark_test_summary.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['test', 'profile', 'method', 'runs', 'mean_MSE_gf2',
        'MSE_CI_low_gf2', 'MSE_CI_high_gf2', 'mean_RMSE_gf', 'mean_tracking_error_std_gf',
        'tracking_error_std_CI_low_gf', 'tracking_error_std_CI_high_gf', 'mean_bias_gf',
        'RT_reduction_of_mean_MSE_percent', 'mean_paired_RT_MSE_reduction_percent',
        'paired_reduction_CI_low_percent', 'paired_reduction_CI_high_percent', 'confidence'])
    for case in range(n_tests + 1):
        # Average scenarios within each run before resampling the overall summary.
        mse = test_mse[case] if case < n_tests else test_mse.mean(axis=0)
        error_std = test_error_std[case] if case < n_tests else test_error_std.mean(axis=0)
        bias = test_bias[case] if case < n_tests else test_bias.mean(axis=0)
        rmse = test_rmse[case] if case < n_tests else test_rmse.mean(axis=0)
        paired = test_improvement_pct[case] if case < n_tests else test_improvement_pct.mean(axis=0)
        paired = np.column_stack([paired, np.zeros(n_seeds)])
        mean_mse, low_mse, high_mse = mean_ci(mse)
        mean_std, low_std, high_std = mean_ci(error_std)
        mean_paired, low_paired, high_paired = mean_ci(paired)
        improvement = 100. * (mean_mse - mean_mse[2]) / mean_mse
        label = test_names[case] if case < n_tests else 'All scenarios'
        for mode, name in enumerate(names):
            writer.writerow([case + 1 if case < n_tests else 'ALL', label, name, len(mse),
                mean_mse[mode], low_mse[mode], high_mse[mode], rmse[:, mode].mean(),
                mean_std[mode], low_std[mode], high_std[mode], bias[:, mode].mean(),
                improvement[mode], mean_paired[mode], low_paired[mode], high_paired[mode], confidence])

print(f'\nUnseen tests: mean and {100 * confidence:g}% CI across random initial-model/training runs', flush=True)
for mode, name in enumerate(names):
    print(f'{name:24s} MSE={overall_mse_mean[mode]:.3f} '
          f'[{overall_mse_ci_low[mode]:.3f}, {overall_mse_ci_high[mode]:.3f}] gf^2; '
          f'error std={overall_std_mean[mode]:.3f} '
          f'[{overall_std_ci_low[mode]:.3f}, {overall_std_ci_high[mode]:.3f}] gf', flush=True)
for mode in range(2):
    win_rate = 100. * np.mean(test_mse_reduction[..., mode] > 0.)
    print(f'RT versus {names[mode]}: aggregate MSE reduction={test_overall_improvement_pct[mode]:+.1f}%; '
          f'CI=[{overall_improvement_ci_low[mode]:+.1f}, {overall_improvement_ci_high[mode]:+.1f}]%; '
          f'lower MSE in {win_rate:.0f}% of paired episodes', flush=True)

fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
cases = np.arange(1, n_tests + 1)
for mode, name in enumerate(names):
    for axis, mean, low, high in zip(ax[:2], [test_mse_mean, test_std_mean],
            [test_mse_ci_low, test_std_ci_low], [test_mse_ci_high, test_std_ci_high]):
        axis.plot(cases, mean[:, mode], marker='o', color=f'C{mode}', label=name)
        axis.fill_between(cases, low[:, mode], high[:, mode], color=f'C{mode}', alpha=0.18)
for mode in range(2):
    ax[2].plot(cases, test_improvement_mean[:, mode], marker='o', color=f'C{mode}',
               label=f'RT versus {names[mode]}')
    ax[2].fill_between(cases, test_improvement_ci_low[:, mode], test_improvement_ci_high[:, mode],
                       color=f'C{mode}', alpha=0.18)
ax[0].set_ylabel('Lift MSE (gf squared)')
ax[1].set_ylabel('Tracking-error std (gf)')
ax[2].set_ylabel('Paired MSE reduction (%)')
ax[2].axhline(0., color='k', linestyle='--', linewidth=1)
ax[2].set_xlabel('Unseen test scenario')
ax[2].set_xticks(cases)
for axis in ax:
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
fig.suptitle(f'Ten unseen lift/gust profiles; mean and pointwise {100 * confidence:g}% bootstrap CI\n'
             f'{n_seeds} independent runs; initial polar coefficients perturbed by up to {100 * relative_error:g}%')
fig.tight_layout()
fig.savefig(output_folder / 'benchmark_test_statistics.png', dpi=150)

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
fig.savefig(output_folder / 'benchmark_test_profiles.png', dpi=150)
plt.show()
