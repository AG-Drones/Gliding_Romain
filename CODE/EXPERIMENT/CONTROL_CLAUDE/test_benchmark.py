"""Paired PI–LQR searches with a GP, a fixed twin, or an adaptive twin."""
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import Ridge
from controller import LiftPI, wing_model
from return_surrogate import fit_calibrated_gp
from validation_fan import fan_disturbance
from lift_reference import lift_reference


# %% Settings shared with test_policy_searchcontinuous.py
n_seeds, first_seed, plot_seed = 10, 0, 0
GP_ONLY, FIXED_GP, TWIN_ONLY, RT = range(4)
names = ['GP only', 'GP + fixed twin', 'Adaptive twin only', 'Reinforcement twinning']
n_modes = len(names)
adaptive_modes = (TWIN_ONLY, RT)
twin_modes = (FIXED_GP, TWIN_ONLY, RT)
best_section = 'posterior'  # 'greedy' selects the lowest measured objective.

dt, duration = 0.005, 15.
pi_dt, lqr_dt = 0.1, 0.005
baseline_gains = np.array([0., 0.])
gain_bounds = np.array([[0., 3.], [0., 70.]])
use_affine_feedforward = True  # All methods tune the same fixed inverse plus PI.
kappa_bounds = (0., 2.)
zeta_bounds_deg = (-5., 5.)
baseline_kappa, baseline_zeta_deg = 1., 0.  # Unmodified inverse
optimize_r = True  # Add R to either control law.
n_candidates, plot_points = 100, 15
n_initial, n_trials = 6, 50
update_trials = tuple(range(6, n_trials - 6, 6))
use_ard = False
initial_length_scale = 0.3
ard_length_bounds = (0.03, 2.)
ard_width_multiplier = 2.
ard_max_half_width, ard_face_margin = 0.5, 0.2
alpha_gp = 0.5
gp_likelihood_steps = 2

plant_tau, initial_tau = 2.6, 1.3
initial_coeffs = np.array([0., 100., 0.3, 5.])  # Nominal polar and common fixed affine inverse.
randomize_initial_coeffs = True
initial_coeff_half_widths = np.array([5., 20., 0.06, 1.])  # ±5 gf for a0, ±20% for a1, a2, a3.
tau_bounds, accept_margin = (0.3, 5.), 1e-3
assimilation_return_weight = 0.
model_feedforward = False  # Optional feedforward for the three twin modes under the original law.
update_feedforward = True
if use_affine_feedforward:
    model_feedforward = True
    update_feedforward = False  # Only the prediction twin adapts.
feedforward_by_mode = [use_affine_feedforward, model_feedforward, model_feedforward, model_feedforward]
polar_ridge_alpha = 1.
polar_scaling = 'minmax'
coefficient_scales = np.array([40., 300., 2., 10.])
plant_lift_scale   = 1.
motor_step, angle_limit = np.deg2rad([0.225, 15.])
max_pulses = 1
lqr_pulse_weight = 0.5
r_bounds = (0.0001, 0.1)
alpha_cost, pulse_switch_weight = 2., 1.
gain_edge_weight = 0.
gain_edge_widths = np.array([1., 5.])
theta, mu, sigma = 1., 0., 10.
measurement_std = sigma / np.sqrt(2. * theta)
use_twin_noise = False  # True adds the same measurement noise model to the twin.
N_MC = 5  # Number of noisy twin rollouts per policy.
validation_repeats = 3 if measurement_std else 1

reference_case, training_case, validation_case = 1, 1, 3
folder = Path(__file__).resolve().parent
time = np.arange(0., duration, dt)
reference = lift_reference(time, test_nb=reference_case)
fan = fan_disturbance(time, test_nb=training_case)
validation_fan = fan_disturbance(time, test_nb=validation_case)
# Wind seen by the wing, expressed as an offset to the effective fan duty.
gust_amplitude = 0.  # Duty percentage points. Set to 0 to disable.
training_gust = gust_amplitude * np.interp(
    time, [0., 4.8, 5.3, 8.6, 9.1, 10., 10.5, 13., 13.5], [0., 0., 1., 1., 0., 0., -1., -1., 0.])
validation_gust = gust_amplitude * np.interp(
    time, [0., 2.8, 3.2, 6., 6.5, 8.8, 9.3, 12.8, 13.3], [0., 0., -1., -1., 0., 0., 1., 1., 0.])

with np.load(folder / 'polar.npz') as polar:
    duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']


def plant_lift(alpha, duty):
    """Calibration-table interpolation, used by the simulated plant."""
    return np.interp(duty, duties, [np.interp(alpha, angles, row) for row in table])


def twin_lift(alpha, duty, coefficients):
    a0, a1, a2, a3 = coefficients
    return a0 + a1 * alpha + a2 * duty + a3 * duty * alpha


# %% Mechanical model shared by all policies
trim = np.interp(reference[0], [plant_lift(a, fan[0]) for a in angles], angles)
initial_state = np.array([trim, 0., trim])
A, B = wing_model(dt, motor_step)
pi_steps, lqr_steps = round(pi_dt / dt), round(lqr_dt / dt)
Ad    = np.linalg.matrix_power(A, lqr_steps)
Bd    = np.linalg.matrix_power(A, lqr_steps - 1) @ B
slope = (plant_lift(trim + 1e-4, fan[0]) - plant_lift(trim - 1e-4, fan[0])) / 2e-4
Q     = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2,
             0.05 / np.deg2rad(12.)**2])


@lru_cache(maxsize=2048)
def lqr_gain(weight):
    R = np.array([[weight]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()


pi_columns = slice(2, 4) if use_affine_feedforward else slice(0, 2)


def policy_r(policies):
    if not optimize_r:
        return np.full(policies.shape[:-1], lqr_pulse_weight)
    return 10. ** policies[..., -1]  # Optional log10(R) is always last.


def episode(policies, response_tau, coefficients, fan_command, feedforward, *,
            plant=False, gust=None, noise_seed=0, shared_noise=False,
            lift_command=None, start_state=None):
    """Roll out the same PI–LQR plant or twin for search, validation and unseen tests."""
    lift_command = reference if lift_command is None else lift_command
    policies = np.atleast_2d(policies)
    count = len(policies)
    state = np.tile(initial_state if start_state is None else start_state, (count, 1))
    actual_fan = fan_command[0]
    estimated_fan = np.full(count, actual_fan)
    controllers = [LiftPI(*gains) for gains in policies[:, pi_columns]]
    targets = state[:, 0].copy()
    history = np.zeros((count, len(fan_command), 8))
    noise = np.zeros(history.shape[:2])
    if plant or use_twin_noise:
        noise_shape = (1, len(fan_command)) if shared_noise else noise.shape
        noise = np.random.default_rng(noise_seed).normal(mu, measurement_std, noise_shape)
    zero = np.zeros(count)
    if use_affine_feedforward:
        kappa, zeta = policies[:, 0], np.deg2rad(policies[:, 1])
        a0, a1, a2, a3 = initial_coeffs
        fan_tau = initial_tau
    else:
        a0, a1, a2, a3 = policies[:, 3:7].T
        fan_tau = policies[:, 2]
    gains = np.array([lqr_gain(weight) for weight in policy_r(policies)])
    for k, command in enumerate(fan_command):
        if plant:
            wing_duty = actual_fan + (gust[k] if gust is not None else 0.)
            lift = plant_lift_scale * np.array([plant_lift(alpha, wing_duty) for alpha in state[:, 0]])
        else:
            lift = twin_lift(state[:, 0], actual_fan, coefficients)
        measured_lift = lift + noise[:, k]
        if k % pi_steps == 0:
            nominal_pitch = zero
            if feedforward:
                inverse_pitch = (lift_command[k] - a0 - a2 * estimated_fan) / (a1 + a3 * estimated_fan)
                nominal_pitch = kappa * inverse_pitch + zeta if use_affine_feedforward else inverse_pitch
                nominal_pitch = np.clip(nominal_pitch, -angle_limit, angle_limit)
            targets = np.array([controller.command(measured_lift[j], lift_command[k],
                pi_dt, angle_limit, nominal_pitch[j]) for j, controller in enumerate(controllers)])
        pulses = zero
        if k % lqr_steps == 0:
            raw = -np.sum((state - np.column_stack([targets, zero, targets])) * gains, axis=1)
            lo = np.maximum(-max_pulses, np.ceil((-angle_limit - state[:, 2]) / motor_step - 1e-10))
            hi = np.minimum(max_pulses, np.floor((angle_limit - state[:, 2]) / motor_step + 1e-10))
            pulses = np.clip(np.rint(raw), lo, hi)
            pulses = np.where((np.abs(state[:, 0]) >= angle_limit) & (pulses * state[:, 0] > 0.), 0., pulses)
        history[:, k] = np.column_stack([measured_lift, state, targets, pulses,
                                        np.full(count, actual_fan), estimated_fan])
        state = state @ A.T + pulses[:, None] * B.ravel()
        actual_fan += dt * (command - actual_fan) / response_tau
        estimated_fan += dt * (command - estimated_fan) / fan_tau
    return history


def replay_angles(recorded_pulses):
    """Free mechanical replay from the known initial state and recorded pulses."""
    state = initial_state.copy()
    free_angles = np.zeros(len(recorded_pulses))
    for k in range(len(recorded_pulses)):
        free_angles[k] = state[0]
        state = A @ state + B.ravel() * recorded_pulses[k]
    return free_angles


def replay_matrix(tau, fan_command, free_angles):
    """Polar features using predicted airflow, never the plant's hidden fan state."""
    b = dt / tau
    airflow = fan_command[0] + lfilter([0., b], [1., -(1. - b)], fan_command - fan_command[0])
    alpha = np.asarray(free_angles).ravel()
    duty = np.broadcast_to(airflow, np.asarray(free_angles).shape).ravel()
    return np.column_stack([np.ones(alpha.size), alpha, duty, duty * alpha])


def assimilation_terms(prediction, measured_lift, return_scale):
    lift_mse = float(np.mean((prediction - measured_lift)**2))
    if not assimilation_return_weight:
        return lift_mse, 0.
    # Recorded pitch commands and pulses are shared, so their costs cancel.
    cost_gap = np.mean((prediction - reference)**2 - (measured_lift - reference)**2, axis=-1)
    return lift_mse, float(np.mean((cost_gap / return_scale)**2))


def refine_polar(design, coefficients, measured_lift, return_scale):
    """Minimize lift error, ridge regularization and the per-episode return error."""
    basis = design.reshape(*measured_lift.shape, -1)
    mean_basis_t = basis.swapaxes(1, 2) / measured_lift.shape[1]
    gram = mean_basis_t @ basis
    initial_error = basis @ coefficients - reference
    cost_gap = np.mean(initial_error**2 - (measured_lift - reference)**2, axis=1)
    cost_slope = (mean_basis_t @ initial_error[..., None])[..., 0]

    # Around the ridge optimum, the lift-plus-ridge loss grows quadratically.
    lift_curvature = gram.mean(axis=0)
    lift_curvature[1:, 1:] += np.eye(3) * polar_ridge_alpha / measured_lift.size
    weight = assimilation_return_weight / return_scale**2

    def objective(change):
        lift_gradient = lift_curvature @ change
        gram_change = gram @ change
        gap = cost_gap + (gram_change + 2. * cost_slope) @ change
        loss = change @ lift_gradient + weight * np.mean(gap**2)
        gradient = 2. * lift_gradient + 4. * weight * (gap @ (gram_change + cost_slope)) / len(gap)
        return loss, gradient

    result = minimize(objective, np.zeros_like(coefficients), method='BFGS', jac=True)
    return coefficients + result.x


def fit_polar(tau, free_angles, measured_lift, return_scale):
    matrix = replay_matrix(tau, fan, free_angles)
    features = matrix[:, 1:]
    ranges = np.ptp(features, axis=0)
    if polar_scaling == 'minmax':
        offset, scale = features.min(axis=0), ranges
    elif polar_scaling == 'mean':
        offset, scale = features.mean(axis=0), features.std(axis=0)
    else:
        offset, scale = np.zeros(3), np.ones(3)
    scale = np.where(ranges == 0., 1., scale)

    scaled_features = (features - offset) / scale
    ridge = Ridge(alpha=polar_ridge_alpha)
    ridge.fit(scaled_features, measured_lift.ravel())
    scaled_coefficients = np.r_[ridge.intercept_, ridge.coef_]
    if assimilation_return_weight:
        design = np.column_stack([matrix[:, 0], scaled_features])
        scaled_coefficients = refine_polar(design, scaled_coefficients, measured_lift, return_scale)
    # Undo feature scaling so the twin can use alpha and duty directly.
    slopes = scaled_coefficients[1:] / scale
    coefficients = np.r_[scaled_coefficients[0] - offset @ slopes, slopes]
    prediction = (matrix @ coefficients).reshape(measured_lift.shape)
    lift_mse, return_mse = assimilation_terms(prediction, measured_lift, return_scale)
    return coefficients, lift_mse + assimilation_return_weight * return_mse


def replay_losses(tau, coefficients, free_angles, measured_lift, return_scale):
    prediction = replay_matrix(tau, fan, free_angles) @ coefficients
    return assimilation_terms(prediction.reshape(measured_lift.shape), measured_lift, return_scale)


def cost_samples(history):
    lift_error_sq = (history[..., 0] - reference)**2
    angle_changes = np.diff(np.rad2deg(history[..., ::pi_steps, 4]), axis=-1)
    pulse_changes = np.diff(history[..., ::lqr_steps, 5], axis=-1)
    return lift_error_sq, alpha_cost * angle_changes**2, pulse_switch_weight * pulse_changes**2


def score(history):
    lift_cost, pitch_cost, pulse_cost = cost_samples(history)
    return lift_cost.mean(axis=-1) + pitch_cost.mean(axis=-1) + pulse_cost.mean(axis=-1)


def gain_penalty(policies):
    gains = np.asarray(policies)[..., pi_columns]
    proximity = np.maximum(1. - gains / gain_edge_widths, 0.)
    return gain_edge_weight * np.sum(proximity**2, axis=-1)


# %% Continuous candidates and twin predictions
search_bounds = gain_bounds
control_names = ['Kp', 'Ki']
if use_affine_feedforward:
    search_bounds = np.vstack([kappa_bounds, zeta_bounds_deg, gain_bounds])
    control_names = ['kappa', 'zeta_deg'] + control_names
if optimize_r:
    search_bounds = np.vstack([search_bounds, np.log10(r_bounds)])
    control_names.append('log10_R')
lower, upper = search_bounds.T
control_span = upper - lower
n_controls = len(search_bounds)
if use_affine_feedforward:
    # The fixed inverse needs no extra columns in the GP input.
    control_columns = list(range(n_controls))
    policy_offset, policy_scale = lower, control_span
else:
    control_columns = [0, 1, 7] if optimize_r else [0, 1]
    policy_offset = np.r_[lower[:2], initial_tau, initial_coeffs, lower[2:]]
    policy_scale = np.r_[control_span[:2], tau_bounds[1] - tau_bounds[0],
                         coefficient_scales, control_span[2:]]


def pack_policies(controls, controller_tau, controller_coeffs):
    """Include the controller model in the archive only for the original law."""
    controls = np.atleast_2d(controls)
    if use_affine_feedforward:
        return controls
    return np.column_stack([controls[:, :2], np.full(len(controls), controller_tau),
                            np.tile(controller_coeffs, (len(controls), 1)), controls[:, 2:]])


def new_candidates(lo, hi, generator):
    points = generator.uniform(lo, hi, size=(n_candidates, n_controls))
    kp_lo, ki_lo = lo[pi_columns]
    kp_hi, ki_hi = hi[pi_columns]
    points[:4, pi_columns] = [(kp_lo, ki_lo), (kp_lo, ki_hi),
                              (kp_hi, ki_lo), (kp_hi, ki_hi)]
    # Sample both boundaries of each control, including kappa, zeta and optional R.
    for j in range(n_controls):
        start = 4 + 8 * j
        points[start:start + 4, j] = lo[j]
        points[start + 4:start + 8, j] = hi[j]
    return points


def twin_costs(policies, tau, coefficients, feedforward, seed_id=0):
    if not use_twin_noise:
        return score(episode(policies, tau, coefficients, fan, feedforward))
    # Reuse the same traces across policies, trials and twin models within each seed.
    costs = [score(episode(policies, tau, coefficients, fan, feedforward,
                           noise_seed=[seed_id, 4, repeat], shared_noise=True))
             for repeat in range(N_MC)]
    return np.mean(costs, axis=0)


def learn_ard(controller_tau, controller_coeffs, tau, coefficients, feedforward, seed_id=0):
    # Reuse the same full-domain design at each refit.
    controls = new_candidates(lower, upper, np.random.default_rng(8))
    policies = pack_policies(controls, controller_tau, controller_coeffs)
    virtual_scores = twin_costs(policies, tau, coefficients, feedforward, seed_id)
    unit_controls = (controls - lower) / control_span
    gp = GaussianProcessRegressor(
        kernel=Matern(np.full(n_controls, initial_length_scale), length_scale_bounds=ard_length_bounds, nu=2.5),
        alpha=alpha_gp, normalize_y=True)
    gp.fit(unit_controls, virtual_scores)
    center = unit_controls[np.argmin(virtual_scores + gain_penalty(policies))]
    return center, gp.kernel_.length_scale


def ard_region(center, length_scales, expansion, incumbent):
    base_width = np.minimum(ard_width_multiplier * length_scales, ard_max_half_width)
    width = np.minimum(expansion * base_width, 1.)
    lower_face, upper_face = center - width, center + width
    near_lower = (lower_face > 0.) & (incumbent <= lower_face + ard_face_margin * width)
    near_upper = (upper_face < 1.) & (incumbent >= upper_face - ard_face_margin * width)
    expansion = np.where(near_lower | near_upper, 2. * expansion, expansion)
    width = np.minimum(expansion * base_width, 1.)
    lo = lower + np.maximum(center - width, 0.) * control_span
    hi = lower + np.minimum(center + width, 1.) * control_span
    return lo, hi, expansion


def fit_surrogate(mode, policies, measured_scores, training_twin_scores, ard_lengths):
    training_inputs = (policies - policy_offset) / policy_scale
    if mode == GP_ONLY:
        gp = GaussianProcessRegressor(kernel=Matern(np.full(n_controls, initial_length_scale), nu=2.5),
                                      alpha=alpha_gp, optimizer=None, normalize_y=True)
        gp.fit(training_inputs[:, control_columns], measured_scores)

        def predict(points, _virtual_scores):
            inputs = (points - policy_offset) / policy_scale
            return gp.predict(inputs[:, control_columns], return_std=True)

        return predict, np.full(3, np.nan)

    if mode == TWIN_ONLY:
        def predict(_points, virtual_scores):
            return np.asarray(virtual_scores), np.zeros(len(virtual_scores))

        return predict, np.full(3, np.nan)

    length_scales = np.full(len(policy_scale), initial_length_scale)
    length_scales[control_columns] = ard_lengths
    predict_components, hyperparameters = fit_calibrated_gp(
        training_inputs, measured_scores, training_twin_scores,
        length_scales, alpha_gp, gp_likelihood_steps)

    def predict(points, virtual_scores):
        inputs = (points - policy_offset) / policy_scale
        twin_trend, correction, std = predict_components(inputs, virtual_scores)
        return twin_trend + correction, std

    return predict, hyperparameters


def fit_and_validate(episodes, free_angles, tau, coefficients, return_scale):
    """Fit on odd trials, then compare both twins on exactly the same even trials."""
    training_angles, validation_angles = free_angles[::2], free_angles[1::2]
    training_lift = episodes[::2, :, 0]
    validation_lift = episodes[1::2, :, 0]
    fit = minimize_scalar(
        lambda value: fit_polar(value, training_angles, training_lift, return_scale)[1],
        bounds=tau_bounds, method='bounded')
    fitted, _ = fit_polar(fit.x, training_angles, training_lift, return_scale)
    old_mse, old_return = replay_losses(tau, coefficients, validation_angles, validation_lift, return_scale)
    new_mse, new_return = replay_losses(fit.x, fitted, validation_angles, validation_lift, return_scale)
    old_loss = old_mse + assimilation_return_weight * old_return
    new_loss = new_mse + assimilation_return_weight * new_return
    positive_slope = np.all(fitted[1] + fitted[3] * duties[[0, -1]] > 0.)
    accepted = new_loss < old_loss - accept_margin and positive_slope
    return fit.x, fitted, accepted, (old_loss, new_loss), (np.sqrt(old_mse), np.sqrt(new_mse))


def diagnostic_rmse(tau, coefficients, replay, lift):
    matrix = replay_matrix(tau, validation_fan, replay)
    return np.sqrt(np.mean((matrix @ coefficients - lift)**2))


# %% Paired initial controls, candidate draws and plant noise
baseline_controls = baseline_gains
if use_affine_feedforward:
    baseline_controls = np.r_[baseline_kappa, baseline_zeta_deg, baseline_controls]
if optimize_r:
    baseline_controls = np.r_[baseline_controls, np.log10(np.clip(lqr_pulse_weight, *r_bounds))]
kp_plot = np.linspace(*gain_bounds[0], plot_points)
ki_plot = np.linspace(*gain_bounds[1], plot_points)
plot_gains = np.array([(kp, ki) for kp in kp_plot for ki in ki_plot])
initial_controls = np.empty((n_seeds, n_initial, n_controls))
initial_coeffs_by_seed = np.tile(initial_coeffs, (n_seeds, 1))
candidate_pools = np.full((n_seeds, n_trials, n_candidates, n_controls), np.nan)
shape = (n_seeds, n_modes, n_trials)
proposal_lower = np.full((*shape, n_controls), np.nan)
proposal_upper = np.full_like(proposal_lower, np.nan)
selected_policies = np.empty((*shape, len(policy_offset)))
incumbent_policies = np.empty_like(selected_policies)
incumbent_trials = np.empty(shape, dtype=int)
measured_costs = np.empty(shape)
objective_scores = np.empty(shape)
incumbent_costs = np.empty(shape)
training_rmse = np.empty(shape)
validation_costs = np.empty(shape)
validation_rmse = np.empty(shape)
trial_taus = np.empty(shape)
trial_coeffs = np.empty((*shape, 4))
model_taus = np.empty(shape)
model_coeffs = np.empty_like(trial_coeffs)
ei_history = np.full((*shape, n_candidates), np.nan)
candidate_twin_scores = np.full_like(ei_history, np.nan)
gp_hyperparameters = np.full((*shape, 3), np.nan)
ard_history = np.full((*shape, n_controls), np.nan)
records = np.empty((*shape, time.size, 8))
validation_records = np.empty((n_seeds, n_modes, time.size, 8))
diagnostics = np.empty((n_seeds, time.size, 8))
replay_rmse = np.full(shape, np.nan)
surrogate_mean = np.empty((n_seeds, n_modes, len(plot_gains)))
surrogate_std = np.empty_like(surrogate_mean)
update_shape = (n_seeds, n_modes, len(update_trials))
assimilation_validation_losses = np.full((*update_shape, 2), np.nan)
assimilation_accepted = np.zeros(update_shape, dtype=bool)
assimilation_scales = np.ones((n_seeds, n_modes))
updates, coefficient_fits = [], []

for seed in range(n_seeds):
    seed_id = first_seed + seed
    # Draw once for all twin methods, independently of the candidate and noise streams.
    if randomize_initial_coeffs:
        model_rng = np.random.default_rng([seed_id, 5])
        while True:
            candidate = initial_coeffs + model_rng.uniform(-initial_coeff_half_widths, initial_coeff_half_widths)
            if np.all(candidate[1] + candidate[3] * duties[[0, -1]] > 0.):
                initial_coeffs_by_seed[seed] = candidate
                break

    rng = np.random.default_rng(7 + seed_id)
    initial_controls[seed] = np.vstack([baseline_controls,
        rng.uniform(lower, upper, size=(n_initial - 1, n_controls))])
    for trial in range(n_initial, n_trials):
        candidate_pools[seed, trial] = new_candidates(lower, upper, rng)

    # This fixed episode is never used for fitting, acceptance or policy selection.
    diagnostic_policy = pack_policies(initial_controls[seed, 1], initial_tau, initial_coeffs)
    diagnostic = episode(diagnostic_policy, plant_tau, None, validation_fan, use_affine_feedforward,
                         plant=True, gust=validation_gust, noise_seed=[seed_id, 2])[0]
    diagnostics[seed] = diagnostic
    diagnostic_angles = replay_angles(diagnostic[:, 5])

    for mode, name in enumerate(names):
        feedforward = feedforward_by_mode[mode]
        adaptive = mode in adaptive_modes
        ard_active = use_ard and mode in (FIXED_GP, RT)
        starting_coeffs = initial_coeffs_by_seed[seed] if mode in twin_modes else initial_coeffs
        tau, coefficients = initial_tau, starting_coeffs.copy()
        controller_tau = initial_tau
        controller_coeffs = initial_coeffs.copy() if use_affine_feedforward else starting_coeffs.copy()
        ard_center = None
        ard_lengths = np.full(n_controls, initial_length_scale)
        ard_expansion = np.ones(n_controls)
        free_angles = []
        virtual_costs = np.zeros(n_trials)
        return_scale = 1.
        if mode in twin_modes:
            replay_error = diagnostic_rmse(tau, coefficients, diagnostic_angles, diagnostic[:, 0])

        for trial in range(n_trials):
            idx = (seed, mode, trial)
            trial_taus[idx], trial_coeffs[idx] = tau, coefficients
            if trial < n_initial:
                policy = pack_policies(initial_controls[seed, trial], controller_tau, controller_coeffs)[0]
                if mode != GP_ONLY:
                    virtual_costs[trial] = twin_costs([policy], tau, coefficients, feedforward, seed_id)[0]
            else:
                # The previous trial's posterior already includes any accepted twin update.
                lo, hi = lower, upper
                candidates = candidate_pools[seed, trial]
                if ard_center is not None:
                    unit = (archive[posterior_best, control_columns] - lower) / control_span
                    lo, hi, ard_expansion = ard_region(ard_center, ard_lengths, ard_expansion, unit)
                    candidates = lo + (candidates - lower) / control_span * (hi - lo)
                proposal_lower[idx], proposal_upper[idx] = lo, hi
                proposals = pack_policies(candidates, controller_tau, controller_coeffs)
                virtual = np.zeros(n_candidates)
                if mode != GP_ONLY:
                    virtual = twin_costs(proposals, tau, coefficients, feedforward, seed_id)
                    candidate_twin_scores[idx] = virtual
                mean, std = predict(proposals, virtual)
                predicted_objective = mean + gain_penalty(proposals)
                if mode == TWIN_ONLY:
                    acquisition = -predicted_objective
                else:
                    improvement = archive_objective[posterior_best] - predicted_objective
                    std = np.maximum(std, 1e-12)
                    z = improvement / std
                    acquisition = improvement * norm.cdf(z) + std * norm.pdf(z)
                repeated = np.any(np.all(np.isclose(proposals[:, None, :],
                    archive[None, :, :], rtol=0., atol=1e-10), axis=2), axis=1)
                acquisition[repeated] = -np.inf
                index = int(np.argmax(acquisition))
                policy, virtual_costs[trial] = proposals[index], virtual[index]
                if mode != TWIN_ONLY:
                    ei_history[idx] = acquisition

            record = episode(policy, plant_tau, None, fan, feedforward, plant=True,
                             gust=training_gust, noise_seed=[seed_id, 0, trial])[0]
            selected_policies[idx] = policy
            records[idx] = record
            measured_costs[idx] = score(record)
            objective_scores[idx] = measured_costs[idx] + gain_penalty(policy)
            n = trial + 1
            archive = selected_policies[seed, mode, :n]
            costs = measured_costs[seed, mode, :n]
            if adaptive:
                free_angles.append(replay_angles(record[:, 5]))

            accepted = False
            if adaptive and n in update_trials:
                pos = (seed, mode, update_trials.index(n))
                if assimilation_return_weight and n == update_trials[0]:
                    return_scale = max(float(np.sqrt(np.mean(costs**2))), 1e-6)
                    assimilation_scales[seed, mode] = return_scale
                proposed_tau, fitted, accepted, losses, rmses = fit_and_validate(
                    records[seed, mode, :n], free_angles, tau, coefficients, return_scale)
                assimilation_validation_losses[pos] = losses
                assimilation_accepted[pos] = accepted
                previous_tau = tau
                if accepted:
                    tau, coefficients = proposed_tau, fitted.copy()
                    # The continuous search also records the model parameters as GP
                    # inputs when the PI controller runs without feedforward.
                    if update_feedforward:
                        controller_tau, controller_coeffs = tau, coefficients
                    # Re-evaluate the original policies on the updated prediction model.
                    virtual_costs[:n] = twin_costs(archive, tau, coefficients, feedforward, seed_id)
                    replay_error = diagnostic_rmse(tau, coefficients, diagnostic_angles, diagnostic[:, 0])
                updates.append([seed_id, n, previous_tau, proposed_tau, tau, *rmses, mode])
                coefficient_fits.append(fitted)
                print(f'Seed {seed_id}  {name}  trial {n}  tau={tau:.3f} s  '
                      f'validation loss {losses[0]:.2f} -> {losses[1]:.2f}  accepted={accepted}', flush=True)
            model_taus[idx], model_coeffs[idx] = tau, coefficients
            if mode in twin_modes:
                replay_rmse[idx] = replay_error

            if ard_active and (n == n_initial or (n > n_initial and accepted)):
                ard_center, ard_lengths = learn_ard(
                    controller_tau, controller_coeffs, tau, coefficients, feedforward, seed_id)
            if ard_active:
                ard_history[idx] = ard_lengths

            # Before the initial design is complete there is no fitted surrogate yet.
            if n >= n_initial:
                predict, gp_hyperparameters[idx] = fit_surrogate(
                    mode, archive, costs, virtual_costs[:n], ard_lengths)
                archive_mean, _ = predict(archive, virtual_costs[:n])
                archive_objective = archive_mean + gain_penalty(archive)
                posterior_best = int(np.argmin(archive_objective))
            if n < n_initial or best_section == 'greedy':
                best_trial = int(np.argmin(objective_scores[seed, mode, :n]))
            else:
                best_trial = posterior_best
            incumbent_policies[idx] = archive[best_trial]
            incumbent_trials[idx] = best_trial
            incumbent_costs[idx] = costs[best_trial]
            training_rmse[idx] = np.sqrt(np.mean((records[seed, mode, best_trial, :, 0] - reference)**2))

        # Validate each distinct selected controller once per shared noise realization.
        chosen, inverse = np.unique(incumbent_trials[seed, mode], return_inverse=True)
        test_policies = archive[chosen]
        validation_costs[seed, mode] = 0.
        validation_mse = np.zeros(n_trials)
        for repeat in range(validation_repeats):
            validation = episode(test_policies, plant_tau, None, validation_fan, feedforward,
                                 plant=True, gust=validation_gust, noise_seed=[seed_id, 1, repeat],
                                 shared_noise=True)
            validation_costs[seed, mode] += score(validation)[inverse] / validation_repeats
            validation_mse += np.mean((validation[..., 0] - reference)**2, axis=1)[inverse] / validation_repeats
            if repeat == 0:
                validation_records[seed, mode] = validation[inverse[-1]]
        validation_rmse[seed, mode] = np.sqrt(validation_mse)

        # Hold the other parameters at the selected policy's values for the Kp–Ki slice.
        plot_controls = np.tile(archive[best_trial, control_columns], (len(plot_gains), 1))
        plot_controls[:, pi_columns] = plot_gains
        plot_policies = pack_policies(plot_controls, controller_tau, controller_coeffs)
        virtual = np.zeros(len(plot_gains))
        if mode != GP_ONLY:
            virtual = twin_costs(plot_policies, tau, coefficients, feedforward, seed_id)
        surrogate_mean[seed, mode], surrogate_std[seed, mode] = predict(plot_policies, virtual)
        print(f'Seed {seed_id:2d}  {name:24s} training={training_rmse[seed, mode, -1]:.3f} gf  '
              f'validation={validation_rmse[seed, mode, -1]:.3f} gf', flush=True)


# %% Save all methods in the same order as names
policy_columns = control_names.copy()
if use_affine_feedforward:
    controller_tau_history = np.full(shape, initial_tau)
    controller_coeff_history = np.broadcast_to(initial_coeffs, (*shape, 4))
else:
    policy_columns[2:2] = ['controller_tau', 'controller_a0', 'controller_a1',
                           'controller_a2', 'controller_a3']
    controller_tau_history = selected_policies[..., 2]
    controller_coeff_history = selected_policies[..., 3:7]
best_trials = incumbent_trials[:, :, -1]
best_controller_tau = np.take_along_axis(controller_tau_history, best_trials[..., None], axis=2)[..., 0]

# Keep the search coordinates in the policies and report the tuned parameters in physical units.
parameter_names = control_names.copy()
selected_parameters = selected_policies[..., control_columns].copy()
incumbent_parameters = incumbent_policies[..., control_columns].copy()
if optimize_r:
    parameter_names[-1] = 'R'
    selected_parameters[..., -1] = policy_r(selected_policies)
    incumbent_parameters[..., -1] = policy_r(incumbent_policies)
best_parameters = incumbent_parameters[:, :, -1]

np.savez_compressed(folder / 'benchmark.npz', names=names, gain_bounds=gain_bounds,
    initial_gains=initial_controls[..., pi_columns], initial_controls=initial_controls,
    use_affine_feedforward=use_affine_feedforward, control_names=control_names, control_columns=control_columns,
    parameter_names=parameter_names, selected_parameters=selected_parameters,
    incumbent_parameters=incumbent_parameters, best_parameters=best_parameters,
    candidate_pools=candidate_pools, proposal_lower=proposal_lower, proposal_upper=proposal_upper,
    selected_policies=selected_policies, selected_gains=selected_policies[..., pi_columns],
    selected_r=policy_r(selected_policies), incumbent_r=policy_r(incumbent_policies),
    incumbent_policies=incumbent_policies, incumbent_gains=incumbent_policies[..., pi_columns],
    incumbent_trials=incumbent_trials, measured_costs=measured_costs,
    objective_scores=objective_scores, best_section=best_section,
    incumbent_costs=incumbent_costs, validation_costs=validation_costs,
    training_rmse=training_rmse, validation_rmse=validation_rmse,
    trial_taus=trial_taus, trial_coeffs=trial_coeffs,
    model_taus=model_taus, model_coeffs=model_coeffs,
    controller_tau_history=controller_tau_history, controller_coeff_history=controller_coeff_history,
    tau_updates=np.asarray(updates).reshape(-1, 8), coefficient_fits=np.asarray(coefficient_fits).reshape(-1, 4),
    tau_update_columns=['seed', 'trial', 'previous_tau', 'proposed_tau', 'retained_tau',
                        'old_rmse', 'proposed_rmse', 'mode'],
    update_trials=update_trials, tau_bounds=tau_bounds, accept_margin=accept_margin,
    assimilation_return_weight=assimilation_return_weight, assimilation_return_scale=assimilation_scales,
    assimilation_validation_losses=assimilation_validation_losses, assimilation_accepted=assimilation_accepted,
    polar_ridge_alpha=polar_ridge_alpha, polar_scaling=polar_scaling,
    expected_improvement=ei_history, candidate_twin_scores=candidate_twin_scores,
    alpha_gp=alpha_gp, gp_likelihood_steps=gp_likelihood_steps, gp_hyperparameter_history=gp_hyperparameters,
    gp_hyperparameter_names=['signal_std', 'length_multiplier', 'episode_noise_std'],
    use_ard=use_ard, ard_length_history=ard_history, initial_length_scale=initial_length_scale,
    ard_length_bounds=ard_length_bounds, ard_width_multiplier=ard_width_multiplier,
    ard_max_half_width=ard_max_half_width, ard_face_margin=ard_face_margin,
    records=records, validation_records=validation_records, diagnostics=diagnostics,
    validation_repeats=validation_repeats, validation_record_repeat=0,
    replay_rmse=replay_rmse, surrogate_mean=surrogate_mean, surrogate_std=surrogate_std,
    plot_gains=plot_gains, time=time, reference=reference, fan=fan, validation_fan=validation_fan,
    plant_tau=plant_tau, initial_tau=initial_tau, initial_coeffs=initial_coeffs,
    initial_coeffs_by_seed=initial_coeffs_by_seed, randomize_initial_coeffs=randomize_initial_coeffs,
    initial_coeff_half_widths=initial_coeff_half_widths,
    plant_lift_scale=plant_lift_scale, theta=theta, mu=mu, sigma=sigma, measurement_std=measurement_std,
    n_seeds=n_seeds, n_initial=n_initial, n_trials=n_trials, n_candidates=n_candidates,
    first_seed=first_seed, plot_seed=plot_seed, model_feedforward=model_feedforward,
    feedforward_by_mode=feedforward_by_mode, update_feedforward=update_feedforward,
    policy_offset=policy_offset, policy_scale=policy_scale, policy_columns=policy_columns,
    reference_case=reference_case, training_case=training_case, validation_case=validation_case,
    gust_amplitude=gust_amplitude, training_gust=training_gust, validation_gust=validation_gust,
    alpha_cost=alpha_cost, pulse_switch_weight=pulse_switch_weight, gain_edge_weight=gain_edge_weight,
    gain_edge_widths=gain_edge_widths, optimize_r=optimize_r, lqr_pulse_weight=lqr_pulse_weight,
    r_bounds=r_bounds, search_bounds=search_bounds, initial_state=initial_state,
    dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt, motor_step=motor_step, angle_limit=angle_limit,
    max_pulses=max_pulses, noise_model='Independent Gaussian')

# %% Mean learning curves, with one standard error across seeds
def band(axis, values, label, color=None):
    mean = values.mean(axis=0)
    error = values.std(axis=0, ddof=1) / np.sqrt(n_seeds) if n_seeds > 1 else np.zeros(n_trials)
    trials = np.arange(1, n_trials + 1)
    line, = axis.plot(trials, mean, label=label, color=color)
    axis.fill_between(trials, mean - error, mean + error, color=line.get_color(), alpha=0.15)


fig, ax = plt.subplots(2, 2, figsize=(11, 8))
for mode, name in enumerate(names):
    band(ax[0, 0], training_rmse[:, mode], name)
    band(ax[0, 1], validation_rmse[:, mode], name)
for mode in adaptive_modes:
    band(ax[1, 0], model_taus[:, mode], names[mode], f'C{mode}')
ax[1, 0].axhline(initial_tau, color='C1', linestyle='--', label='Fixed twin')
ax[1, 0].axhline(plant_tau, color='k', linestyle=':', label='Plant value')
for mode in twin_modes:
    band(ax[1, 1], replay_rmse[:, mode], names[mode], f'C{mode}')
for axis, title, ylabel in zip(ax.flat,
    ['Selected policy on training', 'Selected policy on validation', 'Identified fan time constant',
     'Free replay on a separate reporting episode'],
    ['Lift RMSE (gf)', 'Lift RMSE (gf)', 'Time constant (s)', 'Prediction RMSE (gf)']):
    axis.set_title(title)
    axis.set_xlabel('Plant search trials')
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(folder / 'benchmark.png', dpi=150)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for mode, name in enumerate(names):
    band(ax[0], incumbent_costs[:, mode], name)
    band(ax[1], validation_costs[:, mode], name)
for axis, profile in zip(ax, ['Training', 'Validation']):
    axis.set_title(f'{profile} cost of the selected policy')
    axis.set_xlabel('Plant search trials')
    axis.set_ylabel('Combined cost J')
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
fig.tight_layout()
fig.savefig(folder / 'benchmark_cost.png', dpi=150)

fig, ax = plt.subplots(n_modes, 2, figsize=(13, 11), sharex=True, sharey=True)
for mode, name in enumerate(names):
    policy = incumbent_policies[plot_seed, mode, -1]
    best_trial = incumbent_trials[plot_seed, mode, -1]
    kp, ki = policy[pi_columns]
    policy_label = f'Kp={kp:.3f}, Ki={ki:.3f}, R={float(policy_r(policy)):.3g}'
    if use_affine_feedforward:
        policy_label = f'κ={policy[0]:.3f}, ζ={policy[1]:.3f}°, {policy_label}'
    for column, (history, profile) in enumerate([
        (records[plot_seed, mode, best_trial], 'Training'),
        (validation_records[plot_seed, mode], 'Validation')]):
        ax[mode, column].plot(time, reference, 'k--', label='Reference')
        ax[mode, column].plot(time, history[:, 0], color=f'C{mode}', label='Lift')
        ax[mode, column].set_title(f'{name} | {profile}\n{policy_label}', fontsize=10)
        ax[mode, column].set_ylabel('Lift (gf)')
        ax[mode, column].grid(True, alpha=0.3)
        ax[mode, column].legend(fontsize=8)
for axis in ax[-1]:
    axis.set_xlabel('Time (s)')
fig.suptitle(f'Selected controllers for seed {first_seed + plot_seed} (first validation repeat)')
fig.tight_layout()
fig.savefig(folder / 'benchmark_lift.png', dpi=150)

trials = np.arange(1, n_trials + 1)
parameter_labels = {'kappa': 'κ', 'zeta_deg': 'ζ (deg)'}
fig, ax = plt.subplots(n_controls, n_modes, figsize=(15, 3 * n_controls), sharex=True, sharey='row')
for mode, name in enumerate(names):
    for row, parameter in enumerate(parameter_names):
        axis = ax[row, mode]
        tested_values = selected_parameters[plot_seed, mode, :, row]
        chosen_values = incumbent_parameters[plot_seed, mode, :, row]
        if parameter == 'R':
            axis.set_yscale('log')
        axis.step(trials, tested_values, where='post', color='0.6', linestyle=':', marker='.', label='Tested')
        axis.step(trials, chosen_values, where='post', color=f'C{mode}', label='Selected')
        axis.set_ylabel(parameter_labels.get(parameter, parameter))
        axis.set_xticks(np.unique(np.r_[1, np.arange(10, n_trials, 10), n_trials]))
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    ax[0, mode].set_title(name)
    ax[-1, mode].set_xlabel('Plant search trials')
fig.suptitle(f'Controller parameters for seed {first_seed + plot_seed}')
fig.tight_layout()
fig.savefig(folder / 'benchmark_gains.png', dpi=150)

fig, ax = plt.subplots(1, n_modes, figsize=(17, 4.5), sharex=True, sharey=True, layout='constrained')
for mode, name in enumerate(names):
    mean = surrogate_mean[plot_seed, mode]
    image = ax[mode].pcolormesh(kp_plot, ki_plot, mean.reshape(plot_points, plot_points).T,
                              shading='nearest', cmap='viridis')
    tested = selected_policies[plot_seed, mode]
    gains = tested[:, pi_columns]
    policy = incumbent_policies[plot_seed, mode, -1]
    slice_label = f'R={float(policy_r(policy)):.3g}'
    if use_affine_feedforward:
        slice_label = f'κ={policy[0]:.3f}, ζ={policy[1]:.3f}°, {slice_label}'
        label = 'Tested gains (all κ, ζ and R)' if optimize_r else 'Tested gains (all κ and ζ)'
        ax[mode].scatter(*gains.T, c='white', edgecolors='black', s=30, label=label)
        ax[mode].scatter(*policy[pi_columns], c='gold', edgecolors='black', marker='*',
                         s=130, label='Selected gains')
    else:
        final_controller = np.r_[model_taus[plot_seed, mode, -1], model_coeffs[plot_seed, mode, -1]]
        if not update_feedforward:
            final_controller = np.r_[initial_tau, trial_coeffs[plot_seed, mode, 0]]
        current = np.all(np.isclose(tested[:, 2:7], final_controller, rtol=0., atol=1e-10), axis=1)
        if np.any(~current):
            ax[mode].scatter(*gains[~current].T, marker='x', c='gray', s=30, label='Tested with earlier model')
        ax[mode].scatter(*gains[current].T, c='white', edgecolors='black',
                         s=30, label='Tested with current model' if mode in adaptive_modes else 'Tested')
    ax[mode].scatter(*plot_gains[int(np.argmin(mean))], c='red', edgecolors='black',
                     marker='*', s=130, label='Lowest predicted cost on grid')
    ax[mode].set_title(f'{name}\n{slice_label}', fontsize=10)
    ax[mode].set_xlabel('Kp')
    ax[mode].legend(fontsize=7)
    fig.colorbar(image, ax=ax[mode], label='Surrogate mean cost J')
ax[0].set_ylabel('Ki')
fig.suptitle(f'Final surrogate slices for seed {first_seed + plot_seed} (separate colour scales)')
fig.savefig(folder / 'benchmark_surrogate.png', dpi=150)

fig, ax = plt.subplots(n_modes, 1, figsize=(10, 10), sharex=True)
for mode, name in enumerate(names):
    history = validation_records[plot_seed, mode]
    ax[mode].plot(time, validation_fan, 'k--', label='Command')
    ax[mode].plot(time, history[:, 6], label='Actual fan')
    if feedforward_by_mode[mode]:
        controller_tau = best_controller_tau[plot_seed, mode]
        ax[mode].plot(time, history[:, 7],
                      label=f'Selected controller estimate (tau={controller_tau:.3f} s)')
    if mode in twin_modes:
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
fig.savefig(folder / 'benchmark_fan.png', dpi=150)

fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
for j, axis in enumerate(ax.flat):
    for mode in twin_modes:
        band(axis, model_coeffs[:, mode, :, j], names[mode], f'C{mode}')
    axis.set_ylabel(f'a{j}')
    axis.set_xlabel('Plant search trials')
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
fig.suptitle('Bilinear polar coefficients (alpha in rad, duty in percent)')
fig.tight_layout()
fig.savefig(folder / 'benchmark_coefficients.png', dpi=150)

fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for axis, duty in zip(ax, [duties[0], duties[len(duties)//2], duties[-1]]):
    axis.plot(np.rad2deg(angles), [plant_lift(a, duty) for a in angles], 'k.-', label='Calibration')
    axis.plot(np.rad2deg(angles), twin_lift(angles, duty, initial_coeffs_by_seed[plot_seed]),
              'C1--', label='Fixed twin')
    for mode in adaptive_modes:
        final_coeffs = model_coeffs[plot_seed, mode, -1]
        axis.plot(np.rad2deg(angles), twin_lift(angles, duty, final_coeffs), color=f'C{mode}', label=names[mode])
    axis.set_title(f'Duty {duty:g}%')
    axis.set_xlabel('Angle (deg)')
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
ax[0].set_ylabel('Lift (gf)')
fig.suptitle(f'Polar comparison for seed {first_seed + plot_seed}')
fig.tight_layout()
fig.savefig(folder / 'benchmark_polar.png', dpi=150)

for mode, name in enumerate(names):
    print(f'{name:24s}: mean final training RMSE={training_rmse[:, mode, -1].mean():.3f} gf, '
          f'validation RMSE={validation_rmse[:, mode, -1].mean():.3f} gf')


# %% Held-out assimilation at each update, paired on the same validation episodes
if update_trials:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout='constrained')
    for axis, mode in zip(axes, adaptive_modes):
        old, proposed = assimilation_validation_losses[:, mode].transpose(2, 0, 1)
        retained = np.where(assimilation_accepted[:, mode], proposed, old)
        axis.plot(update_trials, old.mean(axis=0), 'o--', label='Before update')
        axis.plot(update_trials, retained.mean(axis=0), 'o-', label='Retained twin')
        axis.set(title=names[mode], xlabel='Plant search trials', xticks=update_trials)
        axis.grid(True, alpha=0.3)
        axis.legend()
    axes[0].set_ylabel('Mean held-out assimilation loss')
    fig.savefig(folder / 'benchmark_assimilation.png', dpi=150)

fig, ax = plt.subplots(figsize=(11, 8))
for mode, name in enumerate(names):
    band(ax, training_rmse[:, mode], name)
ax.set(xlabel='Plant search trials', ylabel='Training lift RMSE (gf)')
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
            plant_tau, None, test_fans[case], feedforward_by_mode[mode],
            plant=True, noise_seed=[first_seed, 3, case],
            lift_command=test_references[case], start_state=test_initial_states[case])
    print(f'Unseen test {case + 1:2d}/{n_tests}: {test_names[case]}', flush=True)

# Standard deviation is that of the tracking error, not the varying lift itself.
test_errors = test_histories[..., 0] - test_references[:, None, None, :]
test_mse = np.mean(test_errors**2, axis=-1)
test_rmse = np.sqrt(test_mse)
test_error_std = np.std(test_errors, axis=-1)
test_bias = np.mean(test_errors, axis=-1)
# Paired improvements of reinforcement twinning relative to every other method.
comparison_modes = [mode for mode in range(n_modes) if mode != RT]
comparison_mse = test_mse[..., comparison_modes]
test_mse_reduction = comparison_mse - test_mse[..., RT, None]
test_improvement_pct = 100. * test_mse_reduction / comparison_mse
test_mean_mse = test_mse.mean(axis=(0, 1))
comparison_means = test_mean_mse[comparison_modes]
test_overall_improvement_pct = 100. * (comparison_means - test_mean_mse[RT]) / comparison_means
np.savez_compressed(folder / 'benchmark_tests.npz', names=names, test_names=test_names,
    time=time, references=test_references, fan_commands=test_fans, histories=test_histories,
    initial_states=test_initial_states, policies=incumbent_policies[:, :, -1],
    use_affine_feedforward=use_affine_feedforward, initial_tau=initial_tau, initial_coeffs=initial_coeffs,
    initial_coeffs_by_seed=initial_coeffs_by_seed, randomize_initial_coeffs=randomize_initial_coeffs,
    initial_coeff_half_widths=initial_coeff_half_widths,
    parameter_names=parameter_names, best_parameters=best_parameters, controller_tau=best_controller_tau,
    seed_ids=np.arange(first_seed, first_seed + n_seeds), comparison_modes=comparison_modes,
    comparison_names=np.array(names)[comparison_modes], rt_mode=RT, best_section=best_section,
    selected_r=policy_r(incumbent_policies[:, :, -1]), policy_columns=policy_columns,
    optimize_r=optimize_r, lqr_pulse_weight=lqr_pulse_weight, measurement_std=measurement_std,
    feedforward_by_mode=feedforward_by_mode,
    mse=test_mse, rmse=test_rmse, error_std=test_error_std, bias=test_bias,
    mse_reduction=test_mse_reduction, improvement_pct=test_improvement_pct,
    overall_improvement_pct=test_overall_improvement_pct,
    plant_tau=plant_tau, plant_lift_scale=plant_lift_scale, theta=theta, mu=mu, sigma=sigma,
    dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt, angle_limit=angle_limit,
    model_feedforward=model_feedforward, update_feedforward=update_feedforward,
    noise_seed_prefix=[first_seed, 3])

with open(folder / 'benchmark_tests.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    # R is reported separately even when fixed.
    csv_parameters = parameter_names[:-1] if optimize_r else parameter_names
    writer.writerow(['test', 'profile', 'seed', 'method', *csv_parameters, 'controller_tau_s',
                     'lift_MSE_gf2', 'lift_RMSE_gf', 'tracking_error_std_gf', 'bias_gf', 'R'])
    for case in range(n_tests):
        for seed in range(n_seeds):
            for mode, name in enumerate(names):
                writer.writerow([case + 1, test_names[case], first_seed + seed, name,
                    *best_parameters[seed, mode, :len(csv_parameters)], best_controller_tau[seed, mode],
                    test_mse[case, seed, mode],
                    test_rmse[case, seed, mode], test_error_std[case, seed, mode], test_bias[case, seed, mode],
                    float(policy_r(incumbent_policies[seed, mode, -1]))])

with open(folder / 'benchmark_test_summary.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['test', 'profile', 'method', 'episodes', 'mean_MSE_gf2',
        'MSE_std_across_episodes_gf2', 'mean_RMSE_gf', 'mean_tracking_error_std_gf',
        'tracking_error_std_across_episodes_gf', 'mean_bias_gf', 'RT_MSE_reduction_percent'])
    for case in range(n_tests + 1):
        mse = test_mse[case] if case < n_tests else test_mse.reshape(-1, n_modes)
        error_std = test_error_std[case] if case < n_tests else test_error_std.reshape(-1, n_modes)
        bias = test_bias[case] if case < n_tests else test_bias.reshape(-1, n_modes)
        mean_mse = mse.mean(axis=0)
        improvement = 100. * (mean_mse - mean_mse[RT]) / mean_mse
        label = test_names[case] if case < n_tests else 'All scenarios'
        for mode, name in enumerate(names):
            writer.writerow([case + 1 if case < n_tests else 'ALL', label, name, len(mse),
                mean_mse[mode], mse[:, mode].std(ddof=1) if len(mse) > 1 else 0.,
                np.sqrt(mse[:, mode]).mean(), error_std[:, mode].mean(),
                error_std[:, mode].std(ddof=1) if len(mse) > 1 else 0.,
                bias[:, mode].mean(), improvement[mode]])

print('\nUnseen tests: mean +/- SD across scenario/seed episodes', flush=True)
for mode, name in enumerate(names):
    print(f'{name:24s} MSE={test_mean_mse[mode]:.3f} +/- {test_mse[..., mode].std(ddof=1):.3f} gf^2; '
          f'error std={test_error_std[..., mode].mean():.3f} gf; '
          f'bias={test_bias[..., mode].mean():+.3f} gf', flush=True)
for j, mode in enumerate(comparison_modes):
    win_rate = 100. * np.mean(test_mse_reduction[..., j] > 0.)
    print(f'RT versus {names[mode]}: aggregate MSE reduction={test_overall_improvement_pct[j]:+.1f}%; '
          f'lower MSE in {win_rate:.0f}% of paired episodes', flush=True)

fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
cases = np.arange(1, n_tests + 1)
for mode, name in enumerate(names):
    for axis, values in zip(ax[:2], [test_mse, test_error_std]):
        spread = values[:, :, mode].std(axis=1, ddof=1) if n_seeds > 1 else np.zeros(n_tests)
        axis.errorbar(cases + 0.12 * (mode - (n_modes - 1) / 2), values[:, :, mode].mean(axis=1),
                      yerr=spread, marker='o', capsize=3, color=f'C{mode}', label=name)
for j, mode in enumerate(comparison_modes):
    improvement = test_improvement_pct[:, :, j]
    spread = improvement.std(axis=1, ddof=1) if n_seeds > 1 else np.zeros(n_tests)
    ax[2].errorbar(cases + 0.12 * (j - (len(comparison_modes) - 1) / 2), improvement.mean(axis=1), yerr=spread,
                  marker='o', capsize=3, color=f'C{mode}', label=f'RT versus {names[mode]}')
ax[0].set_ylabel('Lift MSE (gf squared)')
ax[1].set_ylabel('Tracking-error std (gf)')
ax[2].set_ylabel('Paired MSE reduction (%)')
ax[2].axhline(0., color='k', linestyle='--', linewidth=1)
ax[2].set_xlabel('Unseen test scenario')
ax[2].set_xticks(cases)
for axis in ax:
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize=8)
fig.suptitle(f'Ten unseen lift/gust profiles, mean +/- SD across {n_seeds} trained seeds')
fig.tight_layout()
fig.savefig(folder / 'benchmark_test_statistics.png', dpi=150)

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
fig.suptitle('Unseen scenarios: lift mean +/- SD across trained seeds, dotted grey = fan command')
fig.savefig(folder / 'benchmark_test_profiles.png', dpi=150)
plt.show()
