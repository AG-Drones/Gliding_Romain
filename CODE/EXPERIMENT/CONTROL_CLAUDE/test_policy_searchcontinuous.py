"""Continuous tuning of PI gains, optional affine feedforward and LQR weight."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys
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

plt.close('all')
# %% Settings

best_section = 'posterior' #greedy

dt, duration = 0.005, 15.
pi_dt, lqr_dt = 0.1, 0.005
baseline_gains = np.array([0., 0.])
#gain_bounds = np.array([[0., 10.], [0., 100.]])  # Rows: Kp bounds, Ki bounds
gain_bounds = np.array([[0., 3.], [0., 70.]])  # Rows: Kp bounds, Ki bounds
use_affine_feedforward = True  # True tunes kappa, zeta, Kp, Ki using the fixed initial inverse.
kappa_bounds = (0., 2.)
zeta_bounds_deg = (-5., 5.)
baseline_kappa, baseline_zeta_deg = 1., 0.  # Unmodified inverse
n_candidates, plot_points = 100, 15
n_initial, n_trials = 6, 50              # Search episodes, including initial trials

use_ard              = False                         # Learn relevance from twin rollouts in the model-based modes.
initial_length_scale = 0.3             # Default GP length scale and initial guess for ARD.
ard_length_bounds    = (0.03, 2.)         # Length scales in normalized control coordinates.
ard_width_multiplier = 2.
ard_max_half_width, ard_face_margin = 0.5, 0.2
alpha_gp = 0.5 #1e-4
gp_likelihood_steps = 2  # Eq. (23) / GLS iterations. Set to 0 for the fixed GP.

plant_tau, initial_tau = 2.6, 1.3
twin_tau = initial_tau                 # Prediction model, updated from recorded episodes
initial_coeffs = np.array([0., 100., 0.3, 5.])  # a0,a1,a2,a3; alpha in rad, duty in %
twin_coeffs = initial_coeffs.copy()     # Lift = a0 + a1*alpha + a2*duty + a3*duty*alpha
tau_bounds, accept_margin = (0.3, 5.), 1e-3

assimilation_return_weight = 0.  # Eq. (13) weight in the assimilation loss. Set to 0 to disable.
feedforward        = True
update_feedforward = True  # Deploy accepted twin updates in subsequent policies
if use_affine_feedforward:
    feedforward = True
    update_feedforward = False  # Only the prediction twin adapts.
polar_ridge_alpha          = 1.
polar_scaling      = 'minmax'                  # 'minmax', 'mean' (zero mean, unit std), or 'none'
coefficient_scales = np.array([40., 300., 2., 10.])
plant_lift_scale   = 1.
motor_step, angle_limit = np.deg2rad([0.225, 15.])
max_pulses = 1
optimize_r = True        # True adds R to either control law.
lqr_pulse_weight = 0.5 # 0.05     # Fixed R. With optimize_r=True the baseline is clipped to r_bounds.
r_bounds = (0.0001, 0.1)   # Positive R bounds for the log-scale search.
folder = Path(__file__).resolve().parent
polar_cost_benchmark = None  # Set to 'parametricStudyModel/benchmark.npz' for 95% CI bands.
time = np.arange(0., duration, dt)

# Cost weights
alpha_cost = 2.  # Balance pitch-command smoothness against lift tracking for the R=0 case.
pulse_switch_weight = 1.  # Weight on squared changes between LQR pulse commands.
gain_edge_weight = 0.  # Optional preference for nonzero gains.
gain_edge_widths = np.array([1., 5.])  # Kp and Ki values where the penalty fades to zero.

# Lift reference
reference = lift_reference(time,test_nb=1)
# Fan disturbances
fan            = fan_disturbance(time,test_nb=1)
validation_fan = fan_disturbance(time,test_nb=3)
# Wind seen by the wing, expressed as an offset to the effective fan duty.
gust_amplitude = 0.  # Duty percentage points. Set to 0 to disable.
training_gust = gust_amplitude * np.interp(
    time, [0., 4.8, 5.3, 8.6, 9.1, 10., 10.5, 13., 13.5], [0., 0., 1., 1., 0., 0., -1., -1., 0.])
validation_gust = gust_amplitude * np.interp(
    time, [0., 2.8, 3.2, 6., 6.5, 8.8, 9.3, 12.8, 13.3], [0., 0., -1., -1., 0., 0., 1., 1., 0.])

gp_only = False  # True for GP-only, False for the calibrated twin + GP
use_gp_correction = True  # False uses the affine twin to rank candidates.
comparison_output, run_seed = None, 0
if '--comparison-output' in sys.argv:
    parser = ArgumentParser()
    parser.add_argument('--comparison-output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--trials', type=int, default=n_trials)
    parser.add_argument('--twin-only', action='store_true')
    args = parser.parse_args()
    comparison_output, run_seed, n_trials = args.comparison_output, args.seed, args.trials
    gp_only, use_gp_correction = False, not args.twin_only

update_trials = tuple(range(6, n_trials-6, 6))  # Use () for a fixed-twin comparison.
if comparison_output is not None and (n_trials <= n_initial or not update_trials):
    parser.error('Use enough trials for the initial policies and at least one twin update.')
rng = np.random.default_rng(7 + run_seed)



ard_active  = use_ard and not gp_only



polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']

theta, mu, sigma = 1, 0., 10  # Keep the measurement noise level of this test.
measurement_std  = sigma / np.sqrt(2. * theta)
use_twin_noise = False  # True adds the same measurement noise model to the twin.
N_MC = 5  # Number of noisy twin rollouts per policy.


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


def episode(policies, response_tau, coefficients, fan_command, *, plant=False, gust=None,
            noise_seed=0, shared_noise=False):
    policies = np.atleast_2d(policies)
    count = len(policies)
    state = np.tile(initial_state, (count, 1))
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
                inverse_pitch = (reference[k] - a0 - a2 * estimated_fan) / (a1 + a3 * estimated_fan)
                nominal_pitch = kappa * inverse_pitch + zeta if use_affine_feedforward else inverse_pitch
                nominal_pitch = np.clip(nominal_pitch, -angle_limit, angle_limit)
            targets = np.array([controller.command(measured_lift[j], reference[k],
                pi_dt, angle_limit, nominal_pitch[j]) for j, controller in enumerate(controllers)])
        pulses = zero
        if k % lqr_steps == 0:
            # Same pulse rounding and limits as the benchmark LQR.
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


def twin_costs(policies):
    if gp_only:
        return np.zeros(len(policies))
    if not use_twin_noise:
        return score(episode(policies, twin_tau, twin_coeffs, fan))
    # Reuse the same traces across policies, trials and twin models within each seed.
    costs = [score(episode(policies, twin_tau, twin_coeffs, fan,
                           noise_seed=[run_seed, 4, repeat], shared_noise=True))
             for repeat in range(N_MC)]
    return np.mean(costs, axis=0)


def learn_ard(controller_tau, controller_coeffs):
    # Reuse the same full-domain design at each refit.
    controls = new_candidates(lower, upper, np.random.default_rng(8))
    policies = pack_policies(controls, controller_tau, controller_coeffs)
    virtual_scores = twin_costs(policies)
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


def fit_surrogate(policies, measured_scores, training_twin_scores, ard_lengths):
    training_inputs = (policies - policy_offset) / policy_scale
    if gp_only:
        gp = GaussianProcessRegressor(kernel=Matern(np.full(n_controls, initial_length_scale), nu=2.5),
                                      alpha=alpha_gp, optimizer=None, normalize_y=True)
        gp.fit(training_inputs[:, control_columns], measured_scores)

        def predict(points, _virtual_scores):
            inputs = (points - policy_offset) / policy_scale
            return gp.predict(inputs[:, control_columns], return_std=True)

        return predict, np.full(3, np.nan)

    if not use_gp_correction:
        trend = np.column_stack([np.ones(len(policies)), training_twin_scores])
        beta = np.linalg.lstsq(trend, measured_scores, rcond=None)[0]

        def predict(_points, virtual_scores):
            return beta[0] + beta[1] * np.asarray(virtual_scores), np.zeros(len(virtual_scores))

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


# %% Baseline and random initial policies
baseline_controls = baseline_gains
if use_affine_feedforward:
    baseline_controls = np.r_[baseline_kappa, baseline_zeta_deg, baseline_controls]
if optimize_r:
    baseline_controls = np.r_[baseline_controls, np.log10(np.clip(lqr_pulse_weight, *r_bounds))]
initial_controls = np.vstack([baseline_controls,
                              rng.uniform(lower, upper, size=(n_initial - 1, n_controls))])

# %% Plant trials selected from a fresh candidate pool at every iteration
selected_policies, measured_scores, episodes, twin_scores = [], [], [], []
objective_scores = []
free_angle_records = []
tau_trials, tau_history = [0], [twin_tau]
coefficient_history, coefficient_fits = [twin_coeffs.copy()], []
candidate_pools = np.full((n_trials, n_candidates, n_controls), np.nan)
proposal_lower = np.full((n_trials, n_controls), np.nan)
proposal_upper = np.full_like(proposal_lower, np.nan)
candidate_twin_scores = np.full((n_trials, n_candidates), np.nan)
ei_history = np.full((n_trials, n_candidates), np.nan)
gp_hyperparameter_history = np.full((n_trials, 3), np.nan)
trial_taus = np.zeros(n_trials)
trial_coeffs = np.zeros((n_trials, 4))
controller_tau, controller_coeffs = initial_tau, initial_coeffs
updates = []
assimilation_validation_losses, assimilation_accepted = [], []
assimilation_return_scale = 1.
ard_center = None  # The first ARD fit sets the center after the initial trials.
ard_lengths = np.full(n_controls, initial_length_scale)
ard_expansion = np.ones(n_controls)
ard_fit_trials, ard_length_history, ard_reference_history = [], [], []
for trial in range(n_trials):
    trial_taus[trial] = twin_tau
    trial_coeffs[trial] = twin_coeffs
    if trial < n_initial:
        policy = pack_policies(initial_controls[trial], controller_tau, controller_coeffs)[0]
        virtual_score = twin_costs([policy])[0]
    else:
        archive = np.asarray(selected_policies)
        predict, hyperparameters = fit_surrogate(archive, np.asarray(measured_scores), twin_scores, ard_lengths)
        gp_hyperparameter_history[trial] = hyperparameters
        archive_mean, _ = predict(archive, twin_scores)
        archive_objective = archive_mean + gain_penalty(archive)
        incumbent = int(np.argmin(archive_objective))

        lo, hi = lower, upper
        if ard_active and ard_center is not None:
            unit_incumbent = (archive[incumbent, control_columns] - lower) / control_span
            lo, hi, ard_expansion = ard_region(ard_center, ard_lengths, ard_expansion, unit_incumbent)
        candidates = new_candidates(lo, hi, rng)
        proposals = pack_policies(candidates, controller_tau, controller_coeffs)
        virtual_scores = twin_costs(proposals)
        mean, std = predict(proposals, virtual_scores)
        predicted_objective = mean + gain_penalty(proposals)
        acquisition = -predicted_objective
        if gp_only or use_gp_correction:
            improvement = archive_objective[incumbent] - predicted_objective
            std = np.maximum(std, 1e-12)
            z = improvement / std
            acquisition = improvement * norm.cdf(z) + std * norm.pdf(z)
        already_tested = np.any(np.all(np.isclose(proposals[:, None, :],
            archive[None, :, :], rtol=0., atol=1e-10), axis=2), axis=1)
        acquisition[already_tested] = -np.inf
        index = int(np.argmax(acquisition))
        policy = proposals[index]
        virtual_score = virtual_scores[index]
        candidate_pools[trial] = candidates
        proposal_lower[trial], proposal_upper[trial] = lo, hi
        candidate_twin_scores[trial] = virtual_scores
        if gp_only or use_gp_correction:
            ei_history[trial] = acquisition

    record = episode(policy, plant_tau, None, fan, plant=True, gust=training_gust,
                     noise_seed=[run_seed, 0, trial])[0]
    selected_policies.append(policy.copy())
    episodes.append(record)
    if not gp_only and update_trials:
        free_angle_records.append(replay_angles(record[:, 5]))
    measured_scores.append(score(record))
    objective_scores.append(measured_scores[-1] + gain_penalty(policy))
    twin_scores.append(virtual_score)
    kp, ki = policy[pi_columns]
    affine_info = f'kappa={policy[0]:.4f}  zeta={policy[1]:.4f} deg  ' if use_affine_feedforward else ''
    score_fit = 'best' if objective_scores[-1] == min(objective_scores) else 'worse'
    print(f'Trial {trial + 1:2d}  {affine_info}Kp={kp:.4f}  Ki={ki:.4f}  R={float(policy_r(policy)):.5g}  '
          f'cost={measured_scores[-1]:.3f}  objective={objective_scores[-1]:.3f}  '
          f'RMSE={np.sqrt(np.mean((record[:, 0] - reference)**2)):.3f} gf: {score_fit}', flush=True)

    twin_updated = False
    if not gp_only and trial + 1 in update_trials:
        training, validation = episodes[::2], episodes[1::2]
        training_angles, validation_angles = free_angle_records[::2], free_angle_records[1::2]
        training_lift = np.stack([record[:, 0] for record in training])
        validation_lift = np.stack([record[:, 0] for record in validation])
        if assimilation_return_weight and not updates:
            # Use the first assimilation buffer's RMS episode cost as a fixed return scale.
            assimilation_return_scale = max(float(np.sqrt(np.mean(np.square(measured_scores)))), 1e-6)
        # Fit the polar at each trial value of tau.
        fit = minimize_scalar(
            lambda tau: fit_polar(tau, training_angles, training_lift, assimilation_return_scale)[1],
            bounds=tau_bounds, method='bounded')
        fitted_coeffs, _ = fit_polar(fit.x, training_angles, training_lift, assimilation_return_scale)
        old_mse, old_return = replay_losses(
            twin_tau, twin_coeffs, validation_angles, validation_lift, assimilation_return_scale)
        new_mse, new_return = replay_losses(
            fit.x, fitted_coeffs, validation_angles, validation_lift, assimilation_return_scale)
        old_loss = old_mse + assimilation_return_weight * old_return
        new_loss = new_mse + assimilation_return_weight * new_return
        previous_tau = twin_tau
        # A positive lift slope keeps the analytical polar inversion well defined.
        positive_slope = np.all(fitted_coeffs[1] + fitted_coeffs[3] * duties[[0, -1]] > 0.)
        if new_loss < old_loss - accept_margin and positive_slope:
            twin_tau = float(fit.x)
            twin_coeffs = fitted_coeffs.copy()
            if update_feedforward:
                controller_tau, controller_coeffs = twin_tau, twin_coeffs
            # Re-score the original controllers on the updated prediction model.
            twin_scores = twin_costs(selected_policies).tolist()
            twin_updated = True
        print(f'Twin update after trial {trial + 1}: tau={previous_tau:.3f} -> {twin_tau:.3f} s',
              flush=True)
        print(f'Validation replay RMSE {np.sqrt(old_mse):.4f} -> {np.sqrt(new_mse):.4f} gf',
              flush=True)
        if assimilation_return_weight:
            print(f'Validation assimilation cost {old_loss:.4f} -> {new_loss:.4f}', flush=True)
        print('Accepted polar [a0,a1,a2,a3]:', np.round(twin_coeffs, 4), flush=True)
        tau_trials.append(trial + 1)
        tau_history.append(twin_tau)
        coefficient_history.append(twin_coeffs.copy())
        coefficient_fits.append(fitted_coeffs.copy())
        updates.append([trial + 1, previous_tau, fit.x, twin_tau,
                        np.sqrt(old_mse), np.sqrt(new_mse)])
        assimilation_validation_losses.append([old_loss, new_loss])
        assimilation_accepted.append(twin_updated)

    if ard_active and (trial + 1 == n_initial or (trial + 1 > n_initial and twin_updated)):
        ard_center, ard_lengths = learn_ard(controller_tau, controller_coeffs)
        ard_fit_trials.append(trial + 1)
        ard_length_history.append(ard_lengths)
        ard_reference_history.append(lower + ard_center * control_span)
        print(f'ARD after trial {trial + 1}: length scales {np.round(ard_lengths, 3)}, '
              f'twin reference {np.round(ard_reference_history[-1], 3)}', flush=True)

# %% Best policy by the penalized objective and the separate validation fan profile

selected_policies = np.asarray(selected_policies)
if best_section == 'greedy':
    best_trial = int(np.argmin(objective_scores))
else:
    predict, final_gp_hyperparameters = fit_surrogate(
        selected_policies, np.asarray(measured_scores), twin_scores, ard_lengths)
    archive_mean, _ = predict(selected_policies, twin_scores)
    best_trial = int(np.argmin(archive_mean + gain_penalty(selected_policies)))


selected = selected_policies[:, pi_columns]
selected_r = policy_r(selected_policies)
best_policy = selected_policies[best_trial]
best_gains = selected[best_trial]
best_r = selected_r[best_trial]
baseline, best = episodes[0], episodes[best_trial]

# Report the tuned parameters in physical units, including R rather than log10(R).
parameter_names = control_names.copy()
selected_parameters = selected_policies[:, control_columns].copy()
if optimize_r:
    parameter_names[-1] = 'R'
    selected_parameters[:, -1] = selected_r
best_parameters = selected_parameters[best_trial]
if use_affine_feedforward:
    controller_tau_history = np.full(n_trials, initial_tau)
    controller_coeff_history = np.tile(initial_coeffs, (n_trials, 1))
else:
    controller_tau_history = selected_policies[:, 2]
    controller_coeff_history = selected_policies[:, 3:7]

if comparison_output is not None:
    checkpoints = np.unique(np.r_[np.arange(n_initial, n_trials + 1, n_initial), n_trials])
    incumbents = np.array([np.argmin(objective_scores[:n]) for n in range(1, n_trials + 1)])
    policies_to_validate, checkpoint_indices = np.unique(incumbents[checkpoints - 1], return_inverse=True)
    validation_costs, validation_mses = [], []
    for repeat in range(3 if measurement_std else 1):
        recorded = episode(selected_policies[policies_to_validate], plant_tau, None, validation_fan,
                           plant=True, gust=validation_gust,
                           noise_seed=[run_seed, 1, repeat], shared_noise=True)
        validation_costs.append(score(recorded))
        validation_mses.append(np.mean((recorded[..., 0] - reference)**2, axis=-1))
    np.savez_compressed(comparison_output, checkpoints=checkpoints, initial_controls=initial_controls,
                        training_return=-np.asarray(measured_scores)[incumbents],
                        validation_return=-np.mean(validation_costs, axis=0)[checkpoint_indices],
                        validation_lift_rmse=np.sqrt(np.mean(validation_mses, axis=0))[checkpoint_indices],
                        best_gains=best_gains, best_r=best_r, tau_updates=updates,
                        use_affine_feedforward=use_affine_feedforward, control_names=control_names,
                        parameter_names=parameter_names, best_parameters=best_parameters)
    sys.exit(0)

# Validate the deployed controllers with the same independent noise trace.
baseline_validation = episode(selected_policies[0], plant_tau, None,
                              validation_fan, plant=True, gust=validation_gust, noise_seed=[0, 1])[0]
best_validation = episode(best_policy, plant_tau, None,
                          validation_fan, plant=True, gust=validation_gust, noise_seed=[0, 1])[0]
# Hold all other controls at their selected values for both Kp–Ki maps.
kp_plot = np.linspace(*gain_bounds[0], plot_points)
ki_plot = np.linspace(*gain_bounds[1], plot_points)
plot_gains = np.array([(kp, ki) for kp in kp_plot for ki in ki_plot])
plot_controls = np.tile(best_policy[control_columns], (len(plot_gains), 1))
plot_controls[:, pi_columns] = plot_gains
plot_policies = pack_policies(plot_controls, controller_tau, controller_coeffs)
plot_twin_scores = twin_costs(plot_policies)
predict, final_gp_hyperparameters = fit_surrogate(
    selected_policies, np.asarray(measured_scores), twin_scores, ard_lengths)
mean, std = predict(plot_policies, plot_twin_scores)
plot_objective_mean = mean + gain_penalty(plot_policies)

# Simulate the plant with the same final controllers used for the surrogate map.
plant_map_repeats = 3 if measurement_std else 1
plant_cost_map = np.mean([
    score(episode(plot_policies, plant_tau, None, fan, plant=True, gust=training_gust,
                  noise_seed=[run_seed, 2, repeat], shared_noise=True))
    for repeat in range(plant_map_repeats)
], axis=0)
plant_objective_map = plant_cost_map + gain_penalty(plot_policies)

if gp_likelihood_steps and not gp_only and use_gp_correction:
    signal_std, length_multiplier, noise_std = final_gp_hyperparameters
    print(f'Final GP: signal std={signal_std:.3g}, length multiplier={length_multiplier:.3g}, '
          f'episode noise std={noise_std:.3g}', flush=True)


best_affine = f'kappa={best_policy[0]:.4f}, zeta={best_policy[1]:.4f} deg, ' if use_affine_feedforward else ''
print(f'Best policy {best_affine}Kp={best_gains[0]:.4f}, Ki={best_gains[1]:.4f}, R={best_r:.5g}')
print(f'Training objective {objective_scores[0]:.3f} -> {objective_scores[best_trial]:.3f}')
print(f'Training cost {score(baseline):.3f} -> {score(best):.3f}')
print(f'Validation cost {score(baseline_validation):.3f} -> {score(best_validation):.3f}')
tracking_rmse = np.sqrt(np.mean((np.asarray(episodes)[:, :, 0] - reference)**2, axis=1))
validation_rmse = np.array([np.sqrt(np.mean((record[:, 0] - reference)**2))
                            for record in [baseline_validation, best_validation]])
print(f'Tracking RMSE: training {tracking_rmse[0]:.3f} -> {tracking_rmse[best_trial]:.3f} gf; '
      f'validation {validation_rmse[0]:.3f} -> {validation_rmse[1]:.3f} gf')
np.savez_compressed(folder / 'policy_searchcontinuous.npz', time=time, reference=reference,
    fan_command=fan, validation_fan=validation_fan, gain_bounds=gain_bounds,
    gust_amplitude=gust_amplitude, training_gust=training_gust, validation_gust=validation_gust,
    initial_gains=initial_controls[:, pi_columns], initial_controls=initial_controls,
    use_affine_feedforward=use_affine_feedforward, feedforward=feedforward,
    parameter_names=parameter_names, selected_parameters=selected_parameters, best_parameters=best_parameters,
    selected_policies=selected_policies, best_policy=best_policy, selected_r=selected_r, best_r=best_r,
    best_trial=best_trial, plot_policies=plot_policies,
    selected_gains=selected, measured_scores=measured_scores, twin_scores=twin_scores,
    objective_scores=objective_scores, gain_edge_weight=gain_edge_weight, gain_edge_widths=gain_edge_widths,
    candidate_pools=candidate_pools, candidate_twin_scores=candidate_twin_scores,
    use_ard=use_ard, ard_active=ard_active, ard_fit_trials=ard_fit_trials,
    initial_length_scale=initial_length_scale,
    ard_length_bounds=ard_length_bounds, ard_width_multiplier=ard_width_multiplier,
    ard_max_half_width=ard_max_half_width, ard_face_margin=ard_face_margin,
    ard_length_history=np.asarray(ard_length_history).reshape(-1, n_controls),
    ard_reference_history=np.asarray(ard_reference_history).reshape(-1, n_controls),
    proposal_lower=proposal_lower, proposal_upper=proposal_upper,
    expected_improvement=ei_history, trial_taus=trial_taus,
    trial_coeffs=trial_coeffs, twin_coeffs=twin_coeffs, initial_coeffs=initial_coeffs,
    coefficient_history=coefficient_history, coefficient_fits=coefficient_fits, gp_only=gp_only,
    use_gp_correction=use_gp_correction, alpha_gp=alpha_gp,
    gp_likelihood_steps=gp_likelihood_steps, gp_hyperparameter_history=gp_hyperparameter_history,
    final_gp_hyperparameters=final_gp_hyperparameters,
    gp_hyperparameter_names=['signal_std', 'length_multiplier', 'episode_noise_std'],
    polar_ridge_alpha=polar_ridge_alpha, polar_scaling=polar_scaling,
    assimilation_return_weight=assimilation_return_weight, assimilation_return_scale=assimilation_return_scale,
    assimilation_validation_losses=np.asarray(assimilation_validation_losses).reshape(-1, 2),
    assimilation_accepted=np.asarray(assimilation_accepted, dtype=bool),
    controller_tau_history=controller_tau_history, controller_coeff_history=controller_coeff_history,
    update_feedforward=update_feedforward, policy_offset=policy_offset, policy_scale=policy_scale,
    tracking_rmse=tracking_rmse, validation_rmse=validation_rmse,
    plot_gains=plot_gains, plot_twin_scores=plot_twin_scores,
    plant_cost_map=plant_cost_map, plant_objective_map=plant_objective_map,
    plant_map_repeats=plant_map_repeats,
    episodes=episodes, surrogate_mean=mean, surrogate_objective_mean=plot_objective_mean,
    surrogate_std=std, best_gains=best_gains,
    baseline_validation=baseline_validation, best_validation=best_validation,
    twin_tau=twin_tau, plant_tau=plant_tau, plant_lift_scale=plant_lift_scale,
    initial_tau=initial_tau, controller_tau=controller_tau, controller_coeffs=controller_coeffs,
    tau_trials=tau_trials,
    tau_history=tau_history, tau_updates=updates, initial_state=initial_state,
    dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt, n_candidates=n_candidates,
    n_initial=n_initial, n_trials=n_trials, theta=theta, mu=mu, sigma=sigma,
    measurement_std=measurement_std, alpha_cost=alpha_cost, pulse_switch_weight=pulse_switch_weight,
    lqr_pulse_weight=lqr_pulse_weight, optimize_r=optimize_r, r_bounds=r_bounds,
    search_bounds=search_bounds, control_names=control_names, control_columns=control_columns,
    polar_alpha_unit='rad', polar_duty_unit='percent')

# %% Plots
fig, ax = plt.subplots(4, 1, figsize=(9, 10))
trials = np.arange(1, n_trials + 1)
mode_name = 'GP only' if gp_only else ('Reinforcement twinning' if update_trials else 'GP + fixed model')
if not gp_only and not use_gp_correction:
    mode_name = 'Adaptive twin only' if update_trials else 'Fixed twin only'
ax[0].plot(trials, objective_scores, 'o', label='Tested policy')
ax[0].plot(trials, np.minimum.accumulate(objective_scores), label='Best so far')
ax[0].set_xlabel('Plant trial')
ax[0].set_ylabel('Search objective')
slice_label = f'R={best_r:.4g}'
if use_affine_feedforward:
    slice_label = f'κ={best_policy[0]:.3f}, ζ={best_policy[1]:.3f}°, {slice_label}'
ax[0].set_title(f'{mode_name}, best Kp={best_gains[0]:.3f}, Ki={best_gains[1]:.3f}, {slice_label}')
if gp_only:
    ax[1].plot(trials, tracking_rmse, label='Tested policy')
    ax[1].set_ylabel('Lift RMSE (gf)')
else:
    ax[1].step(tau_trials + [n_trials], tau_history + [twin_tau], where='post', label='Twin estimate')
    ax[1].axhline(plant_tau, color='k', linestyle='--', label='Plant value')
    ax[1].set_ylabel('Fan time constant (s)')
ax[1].set_xlabel('Plant trial')
zero_pi_policy = best_policy.copy()
zero_pi_policy[pi_columns] = 0.
zero_pi_validation = episode(zero_pi_policy, plant_tau, None, validation_fan,
                             plant=True, gust=validation_gust, noise_seed=[0, 1])[0]
for axis, old, new, title in [(ax[2], baseline, best, 'Training fan profile'),
                             (ax[3], baseline_validation, best_validation, 'Validation fan profile')]:
    axis.plot(time, old[:, 0], label='Initial baseline policy')
    axis.plot(time, new[:, 0], label='Selected policy')
    if axis is ax[3]:
        axis.plot(time, zero_pi_validation[:, 0], ':', color='C2', linewidth=1.2,
                  label='Zero PI with selected κ, ζ and R' if use_affine_feedforward else 'Zero PI with selected model and R')
    axis.plot(time, reference, 'k--', label='Reference')
    axis.set_ylabel('Lift (gf)')
    axis.set_xlabel('Time (s)')
    axis.set_title(title)
for axis in ax:
    axis.grid(True, alpha=0.3)
    axis.legend()
fig.tight_layout()
fig.savefig(folder / 'policy_searchcontinuous.png', dpi=150)

# %% Final surrogate over the display grid
fig_surrogate, ax_surrogate = plt.subplots(figsize=(8, 6))
image = ax_surrogate.pcolormesh(kp_plot, ki_plot,
    plot_objective_mean.reshape(plot_points, plot_points).T, shading='nearest', cmap='viridis')#,vmin=70,vmax=90)
tested_label = 'Tested gains (all R)' if optimize_r else 'Tested gains'
if use_affine_feedforward:
    tested_label = 'Tested gains (all κ, ζ and R)' if optimize_r else 'Tested gains (all κ and ζ)'
ax_surrogate.scatter(selected[:, 0], selected[:, 1],
    c='white', edgecolors='black', s=40, label=tested_label)
for i, (x, y) in enumerate(selected[:, :2], start=1):
    ax_surrogate.annotate(
        str(i), (x, y),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=9,
        color='white'
    )
predicted_best = plot_gains[int(np.argmin(plot_objective_mean))]
ax_surrogate.scatter(*predicted_best, c='red', edgecolors='black', marker='*', s=160,
    label='Lowest predicted objective on display grid')
ax_surrogate.scatter(*best_gains, c='yellow', edgecolors='black', marker='*', s=160,
    label='Best gain')
ax_surrogate.set_xlabel('Kp')
ax_surrogate.set_ylabel('Ki')
ax_surrogate.set_title(f'Final surrogate ({mode_name}) at {slice_label}')
ax_surrogate.legend()
cost_label = 'Predicted cost with gain penalty' if gain_edge_weight else 'Predicted episode cost'
fig_surrogate.colorbar(image, ax=ax_surrogate, label=cost_label)
fig_surrogate.tight_layout()
fig_surrogate.savefig(folder / 'policy_surrogatecontinuous.png', dpi=150)

# %% Surrogate and simulated plant cost on the same scale
fig_comparison, comparison_axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True,
                                               layout='constrained')
plant_best = plot_gains[np.argmin(plant_objective_map)]
vmin = min(plot_objective_mean.min(), plant_objective_map.min())
vmax = max(plot_objective_mean.max(), plant_objective_map.max())
for axis, values, title in zip(comparison_axes, (plot_objective_mean, plant_objective_map),
                               ('Final surrogate', 'Simulated plant mean')):
    image = axis.pcolormesh(kp_plot, ki_plot, values.reshape(plot_points, plot_points).T,
                           shading='nearest', cmap='viridis', vmin=vmin, vmax=vmax)
    axis.scatter(*predicted_best, marker='*', s=160, c='red', edgecolors='black',
                 label='Surrogate minimum')
    axis.scatter(*plant_best, marker='*', s=100, c='white', edgecolors='black',
                 label='Plant minimum')
    axis.set(xlabel='Kp', title=title)
comparison_axes[0].set_ylabel('Ki')
comparison_axes[1].legend(fontsize=8)
fig_comparison.suptitle(f'{mode_name} on the training profile at {slice_label}')
cost_label = 'Episode cost with gain penalty' if gain_edge_weight else 'Episode cost'
fig_comparison.colorbar(image, ax=comparison_axes, label=cost_label)
fig_comparison.savefig(folder / 'policy_plant_return_mapcontinuous.png', dpi=150)


#%%
plt.figure()
plt.plot(time, best_validation[:, 6], label='Actual fan')
if gust_amplitude:
    wing_duty = np.clip(best_validation[:, 6] + validation_gust, duties[0], duties[-1])
    plt.plot(time, wing_duty, ':', label='Effective duty at wing')
if feedforward:
    plt.plot(time, best_validation[:, 7], label='Controller estimate')
plt.ylabel('Duty (%)')
plt.xlabel('Time (s)')
plt.legend()
plt.tight_layout()
plt.savefig(folder / 'policy_fancontinuous.png', dpi=150)

# %% Accepted polar coefficients (the calibration table has no exact four-coefficient truth)
if not gp_only:
    fig_coeffs, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    coefficients = np.asarray(coefficient_history)
    units = ['gf', 'gf/rad', 'gf/%', 'gf/(rad %)']
    for j, axis in enumerate(axes.flat):
        axis.step(tau_trials + [n_trials], np.r_[coefficients[:, j], twin_coeffs[j]], where='post')
        axis.set_ylabel(f'a{j} ({units[j]})')
        axis.set_xlabel('Plant trial')
        axis.grid(True, alpha=0.3)
    fig_coeffs.suptitle('Twin polar coefficient identification')
    fig_coeffs.tight_layout()
    fig_coeffs.savefig(folder / 'policy_polarcontinuous.png', dpi=150)


# %% Best recorded training episode
fig, ax = plt.subplots(4, 1, figsize=(9, 10))
ax[0].plot(time, best[:, 0])
ax[0].plot(time, reference, 'k--', label='Reference')
ax[1].plot(time, np.rad2deg(best[:, 1]), label='Actual pitch')
ax[1].step(time, np.rad2deg(best[:, 4]), where='post', linestyle='--', label='Commanded pitch')
ax[1].legend()
ax[2].plot(time, best[:, 5])
ax[3].plot(time, best[:, 6], label='Actual fan')
ax[0].set_ylabel('Lift (g)')
ax[1].set_ylabel('Pitch (deg)')
ax[3].set_ylabel('Duty (%)')
ax[3].set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig(folder / 'policy_alphacontinuous.png', dpi=150)

# %% Stage costs during the best policy's test episode
lift_cost, pitch_cost, pulse_cost = cost_samples(best_validation)
fig_cost, ax_cost = plt.subplots(figsize=(8, 4), layout='constrained')
ax_cost.plot(time, lift_cost, label=r'Lift error $(L - L_{\mathrm{ref}})^2$')
ax_cost.plot(time[::pi_steps][1:], pitch_cost, '.-',
             label=r'Pitch penalty $w_\alpha(\Delta\alpha_{\mathrm{cmd}})^2$')
ax_cost.plot(time[::lqr_steps][1:], pulse_cost, linewidth=0.9,
             label=r'Pulse switching $w_u(\Delta u)^2$')
ax_cost.set(xlabel='Time (s)', ylabel='Stage cost',
            title=f'Best policy on test profile ($K_p={best_gains[0]:.3f}$, $K_i={best_gains[1]:.3f}$)')
ax_cost.grid(alpha=0.3)
ax_cost.legend()
fig_cost.savefig(folder / 'policy_cost_termscontinuous.png', dpi=150)

# %% Compare the accepted polar models with the calibration data
# if not gp_only:
#     angles_deg = np.rad2deg(angles)
#     duty_norm = plt.Normalize(duties[0], duties[-1])
#     duty_cmap = plt.get_cmap('viridis')
#     for trial, coeffs in zip(tau_trials, coefficient_history):
#         fig_polar, ax_polar = plt.subplots(figsize=(8, 5), layout='constrained')
#         for i, (duty, lift_values) in enumerate(zip(duties, table)):
#             color = duty_cmap(duty_norm(duty))
#             ax_polar.plot(angles_deg, lift_values, '.-', color=color,
#                           label='Calibration' if i == 0 else None)
#             ax_polar.plot(angles_deg, twin_lift(angles, duty, coeffs), '--', color=color,
#                           label='Twin' if i == 0 else None)

#         final_polar = trial == tau_trials[-1]
#         if final_polar:
#             # History columns 0, 1, and 6 are measured lift, wing angle, and actual duty.
#             samples = np.asarray(episodes)[:, ::pi_steps]
#             ax_polar.scatter(np.rad2deg(samples[..., 1].ravel()), samples[..., 0].ravel(),
#                              c=samples[..., 6].ravel(), norm=duty_norm, cmap=duty_cmap,
#                              s=9, alpha=0.45, linewidths=0,
#                              label=f'Plant measurements ({len(episodes)} trials)')

#         fig_polar.colorbar(plt.cm.ScalarMappable(norm=duty_norm, cmap=duty_cmap),
#                            ax=ax_polar, ticks=duties, label='Fan duty (%)')
#         ax_polar.set(title=f'Polar after {trial} plant trials', xlabel='Wing angle (deg)', ylabel='Lift (gf)')
#         ax_polar.legend()
#         ax_polar.grid(alpha=0.3)
#         if final_polar:
#             fig_polar.savefig(folder / 'policy_polar_comparisoncontinuous.png', dpi=150)

# %% Assimilation loss on held-out replay episodes
if len(assimilation_validation_losses):
    update_episodes = np.asarray(tau_trials[1:])
    old_losses, proposed_losses = np.asarray(assimilation_validation_losses).T
    accepted = np.asarray(assimilation_accepted)
    retained_losses = np.where(accepted, proposed_losses, old_losses)

    fig_assimilation, ax_assimilation = plt.subplots(figsize=(8, 4), layout='constrained')
    ax_assimilation.plot(update_episodes, old_losses, 'o--', label='Twin before update')
    ax_assimilation.plot(update_episodes, retained_losses, 'o-', label='Twin after update')
    if np.any(~accepted):
        ax_assimilation.scatter(update_episodes[~accepted], proposed_losses[~accepted],
                                marker='x', color='C3', label='Rejected proposal')
    ax_assimilation.set(title='Assimilation loss on held-out replays',
                        xlabel='Plant episodes completed', ylabel='Assimilation loss')
    ax_assimilation.set_xticks(update_episodes)
    ax_assimilation.legend()
    ax_assimilation.grid(alpha=0.3)
    fig_assimilation.savefig(folder / 'policy_assimilation_losscontinuous.png', dpi=150)

# %% Positive-angle calibration MSE and normalized twin parameters
if not gp_only or polar_cost_benchmark is not None:
    if polar_cost_benchmark is None:
        plant_episodes = np.arange(n_trials + 1)
        updates_at_episode = np.searchsorted(tau_trials, plant_episodes, side='right') - 1
        polar_history = np.asarray(coefficient_history)[None, updates_at_episode, :]
        fan_tau_history = np.asarray(tau_history)[None, updates_at_episode]
        reference_tau = plant_tau
    else:
        with np.load(folder / polar_cost_benchmark) as data:
            mode = list(data['names']).index('Reinforcement twinning')
            polar_history = np.concatenate([data['trial_coeffs'][:, mode, :1],
                                            data['model_coeffs'][:, mode]], axis=1)
            fan_tau = data['model_taus'][:, mode]
            fan_tau_history = np.column_stack([np.full(len(fan_tau), data['initial_tau']), fan_tau])
            reference_tau = float(data['plant_tau'])
        plant_episodes = np.arange(polar_history.shape[1])

    alpha_cal, duty_cal = np.meshgrid(angles, duties)
    calibration_basis = np.column_stack([np.ones(table.size), alpha_cal.ravel(),
                                         duty_cal.ravel(), (alpha_cal * duty_cal).ravel()])
    reference_coeffs = np.linalg.lstsq(calibration_basis, table.ravel(), rcond=None)[0]

    alpha_grid = np.deg2rad(np.linspace(0., 15., 51)[1:])
    duty_grid = np.linspace(30., 50., 101)
    lift_at_angles = np.array([np.interp(alpha_grid, angles, row) for row in table])
    lift_calibration = np.column_stack([np.interp(duty_grid, duties, col) for col in lift_at_angles.T])
    alpha_grid, duty_grid = np.meshgrid(alpha_grid, duty_grid)
    grid_basis = np.array([np.ones_like(alpha_grid), alpha_grid, duty_grid, alpha_grid * duty_grid])
    lift_prediction = polar_history @ grid_basis.reshape(4, -1)
    polar_mse = np.mean((lift_prediction - lift_calibration.ravel())**2, axis=-1)
    ratios = np.concatenate([polar_history / reference_coeffs,
                             (fan_tau_history / reference_tau)[..., None]], axis=-1)
    values = np.concatenate([polar_mse[..., None], ratios], axis=-1)
    means = values.mean(axis=0)
    n_runs = len(values)
    half_widths = (1.96 * values.std(axis=0, ddof=1) / np.sqrt(n_runs)
                   if n_runs > 1 else np.zeros_like(means))

    with plt.rc_context({'font.family': 'serif', 'mathtext.fontset': 'cm'}):
        fig_mse, ax_mse = plt.subplots(figsize=(8.5, 4.1), layout='constrained')
        ax_ratios = ax_mse.twinx()
        ax_ratios.axhline(1., color='0.5', linestyle=':', linewidth=0.8)
        labels = [r'$J_p$', r'$a_0$', r'$a_1$', r'$a_2$', r'$a_3$', r'$\tau$']
        for j, label in enumerate(labels):
            axis = ax_mse if j == 0 else ax_ratios
            color = f'C{j}'
            style = '-' if j == 0 else '--' if j == 5 else '-.'
            axis.step(plant_episodes, means[:, j], where='post', color=color,
                      linestyle=style, linewidth=2.2 if j == 0 else 1.5)
            if n_runs > 1:
                axis.fill_between(plant_episodes, means[:, j] - half_widths[:, j],
                                  means[:, j] + half_widths[:, j], step='post', color=color, alpha=0.15)
            if j:
                axis.annotate(label, (plant_episodes[-1], means[-1, j]), xytext=(4, 0),
                              textcoords='offset points', color=color, va='center')
        if np.any(means[:, 0] <= half_widths[:, 0]):
            ax_mse.set_yscale('symlog', linthresh=10.)
            ax_mse.set_ylim(bottom=0.)
        elif means[:, 0].max() >= 10. * means[:, 0].min():
            ax_mse.set_yscale('log')
        ax_mse.set(xlabel='Plant episodes', ylabel=r'$J_p$ (gf$^2$)',
                   xlim=(0, 1.07 * plant_episodes[-1]))
        ax_mse.yaxis.label.set_color('C0')
        ax_mse.tick_params(axis='y', which='both', labelcolor='C0')
        ax_mse.grid(alpha=0.3)
        ax_ratios.set_ylabel(r'Ratio to reference ($a_j/a_{j,\mathrm{cal}}$, $\tau/\tau_{\mathrm{plant}}$)')
        suffix = '_CI95' if n_runs > 1 else ''
        fig_mse.savefig(folder / f'policy_polar_costcontinuous{suffix}.pdf')
plt.show()
