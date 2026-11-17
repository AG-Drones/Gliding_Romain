"""Continuous gain search with fan-time-constant and bilinear-polar twinning."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from controller import LiftPI, wing_model, pulse_command

from validation_fan import fan_disturbance
from lift_reference import lift_reference
# %% Settings
dt, duration = 0.005, 15.
pi_dt, lqr_dt = 0.2, 0.005
baseline_gains = np.array([0., 0.])
gain_bounds = np.array([[0., 2.], [0., 8.]])  # Rows: Kp bounds, Ki bounds
n_candidates, plot_points = 100, 15
n_initial, n_trials = 6, 18              # Search episodes, including initial trials
plant_tau, initial_tau = 2.6, 1.3
controller_tau = initial_tau           # Updated with the twin, as in test_policy_search.py
twin_tau = initial_tau                 # Prediction model, updated from recorded episodes
initial_coeffs = np.array([0., 100., 0.3, 5.])  # a0,a1,a2,a3; alpha in rad, duty in %
twin_coeffs = initial_coeffs.copy()     # Lift = a0 + a1*alpha + a2*duty + a3*duty*alpha
tau_bounds = (0.3, 8.)
update_trials = (6, 12)                 # Use () for a fixed-twin comparison
plant_lift_scale = 1.
motor_step, angle_limit = np.deg2rad([0.225, 15.])
max_pulses = 1
rng = np.random.default_rng(7)         # Gain sampling
noise_rng = np.random.default_rng(0)   # Plant measurements
folder = Path(__file__).resolve().parent
time = np.arange(0., duration, dt)

# Lift reference
reference = lift_reference(time,test_nb=1)
# Fan disturbances
fan            = fan_disturbance(time,test_nb=1)
validation_fan = fan_disturbance(time,test_nb=3)

gp_only = 0 # 1 for GP-only; 0 for the calibrated twin + GP

polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']

theta, mu, sigma = 100, 0., 50  # Same independent Gaussian measurement noise as before



def plant_lift(alpha, duty):
    """Calibration-table interpolation, used by the simulated plant."""
    return np.interp(duty, duties, [np.interp(alpha, angles, row) for row in table])


def twin_lift(alpha, duty, coefficients):
    a0, a1, a2, a3 = coefficients
    return a0 + a1 * alpha + a2 * duty + a3 * duty * alpha


# %% Fixed mechanical LQR, identical for every candidate policy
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


def episode(gains, response_tau, lift_scale, fan_command, run_type=1):
    state = initial_state.copy()
    actual_fan = estimated_fan = fan_command[0]
    policy = LiftPI(*gains)
    target = trim
    history = np.zeros((time.size, 8))
    for k, command in enumerate(fan_command):
        noise = noise_rng.normal(mu, sigma / np.sqrt(2. * theta)) if run_type == 0 else 0.
        aerodynamic_lift = (plant_lift(state[0], actual_fan) if run_type == 0 else
                            twin_lift(state[0], actual_fan, twin_coeffs))
        measured_lift = lift_scale * aerodynamic_lift + noise
        if k % pi_steps == 0:
            if gp_only == 0:
                a0, a1, a2, a3 = twin_coeffs
                nominal_pitch = np.clip((reference[k] - a0 - a2 * estimated_fan)
                    / (a1 + a3 * estimated_fan), -angle_limit, angle_limit)
            else:
                nominal_pitch = 0 # do not use the polar when mode is gp-only
            target = policy.command(measured_lift, reference[k], pi_dt, angle_limit, nominal_pitch)
            
        pulses = 0
        if k % lqr_steps == 0:
            pulses = pulse_command(state, target, gain, motor_step, angle_limit, max_pulses)
        # Columns match test_twin.py.
        history[k] = measured_lift, *state, target, pulses, actual_fan, estimated_fan
        state = A @ state + B.ravel() * pulses
        actual_fan += dt * (command - actual_fan) / response_tau
        estimated_fan += dt * (command - estimated_fan) / controller_tau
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


def fit_polar(tau, free_angles, measured_lift):
    matrix = replay_matrix(tau, fan, free_angles)
    coefficients = np.linalg.lstsq(matrix, measured_lift, rcond=None)[0]
    return coefficients, float(np.mean((matrix @ coefficients - measured_lift)**2))


def replay_loss(tau, coefficients, free_angles, measured_lift):
    prediction = replay_matrix(tau, fan, free_angles) @ coefficients
    return float(np.mean((prediction - measured_lift)**2))


def score(history):
    cost_1 =  float(np.mean((history[:, 0] - reference)**2)) 
    alpha_cmd = np.rad2deg(history[::pi_steps, 4])
    cost_2 = np.mean(np.diff(alpha_cmd)**2)
    return cost_1 + cost_2


# %% Continuous candidates and twin predictions
lower, upper = gain_bounds[:, 0], gain_bounds[:, 1]
gain_span = upper - lower


def new_candidates():
    points = rng.uniform(lower, upper, size=(n_candidates, 2))
    points[:4] = [(lower[0], lower[1]), (lower[0], upper[1]),
                  (upper[0], lower[1]), (upper[0], upper[1])]
    # Include fresh edge points too, since the best gains may lie on a boundary.
    points[4:8, 0], points[8:12, 0] = lower[0], upper[0]
    points[12:16, 1], points[16:20, 1] = lower[1], upper[1]
    return points


def twin_costs(points):
    if gp_only:
        return np.zeros(len(points))
    return np.array([score(episode(gains, twin_tau, 1., fan)) for gains in points])


def surrogate(training_gains, measured_scores, training_twin_scores, points, virtual_scores,gp_only=0):
    """Affine twin calibration plus a GP correction, evaluated at arbitrary gains."""
    if gp_only ==0:
        trend = np.column_stack([np.ones(len(training_gains)), training_twin_scores])
    else:
        trend = np.ones((len(training_gains), 1)) # gp only
    beta = np.linalg.lstsq(trend, measured_scores, rcond=None)[0]
    residual = measured_scores - trend @ beta
    scale = max(float(np.std(residual)), 1e-6)
    gp = GaussianProcessRegressor(kernel=Matern([0.3, 0.3], nu=2.5),
                                  alpha=1e-4, optimizer=None)
    gp.fit((np.asarray(training_gains) - lower) / gain_span, residual / scale)
    correction, std = gp.predict((points - lower) / gain_span, return_std=True)
    if gp_only ==0:
        query_trend = np.column_stack([np.ones(len(points)), virtual_scores])
    else:
        query_trend = np.ones((len(points), 1)) # gp only
    return query_trend @ beta + scale * correction, scale * std


# %% Initial trials: baseline, twin-guided point, then random continuous gains
if gp_only == 0:
    seed_candidates = new_candidates()
    seed_scores = twin_costs(seed_candidates)
    initial_gains = np.vstack([baseline_gains, seed_candidates[int(np.argmin(seed_scores))],
                          rng.uniform(lower, upper, size=(n_initial-2, 2))])
else:
    initial_gains = np.vstack([baseline_gains,rng.uniform(lower, upper, size=(n_initial - 1, 2))])

# %% Plant trials selected by EI over a fresh candidate pool at every iteration
selected, measured_scores, episodes, twin_scores = [], [], [], []
free_angle_records = []
tau_trials, tau_history = [0], [twin_tau]
coefficient_history, coefficient_fits = [twin_coeffs.copy()], []
candidate_pools = np.full((n_trials, n_candidates, 2), np.nan)
candidate_twin_scores = np.full((n_trials, n_candidates), np.nan)
ei_history = np.full((n_trials, n_candidates), np.nan)
trial_taus = np.zeros(n_trials)
trial_coeffs = np.zeros((n_trials, 4))
controller_tau_history = np.zeros(n_trials)
updates = []
for trial in range(n_trials):
    trial_taus[trial] = twin_tau
    trial_coeffs[trial] = twin_coeffs
    controller_tau_history[trial] = controller_tau
    if trial < n_initial:
        gains = initial_gains[trial].copy()
        virtual_score = twin_costs([gains])[0]
    else:
        candidates = new_candidates()
        virtual_scores = twin_costs(candidates)
        # Predict archived and proposed policies together to obtain the EI incumbent.
        points      = np.vstack([selected, candidates])
        predictions = np.r_[twin_scores, virtual_scores]
        mean, std   = surrogate(selected, np.array(measured_scores), twin_scores, points, predictions,gp_only=gp_only)
        improvement = np.min(mean[:len(selected)]) - mean[len(selected):]
        std         = np.maximum(std[len(selected):], 1e-12)
        z           = improvement / std
        expected_improvement = improvement * norm.cdf(z) + std * norm.pdf(z)
        already_tested = np.any(np.all(np.isclose(candidates[:, None, :],
            np.asarray(selected)[None, :, :], rtol=0., atol=1e-10), axis=2), axis=1)
        expected_improvement[already_tested] = -np.inf
        index = int(np.argmax(expected_improvement))
        gains = candidates[index].copy()
        virtual_score = virtual_scores[index]
        candidate_pools[trial] = candidates
        candidate_twin_scores[trial] = virtual_scores
        ei_history[trial] = expected_improvement

    record = episode(gains, plant_tau, plant_lift_scale, fan, run_type=0)
    selected.append(gains)
    episodes.append(record)
    free_angle_records.append(replay_angles(record[:, 5]))
    measured_scores.append(score(record))
    twin_scores.append(virtual_score)
    kp, ki = gains
    score_fit = 'best' if measured_scores[-1] == min(measured_scores) else 'worse'
    print(f'Trial {trial + 1:2d}  Kp={kp:.4f}  Ki={ki:.4f}  '
          f'cost={measured_scores[-1]:.3f}  '
          f'RMSE={np.sqrt(np.mean((record[:, 0] - reference)**2)):.3f} gf: {score_fit}', flush=True)

    if not gp_only and trial + 1 in update_trials:
        training, validation = episodes[::2], episodes[1::2]
        training_angles, validation_angles = free_angle_records[::2], free_angle_records[1::2]
        training_lift = np.concatenate([record[:, 0] for record in training])
        validation_lift = np.concatenate([record[:, 0] for record in validation])
        # Profile out the four linear coefficients, leaving only tau to optimize.
        fit = minimize_scalar(lambda tau: fit_polar(tau, training_angles, training_lift)[1],
                              bounds=tau_bounds, method='bounded')
        fitted_coeffs, _ = fit_polar(fit.x, training_angles, training_lift)
        old_loss = replay_loss(twin_tau, twin_coeffs, validation_angles, validation_lift)
        new_loss = replay_loss(fit.x, fitted_coeffs, validation_angles, validation_lift)
        previous_tau = twin_tau
        # A positive lift slope keeps the analytical polar inversion well defined.
        positive_slope = np.all(fitted_coeffs[1] + fitted_coeffs[3] * duties[[0, -1]] > 0.)
        if new_loss < old_loss - 1e-3 and positive_slope:
            twin_tau = float(fit.x)
            twin_coeffs = fitted_coeffs.copy()
            controller_tau = twin_tau
            # Refresh only archived gains; query points are evaluated afresh next trial.
            twin_scores = twin_costs(selected).tolist()
        print(f'Twin update after trial {trial + 1}: tau={previous_tau:.3f} -> {twin_tau:.3f} s',
              flush=True)
        print(f'Validation replay RMSE {np.sqrt(old_loss):.4f} -> {np.sqrt(new_loss):.4f} gf',
              flush=True)
        print('Accepted polar [a0,a1,a2,a3]:', np.round(twin_coeffs, 4), flush=True)
        tau_trials.append(trial + 1)
        tau_history.append(twin_tau)
        coefficient_history.append(twin_coeffs.copy())
        coefficient_fits.append(fitted_coeffs.copy())
        updates.append([trial + 1, previous_tau, fit.x, twin_tau,
                        np.sqrt(old_loss), np.sqrt(new_loss)])

# %% Best measured policy and the separate validation fan profile
best_trial = int(np.argmin(measured_scores))
selected = np.asarray(selected)
best_gains = selected[best_trial]
baseline, best = episodes[0], episodes[best_trial]
baseline_validation = episode(baseline_gains, plant_tau, plant_lift_scale,
                              validation_fan, run_type=0)
best_validation = episode(best_gains, plant_tau, plant_lift_scale, validation_fan, run_type=0)

# This grid is only for displaying the surrogate; it does not restrict the search.
kp_plot = np.linspace(lower[0], upper[0], plot_points)
ki_plot = np.linspace(lower[1], upper[1], plot_points)
plot_gains = np.array([(kp, ki) for kp in kp_plot for ki in ki_plot])
plot_twin_scores = twin_costs(plot_gains)
mean, std = surrogate(selected, np.array(measured_scores), twin_scores, plot_gains, plot_twin_scores,gp_only=gp_only)
print(f'Best measured gains Kp={best_gains[0]:.4f}, Ki={best_gains[1]:.4f}')
print(f'Training cost {score(baseline):.3f} -> {score(best):.3f}')
print(f'Validation cost {score(baseline_validation):.3f} -> {score(best_validation):.3f}')
tracking_rmse = np.sqrt(np.mean((np.asarray(episodes)[:, :, 0] - reference)**2, axis=1))
validation_rmse = np.array([np.sqrt(np.mean((record[:, 0] - reference)**2))
                            for record in [baseline_validation, best_validation]])
print(f'Tracking RMSE: training {tracking_rmse[0]:.3f} -> {tracking_rmse[best_trial]:.3f} gf; '
      f'validation {validation_rmse[0]:.3f} -> {validation_rmse[1]:.3f} gf')
np.savez_compressed(folder / 'policy_searchcontinuous.npz', time=time, reference=reference,
    fan_command=fan, validation_fan=validation_fan, gain_bounds=gain_bounds,
    selected_gains=selected, measured_scores=measured_scores, twin_scores=twin_scores,
    candidate_pools=candidate_pools, candidate_twin_scores=candidate_twin_scores,
    expected_improvement=ei_history, trial_taus=trial_taus,
    trial_coeffs=trial_coeffs, twin_coeffs=twin_coeffs, initial_coeffs=initial_coeffs,
    coefficient_history=coefficient_history, coefficient_fits=coefficient_fits, gp_only=gp_only,
    controller_tau_history=controller_tau_history,
    tracking_rmse=tracking_rmse, validation_rmse=validation_rmse,
    plot_gains=plot_gains, plot_twin_scores=plot_twin_scores,
    episodes=episodes, surrogate_mean=mean, surrogate_std=std, best_gains=best_gains,
    baseline_validation=baseline_validation, best_validation=best_validation,
    twin_tau=twin_tau, plant_tau=plant_tau, plant_lift_scale=plant_lift_scale,
    initial_tau=initial_tau, controller_tau=controller_tau, tau_trials=tau_trials,
    tau_history=tau_history, tau_updates=updates, initial_state=initial_state,
    dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt, n_candidates=n_candidates,
    n_initial=n_initial, n_trials=n_trials, theta=theta, mu=mu, sigma=sigma,
    polar_alpha_unit='rad', polar_duty_unit='percent')

# %% Plots
fig, ax = plt.subplots(4, 1, figsize=(9, 10))
trials = np.arange(1, n_trials + 1)
ax[0].plot(trials, measured_scores, 'o', label='Tested policy')
ax[0].plot(trials, np.minimum.accumulate(measured_scores), label='Best so far')
ax[0].set_xlabel('Plant trial')
ax[0].set_ylabel('Combined cost J')
ax[0].set_title(f'Continuous gain search, best Kp={best_gains[0]:.3f}, Ki={best_gains[1]:.3f}')
ax[1].step(tau_trials + [n_trials], tau_history + [twin_tau], where='post', label='Twin estimate')
ax[1].axhline(plant_tau, color='k', linestyle='--', label='Plant value')
ax[1].set_xlabel('Plant trial')
ax[1].set_ylabel('Fan time constant (s)')
for axis, old, new, title in [(ax[2], baseline, best, 'Training fan profile'),
                             (ax[3], baseline_validation, best_validation, 'Validation fan profile')]:
    axis.plot(time, old[:, 0], label='Baseline gains')
    axis.plot(time, new[:, 0], label='Selected gains')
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
    mean.reshape(plot_points, plot_points).T, shading='nearest', cmap='viridis')
ax_surrogate.scatter(selected[:, 0], selected[:, 1],
    c='white', edgecolors='black', s=40, label='Tested gains')
predicted_best = plot_gains[int(np.argmin(mean))]
ax_surrogate.scatter(*predicted_best, c='red', edgecolors='black', marker='*', s=160,
    label='Lowest predicted cost on display grid')
ax_surrogate.set_xlabel('Kp')
ax_surrogate.set_ylabel('Ki')
ax_surrogate.set_title('Final surrogate: calibrated twin + GP correction')
ax_surrogate.legend()
fig_surrogate.colorbar(image, ax=ax_surrogate, label='Surrogate mean cost J')
fig_surrogate.tight_layout()
fig_surrogate.savefig(folder / 'policy_surrogatecontinuous.png', dpi=150)

plt.figure()
plt.plot(time, best_validation[:, 6], label='Actual fan')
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
plt.show()


#%%
best_validation = episode(best_gains, plant_tau, plant_lift_scale, fan, run_type=0)
fig, ax = plt.subplots(3, 1, figsize=(9, 10))
ax[0].plot(time, best_validation[:, 0])
ax[0].plot(time, reference, 'k--', label='Reference')
ax[1].plot(time, np.rad2deg(best_validation[:, 1]))
ax[2].plot(time, best_validation[:, 6], label='Actual fan')
ax[0].set_ylabel('Lift (g)')
ax[1].set_ylabel('Pitch (deg)')
ax[2].set_ylabel('Duty (%)')
ax[2].set_xlabel('Time (s)')
plt.tight_layout()
plt.savefig(folder / 'policy_alphacontinuous.png', dpi=150)
plt.show()


#%%

L_twin_list = []
for k in range(len(coefficients)):
    L_twin = np.zeros_like(table)
    for i in range(len(duties)):
        duty_i = duties[i]
        L_twin_tmp,L_polar_tmp = [],[]
        for j in range(len(angles)):
            angle_j = angles[j]
            L_twin[i,j] = twin_lift(angle_j, duty_i, coefficients[k])
    L_twin_list.append(L_twin) 
    
for k in range(len(coefficients)):
    plt.figure()
    for i in range(len(duties)):
        line, = plt.plot(np.rad2deg(angles), table[i,:], '.-', label=f'polar: d = {duties[i]}')
        plt.plot(np.rad2deg(angles), L_twin_list[k][i,:], '--',
                 color=line.get_color(), label=f'twin: d = {duties[i]}')
    plt.legend()
    plt.grid()
    plt.xlabel('alpha (deg)')
    plt.ylabel('L (g)')

        
