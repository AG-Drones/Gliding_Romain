"""Bayesian PI gain search coupled to replay-based fan identification."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from controller import LiftPI, wing_model, pulse_command

from validation_fan import fan_disturbance
# %% Settings
dt, duration = 0.005, 15.
pi_dt, lqr_dt = 0.2, 0.005
baseline_gains = np.array([1., 4.])
kp_grid = np.linspace(0., 2., 9)
ki_grid = np.linspace(0., 8., 9)
n_initial, n_trials = 6, 18              # Search episodes, including initial trials
plant_tau, initial_tau = 2.6, 1.3
controller_tau = initial_tau           # Fixed policy estimator across all gain trials
twin_tau = initial_tau                 # Prediction model, updated from recorded episodes
tau_bounds = (0.3, 8.)
update_trials = (6, 12)                 # Use () for a fixed-twin comparison
plant_lift_scale = 1.
motor_step, angle_limit = np.deg2rad([0.225, 12.])
max_pulses = 1
rng = np.random.default_rng(7)
folder = Path(__file__).resolve().parent
time = np.arange(0., duration, dt)
reference = np.full(time.size, 40.)
# Fan disturbances
fan            = fan_disturbance(time,test_nb=1)
validation_fan = fan_disturbance(time,test_nb=2)

polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']

theta, mu, sigma = 100, 0., 30 #5., 0., 1.58
rng              = np.random.default_rng(0)  # Create once, outside the episode function
rho              = np.exp(-theta * lqr_dt)
noise_std        = sigma * np.sqrt((1. - rho**2) / (2. * theta))



def lift(alpha, duty):
    return np.interp(duty, duties, [np.interp(alpha, angles, row) for row in table])


# %% Fixed mechanical LQR, identical for every candidate policy
trim = np.interp(reference[0], [lift(a, fan[0]) for a in angles], angles)
initial_state = np.array([trim, 0., trim])
A, B = wing_model(dt, motor_step)
pi_steps, lqr_steps = round(pi_dt / dt), round(lqr_dt / dt)
Ad = np.linalg.matrix_power(A, lqr_steps)
Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
slope = (lift(trim + 1e-4, fan[0]) - lift(trim - 1e-4, fan[0])) / 2e-4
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
    noise = rng.normal(mu, sigma / np.sqrt(2. * theta))
    for k, command in enumerate(fan_command):
        noise = rng.normal(mu, sigma / np.sqrt(2. * theta)) if run_type == 0 else 0.
        measured_lift = lift_scale * lift(state[0], actual_fan) + noise
        if k % pi_steps == 0:
            nominal_pitch = np.interp(reference[k],
                [lift(a, estimated_fan) for a in angles], angles)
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


def replay(tau, fan_command, recorded_pulses):
    """Free prediction from the initial state using only recorded commands."""
    state = initial_state.copy()
    estimated_fan = fan_command[0]
    predicted_lift = np.zeros(time.size)
    for k, command in enumerate(fan_command):
        predicted_lift[k] = lift(state[0], estimated_fan)
        state = A @ state + B.ravel() * recorded_pulses[k]
        estimated_fan += dt * (command - estimated_fan) / tau
    return predicted_lift


def replay_loss(tau, records):
    return np.mean([np.mean((replay(tau, fan, record[:, 5]) - record[:, 0])**2)
                    for record in records])


def score(history):
    cost_1 =  float(np.mean((history[:, 0] - reference)**2)) 
    alpha_cmd = np.rad2deg(history[::pi_steps, 4])
    cost_2 = np.mean(np.diff(alpha_cmd)**2)
    return cost_1 + cost_2


# %% Score a small gain grid on the initial twin
candidates = np.array([(kp, ki) for kp in kp_grid for ki in ki_grid])
unit_gains = (candidates - candidates.min(axis=0)) / np.ptp(candidates, axis=0)
print(f'Scoring {len(candidates)} gain pairs on the twin')
twin_scores = np.array([score(episode(gains, twin_tau, 1., fan, run_type=1)) for gains in candidates])
trend = np.column_stack([np.ones(len(candidates)), twin_scores]) # rtwin
#trend = np.ones((len(candidates), 1)) # gp only
baseline_index = int(np.argmin(np.sum((candidates - baseline_gains)**2, axis=1)))
twin_best = int(np.argmin(twin_scores))
seeds = [baseline_index]
if twin_best != baseline_index:
    seeds.append(twin_best)
remaining = np.setdiff1d(np.arange(len(candidates)), seeds)
seeds += rng.choice(remaining, n_initial - len(seeds), replace=False).tolist()


def surrogate(indices, measured_scores):
    """Affine twin calibration plus a GP correction of the remaining error."""
    beta = np.linalg.lstsq(trend[indices], measured_scores, rcond=None)[0]
    residual = measured_scores - trend[indices] @ beta
    scale = max(float(np.std(residual)), 1e-6)
    # Fixed kernel parameters keep this first version simple.
    gp = GaussianProcessRegressor(kernel=Matern([0.3, 0.3], nu=2.5),
                                  alpha=1e-4, optimizer=None)
    gp.fit(unit_gains[indices], residual / scale)
    correction, std = gp.predict(unit_gains, return_std=True)
    return trend @ beta + scale * correction, scale * std


# %% Plant trials selected by expected improvement of the corrected twin score
selected, measured_scores, episodes = [], [], []
tau_trials, tau_history = [0], [twin_tau]
twin_score_history = [twin_scores.copy()]
updates = []
for trial in range(n_trials):
    if trial < n_initial:
        index = seeds[trial]
    else:
        mean, std = surrogate(selected, np.array(measured_scores))
        std = np.maximum(std, 1e-12)
        improvement = np.min(mean[selected]) - mean
        z = improvement / std
        expected_improvement = improvement * norm.cdf(z) + std * norm.pdf(z)
        expected_improvement[selected] = -np.inf
        index = int(np.argmax(expected_improvement))
        
    record = episode(candidates[index], plant_tau, plant_lift_scale, fan, run_type = 0) # real episode
    selected.append(index)
    episodes.append(record)
    measured_scores.append(score(record))
    kp, ki = candidates[index]
    if np.sqrt(measured_scores[-1]) == np.min(np.sqrt(measured_scores)):
        score_fit = 'best'
    else:
        score_fit = 'worse'
    print(f'Trial {trial + 1:2d}  Kp={kp:.2f}  Ki={ki:.2f}  RMSE={np.sqrt(measured_scores[-1]):.3f} gf: {score_fit}')

    if trial + 1 in update_trials:
        training, validation = episodes[::2], episodes[1::2]
        fit = minimize_scalar(lambda tau: replay_loss(tau, training),
                              bounds=tau_bounds, method='bounded')
        old_loss = replay_loss(twin_tau, validation)
        new_loss = replay_loss(fit.x, validation)
        previous_tau = twin_tau
        if new_loss < (old_loss-1e-3):
            twin_tau = float(fit.x)
            controller_tau = float(fit.x) # episode uses controller_tau by d
            # Refresh predictions when the fitted time constant is accepted.
            twin_scores = np.array([score(episode(gains, twin_tau, 1., fan,run_type=1)) for gains in candidates])
            trend = np.column_stack([np.ones(len(candidates)), twin_scores])
        print(f'Twin update after trial {trial + 1}  tau={previous_tau:.3f} -> {twin_tau:.3f} s')
        print(f'Validation replay RMSE {np.sqrt(old_loss):.4f} -> {np.sqrt(new_loss):.4f} gf')
        tau_trials.append(trial + 1)
        tau_history.append(twin_tau)
        twin_score_history.append(twin_scores.copy())
        # Columns: trial, previous tau, fitted tau, accepted tau, old/new validation RMSE.
        updates.append([trial + 1, previous_tau, fit.x, twin_tau, np.sqrt(old_loss), np.sqrt(new_loss)])

# %% Best measured policy and a separate validation fan profile
best_trial = int(np.argmin(measured_scores))
best_gains = candidates[selected[best_trial]]
baseline, best = episodes[0], episodes[best_trial]
baseline_validation = episode(candidates[baseline_index], plant_tau, plant_lift_scale, validation_fan,run_type=0)
best_validation = episode(best_gains, plant_tau, plant_lift_scale, validation_fan,run_type=0)
mean, std = surrogate(selected, np.array(measured_scores))
print(f'Best measured gains Kp={best_gains[0]:.2f}, Ki={best_gains[1]:.2f}')
print(f'Training RMSE {np.sqrt(score(baseline)):.3f} -> {np.sqrt(score(best)):.3f} gf')
print(f'Validation RMSE {np.sqrt(score(baseline_validation)):.3f} -> {np.sqrt(score(best_validation)):.3f} gf')
np.savez_compressed(folder / 'policy_search.npz', time=time, reference=reference,
    fan_command=fan, validation_fan=validation_fan, candidates=candidates,
    twin_scores=twin_scores, selected=selected, measured_scores=measured_scores,
    episodes=episodes, surrogate_mean=mean, surrogate_std=std, best_gains=best_gains,
    baseline_validation=baseline_validation, best_validation=best_validation,
    twin_tau=twin_tau, plant_tau=plant_tau, plant_lift_scale=plant_lift_scale,
    initial_tau=initial_tau, controller_tau=controller_tau, tau_trials=tau_trials,
    tau_history=tau_history, twin_score_history=twin_score_history, tau_updates=updates,
    initial_state=initial_state, dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt)

# %% Plots
fig, ax = plt.subplots(4, 1, figsize=(9, 10))
trials = np.arange(1, n_trials + 1)
ax[0].plot(trials, np.sqrt(measured_scores), 'o', label='Tested policy')
ax[0].plot(trials, np.sqrt(np.minimum.accumulate(measured_scores)), label='Best so far')
ax[0].set_xlabel('Plant trial')
ax[0].set_ylabel('Tracking RMSE (gf)')
ax[0].set_title(f'Twin-guided gain search, best Kp={best_gains[0]:.2f}, Ki={best_gains[1]:.2f}')
ax[1].step(tau_trials + [n_trials], tau_history + [twin_tau], where='post', label='Twin estimate')
ax[1].axhline(plant_tau, color='k', linestyle='--', label='Plant value')
ax[1].set_xlabel('Plant trial')
ax[1].set_ylabel('Fan time constant (s)')
for axis, old, new, title in [(ax[2], baseline, best, 'Training fan profile'),
                             (ax[3], baseline_validation, best_validation, 'Validation fan profile')]:
    axis.plot(time, reference, 'k--', label='Reference')
    axis.plot(time, old[:, 0], label='Baseline gains')
    axis.plot(time, new[:, 0], label='Selected gains')
    axis.set_ylabel('Lift (gf)')
    axis.set_xlabel('Time (s)')
    axis.set_title(title)
for axis in ax:
    axis.grid(True, alpha=0.3)
    axis.legend()
fig.tight_layout()
fig.savefig(folder / 'policy_search.png', dpi=150)

# %% Final surrogate mean over the whole gain grid
fig_surrogate, ax_surrogate = plt.subplots(figsize=(8, 6))
image = ax_surrogate.pcolormesh(kp_grid, ki_grid,
    mean.reshape(len(kp_grid), len(ki_grid)).T, shading='nearest', cmap='viridis')
tested_gains = candidates[selected]
ax_surrogate.scatter(tested_gains[:, 0], tested_gains[:, 1],
    c='white', edgecolors='black', s=40, label='Tested gains')
predicted_best = candidates[int(np.argmin(mean))]
ax_surrogate.scatter(*predicted_best, c='red', edgecolors='black', marker='*', s=160,
    label='Lowest predicted cost')
ax_surrogate.set_xlabel('Kp')
ax_surrogate.set_ylabel('Ki')
ax_surrogate.set_title('Final surrogate: calibrated twin + GP correction')
ax_surrogate.legend()
fig_surrogate.colorbar(image, ax=ax_surrogate, label='Surrogate mean cost J')
fig_surrogate.tight_layout()
fig_surrogate.savefig(folder / 'policy_surrogate.png', dpi=150)
plt.show()

plt.figure()
plt.plot(time,best_validation[:,-2], label='Twin')
plt.plot(time,best_validation[:,-1], label='Plant')
plt.ylabel('Duty (\%)')
plt.xlabel('Time (s)')
