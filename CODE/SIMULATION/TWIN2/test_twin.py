"""Fit the twin's fan time constant from a recorded, noise-free episode."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize_scalar
from controller import LiftPI, wing_model, pulse_command

# %% Settings
dt, duration = 0.005, 15.
pi_dt, lqr_dt = 0.2, 0.005
kp, ki = 1., 4.
plant_tau, initial_tau = 2.6, 1.3          # True plant and initial twin estimate
tau_bounds = (0.3, 8.)
motor_step, angle_limit = np.deg2rad([0.225, 12.])
max_pulses = 1
folder = Path(__file__).resolve().parent
time = np.arange(0., duration, dt)
reference = np.full(time.size, 40.)        # gram-force
fan = np.full(time.size, 40.)
fan[(time >= 5.) & (time < 15.)] = 50.
validation_fan = np.full(time.size, 40.)
validation_fan[(time >= 3.) & (time < 6.)] = 45.
validation_fan[(time >= 8.) & (time < 11.)] = 50.
polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']


def lift(alpha, duty):
    return np.interp(duty, duties, [np.interp(alpha, angles, row) for row in table])


# %% Fixed mechanical LQR and known, settled initial state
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


def episode(tau, fan_command):
    state = initial_state.copy()
    plant_fan = estimated_fan = fan_command[0]
    policy = LiftPI(kp, ki)
    target = trim
    history = np.zeros((time.size, 8))
    for k, command in enumerate(fan_command):
        measured_lift = lift(state[0], plant_fan)
        if k % pi_steps == 0:
            nominal_pitch = np.interp(reference[k],
                [lift(a, estimated_fan) for a in angles], angles)
            target = policy.command(measured_lift, reference[k], pi_dt, angle_limit, nominal_pitch)
        pulses = 0
        if k % lqr_steps == 0:
            pulses = pulse_command(state, target, gain, motor_step, angle_limit, max_pulses)
        # Columns: lift, wing angle, rate, motor angle, target, pulses, true fan, estimated fan.
        history[k] = measured_lift, *state, target, pulses, plant_fan, estimated_fan
        state = A @ state + B.ravel() * pulses
        plant_fan += dt * (command - plant_fan) / plant_tau
        estimated_fan += dt * (command - estimated_fan) / tau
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


# %% Record two episodes with the initial twin; fit on the first episode only
before = episode(initial_tau, fan)
validation = episode(initial_tau, validation_fan)
fit = minimize_scalar(lambda tau: np.mean((replay(tau, fan, before[:, 5]) - before[:, 0])**2),
                      bounds=tau_bounds, method='bounded')
fitted_tau = float(fit.x)
replay_before = replay(initial_tau, fan, before[:, 5])
replay_fitted = replay(fitted_tau, fan, before[:, 5])
validation_before = replay(initial_tau, validation_fan, validation[:, 5])
validation_fitted = replay(fitted_tau, validation_fan, validation[:, 5])
validation_rmse_before = np.sqrt(np.mean((validation_before - validation[:, 0])**2))
validation_rmse_fitted = np.sqrt(np.mean((validation_fitted - validation[:, 0])**2))
updated_tau = initial_tau
if validation_rmse_fitted < validation_rmse_before:
    updated_tau = fitted_tau

# %% Run a fresh control episode with the validated twin estimate
after = episode(updated_tau, fan)
control_rmse_before = np.sqrt(np.mean((before[:, 0] - reference)**2))
control_rmse_after = np.sqrt(np.mean((after[:, 0] - reference)**2))
print(f'Fan time constant estimated from data {initial_tau:.3f} -> {updated_tau:.3f} s')
print(f'Plant time constant for comparison {plant_tau:.3f} s')
print(f'Validation prediction RMSE {validation_rmse_before:.3f} -> {validation_rmse_fitted:.3f} gf')
print(f'Control tracking RMSE {control_rmse_before:.3f} -> {control_rmse_after:.3f} gf')
np.savez(folder / 'twin_test.npz', time=time, reference=reference, fan_command=fan,
         before=before, after=after, validation=validation, validation_fan=validation_fan,
         replay_before=replay_before, replay_fitted=replay_fitted,
         validation_before=validation_before, validation_fitted=validation_fitted,
         plant_tau=plant_tau, initial_tau=initial_tau, fitted_tau=fitted_tau, updated_tau=updated_tau,
         initial_state=initial_state, dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt, kp=kp, ki=ki)

# %% Plots
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 8))
ax[0].plot(time, reference, 'k--', label='Reference')
ax[0].plot(time, before[:, 0], label='Control before update')
ax[0].plot(time, after[:, 0], label='Control after update')
ax[0].set_ylabel('Lift (gf)')
ax[0].set_title(f'Twin fan time constant {initial_tau:.2f} -> {updated_tau:.2f} s')
ax[1].plot(time, before[:, 0], 'k', label='Recorded training lift')
ax[1].plot(time, replay_before, '--', label='Replay before fit')
ax[1].plot(time, replay_fitted, ':', linewidth=2, label='Replay after fit')
ax[1].set_ylabel('Replay lift (gf)')
ax[2].plot(time, before[:, 6], 'k', label='True plant airflow')
ax[2].plot(time, before[:, 7], '--', label='Estimate before update')
ax[2].plot(time, after[:, 7], ':', linewidth=2, label='Estimate after update')
ax[2].set_ylabel('Effective duty (%)')
ax[2].set_xlabel('Time (s)')
for axis in ax:
    axis.grid(True, alpha=0.3)
    axis.legend()
fig.tight_layout()
fig.savefig(folder / 'twin_test.png', dpi=150)
plt.show()
