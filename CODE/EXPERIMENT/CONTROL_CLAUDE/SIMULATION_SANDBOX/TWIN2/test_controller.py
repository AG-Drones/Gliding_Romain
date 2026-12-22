"""Lift PI -> angle -> LQR -> pulses, with ideal force and angle measurements."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_discrete_are
from controller import LiftPI, wing_model, pulse_command

# %% Settings
dt, duration  = 0.005, 15.
pi_dt, lqr_dt = 0.2, 0.005
kp, ki        = 1., 4.                         # PI gains, degrees per normalized error
# Fast-inner-loop check: max(dL/dalpha)/40 * (2*kp + ki*pi_dt) < 2, alpha in degrees.
motor_step    = np.deg2rad(0.225)
angle_limit   = np.deg2rad(12.)
max_pulses    = 1                         # Pulses applied at each LQR update
fan_tau       = 2.6
folder        = Path(__file__).resolve().parent
time          = np.arange(0., duration, dt)

# reference     = np.where((time >= 4.) & (time < 8.), 40., 20.)  # gram-force
# fan = np.full(time.size, 40.)

reference = np.full(time.size, 40.)  # Constant lift target
fan = np.full(time.size, 40.)
fan[(time >= 5.) & (time < 15.)] = 50.

# Calibration 37, two repeats, with the still-air lift offset subtracted.
polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']


def lift(alpha, duty):
    return np.interp(duty, duties, [np.interp(alpha, angles, row) for row in table])


# %% Initial trim and fixed LQR, designed for the selected update period
# Invert the polar at fixed nominal duty, independent of subsequent fan disturbances.
nominal_pitch = np.interp(reference, [lift(a, fan[0]) for a in angles], angles)
trim = nominal_pitch[0]
state = np.array([trim, 0., trim])        # Wing angle, angular rate, motor angle
policy = LiftPI(kp, ki)
target = trim
A, B = wing_model(dt, motor_step)
pi_steps, lqr_steps = round(pi_dt / dt), round(lqr_dt / dt)
Ad = np.linalg.matrix_power(A, lqr_steps)
Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
slope = (lift(trim + 1e-4, fan[0]) - lift(trim - 1e-4, fan[0])) / 2e-4
Q = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2,
             0.05 / np.deg2rad(12.)**2])
R = np.array([[0.0]])                   # LQR pulse effort penalty
P = solve_discrete_are(Ad, Bd, Q, R)
gain = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()

# %% Simulation. Log the current measurement and pulse before advancing the plant.
history = np.zeros((time.size, 7))
effective_fan = fan[0]
for k, t in enumerate(time):
    measured_lift = lift(state[0], effective_fan)
    if k % pi_steps == 0:
        nominal_pitch = np.interp(reference, [lift(a, effective_fan) for a in angles], angles)
        target = policy.command(measured_lift, reference[k], pi_dt, angle_limit, nominal_pitch[k])
    pulses = 0
    if k % lqr_steps == 0:
        pulses = pulse_command(state, target, gain, motor_step, angle_limit, max_pulses)
    history[k] = measured_lift, *state, target, pulses, effective_fan
    state = A @ state + B.ravel() * pulses
    effective_fan += dt * (fan[k] - effective_fan) / fan_tau

measured, alpha, rate, motor, target, pulses, effective_fan = history.T
rmse = np.sqrt(np.mean((measured - reference)**2))
print(f'Lift tracking RMSE = {rmse:.2f} gram-force')
np.savez(folder / 'controller_test.npz', time=time, reference=reference, lift=measured,
         alpha=alpha, rate=rate, motor=motor, alpha_cmd=target, pulses=pulses,
         fan_command=fan, effective_fan=effective_fan, kp=kp, ki=ki,
         pi_dt=pi_dt, lqr_dt=lqr_dt, dt=dt)

# %% Plots
plt.close('all')
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 7))
ax[0].plot(time, reference, '--', label='Reference')
ax[0].plot(time, measured, label='Measured')
ax[0].set_ylabel('Lift (gf)')
ax[0].set_title(f'PI + LQR simulation, RMSE = {rmse:.2f} gf')
ax[1].plot(time, np.rad2deg(alpha), label='Wing')
ax[1].plot(time, np.rad2deg(target), '--', label='Target')
ax[1].plot(time, np.rad2deg(motor), label='Motor', alpha=0.6)
ax[1].set_ylabel('Angle (deg)')
ax[2].step(time, pulses, where='post', label='Applied motor pulses')
ax[2].set_ylabel('Pulses')
ax[2].set_xlabel('Time (s)')
for axis in ax:
    axis.grid(True, alpha=0.3)
    axis.legend()
fig.tight_layout()
fig.savefig(folder / 'controller_test.png', dpi=150)
plt.show()

plt.figure(); plt.plot(time,effective_fan)
