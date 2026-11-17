"""Test every gain pair on the benchmark's simulated plant and map its cost."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.linalg import solve_discrete_are
from controller import LiftPI, wing_model, pulse_command

# %% Settings (same plant, controller and disturbance as test_benchmark.py)
kp_grid, ki_grid = np.linspace(-5., 20., 21), np.linspace(-5., 20., 21)
plant_tau, controller_tau = 2.6, 1.3
dt, duration, pi_dt, lqr_dt = 0.005, 15., 0.2, 0.005
motor_step, angle_limit = np.deg2rad([0.225, 12.])
max_pulses = 1
folder = Path(__file__).resolve().parent
time = np.arange(0., duration, dt)
reference = np.full(time.size, 40.)
fan = np.where(time >= 5., 50., 40.)
polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'], polar['angle_grid'], polar['lift_table']


def lift(alpha, duty):
    return np.interp(duty, duties, [np.interp(alpha, angles, row) for row in table])


# %% Initial trim and fixed inner LQR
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


def episode(kp, ki):
    state = initial_state.copy()
    actual_fan = estimated_fan = fan[0]
    policy = LiftPI(kp, ki)
    target = trim
    history = np.zeros((time.size, 8))
    for k, command in enumerate(fan):
        measured_lift = lift(state[0], actual_fan)
        if k % pi_steps == 0:
            nominal_pitch = np.interp(reference[k],
                [lift(a, estimated_fan) for a in angles], angles)
            target = policy.command(measured_lift, reference[k], pi_dt, angle_limit, nominal_pitch)
        pulses = 0
        if k % lqr_steps == 0:
            pulses = pulse_command(state, target, gain, motor_step, angle_limit, max_pulses)
        history[k] = measured_lift, *state, target, pulses, actual_fan, estimated_fan
        state = A @ state + B.ravel() * pulses
        actual_fan += dt * (command - actual_fan) / plant_tau
        estimated_fan += dt * (command - estimated_fan) / controller_tau
    return history


# %% Exhaustive sweep; each episode starts from the same settled state
costs = np.zeros((len(kp_grid), len(ki_grid)))
costs_2 = np.zeros((len(kp_grid), len(ki_grid)))
best_cost = np.inf
for i, kp in enumerate(kp_grid):
    for j, ki in enumerate(ki_grid):
        history = episode(kp, ki)
        costs[i, j] = np.mean((history[:, 0] - reference)**2) 
        alpha_cmd = np.rad2deg(history[::pi_steps, 4])
        costs_2[i, j] = np.mean(np.diff(alpha_cmd)**2)

        if costs[i, j] < best_cost:
            best_cost, best_history = costs[i, j], history
    print(f'Kp={kp:g}: {i + 1}/{len(kp_grid)} rows completed', flush=True)

i, j = np.unravel_index(np.argmin(costs), costs.shape)
best_kp, best_ki = kp_grid[i], ki_grid[j]
print(f'Best Kp={best_kp:g}, Ki={best_ki:g}: J={best_cost:.6f} gf^2, '
      f'RMSE={np.sqrt(best_cost):.3f} gf')
np.savez_compressed(folder / 'plant_cost_map.npz', kp_grid=kp_grid, ki_grid=ki_grid,
    costs=costs, rmse=np.sqrt(costs), best_kp=best_kp, best_ki=best_ki,
    best_history=best_history, time=time, reference=reference, fan=fan,
    plant_tau=plant_tau, controller_tau=controller_tau, dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt,
    motor_step=motor_step, angle_limit=angle_limit, max_pulses=max_pulses, gain=gain)
kp_mesh, ki_mesh = np.meshgrid(kp_grid, ki_grid, indexing='ij')
np.savetxt(folder / 'plant_cost_map.csv',
    np.column_stack([kp_mesh.ravel(), ki_mesh.ravel(), costs.ravel(), np.sqrt(costs).ravel()]),
    delimiter=',', header='Kp,Ki,cost_gf_squared,RMSE_gf', comments='')

# %% Colour scale is logarithmic; saved costs are the original MSE values
plt.close('all')
fig, ax = plt.subplots(figsize=(8, 6))
image = ax.pcolormesh(kp_grid, ki_grid, costs.T, shading='nearest', norm=LogNorm())
ax.plot(best_kp, best_ki, 'r*', markersize=14,
        label=f'Best: Kp={best_kp:g}, Ki={best_ki:g}')
ax.set_xlabel('Kp')
ax.set_ylabel('Ki')
ax.set_title('Simulated plant: mean squared lift tracking error')
ax.legend()
fig.colorbar(image, ax=ax, label=r'Cost $J$ (gf$^2$), logarithmic colour scale')
fig.tight_layout()
fig.savefig(folder / 'plant_cost_map.png', dpi=150)
plt.show()


fig, ax = plt.subplots(figsize=(8, 6))
image = ax.pcolormesh(kp_grid, ki_grid, costs_2.T, shading='nearest', norm=LogNorm())
ax.plot(best_kp, best_ki, 'r*', markersize=14,
        label=f'Best: Kp={best_kp:g}, Ki={best_ki:g}')
ax.set_xlabel('Kp')
ax.set_ylabel('Ki')
ax.set_title('Simulated plant: mean squared lift tracking error')
ax.legend()
fig.colorbar(image, ax=ax, label=r'Cost $J$ (gf$^2$), logarithmic colour scale')
fig.tight_layout()
fig.savefig(folder / 'plant_cost_map.png', dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(8, 6))
image = ax.pcolormesh(kp_grid, ki_grid, costs.T + costs_2.T, shading='nearest', norm=LogNorm())
ax.plot(best_kp, best_ki, 'r*', markersize=14,
        label=f'Best: Kp={best_kp:g}, Ki={best_ki:g}')
ax.set_xlabel('Kp')
ax.set_ylabel('Ki')
ax.set_title('Simulated plant: mean squared lift tracking error')
ax.legend()
fig.colorbar(image, ax=ax, label=r'Cost $J$ (gf$^2$), logarithmic colour scale')
fig.tight_layout()
fig.savefig(folder / 'plant_cost_map.png', dpi=150)
plt.show()
