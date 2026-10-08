"""Follow-lift MPC: fixed simulated plant, initially wrong twin, after-run fits.

The plant retains this script's calibrated force table and wing/fan constants.
Importing the module does not load calibration, run experiments or open plots.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
from jaxopt import LBFGSB
import numpy as np

from reference_lift import L_ref_np, L_ref_jax
import reference_lift as lift_reference

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / 'EXPERIMENT' / 'followLift' / 'MPC'))
from experiment_twin import initial_polar as compress_polar, fit_polar, fit_wing, polar_features

jax.config.update('jax_enable_x64', False)

# Original simulated environment: these coefficients are never fitted/updated.
Tf = 15.0
dt = dt_control = 0.005
dT_sampling = 0.01
zeta_opt, wn_opt, b1_opt = 0.029, 109.44, -5.12
a0, a1, b0, b1 = wn_opt**2, 2*zeta_opt*wn_opt, wn_opt**2, b1_opt
delta_theta = np.deg2rad(0.225)
duty_fan_step, tau_fan_duty_step = [10, 20], [2.6, 2.6]
td = 0.0
U_min, U_max = 30.0, 50.0
action_n = np.array([20, 15, 10, 7, 5, 2, 1, 0, 1, 2, 5, 7, 10, 15, 20])
u_min, u_max = -float(action_n.max()), float(action_n.max())
CALIBRATION_NUM_w = CALIBRATION_NUM_p = 37

# Original reference and MPC weights, including the current local w_alpha edit.
th, dT_sc_control = 1.5, 0.2
w_alpha, w_U = 0.5, 0.0
w_smooth_cost_step = w_smooth_cost_duty = 0.0
maxiter, tol = 20, 1e-2
control_stride = round(dT_sc_control / dt)
force_stride = round(dT_sampling / dt)

# Controlled initial mismatch. Plant truth is used only for initialization
# and diagnostic comparisons; it is never passed as an identification target.
twin_wing_scale = np.array([0.85, 1.30, 1.15, 0.70])  # a0, a1, b0, b1
twin_polar_scale = np.array([1.30, 0.70, 1.25, 0.80, 0.75, 1.30]) #np.array([1.10, 0.80, 1.15, 0.80, 0.85, 1.20])
twin_lift_offset = 5.0  # gram-force, added to the initial c0


def load_polar():
    """Original lc calibration and no-flow-corrected lift table [gf]."""
    import joblib
    from UTILS.utils import loadPolarData
    weights = HERE.parent / 'calibration_data' / 'weight_output' / f'CALIBRATION_{CALIBRATION_NUM_w}'
    folder = HERE.parent / 'calibration_data' / f'polar_{CALIBRATION_NUM_p}'
    ridge = dict(model=joblib.load(weights / 'ridge_model.joblib'),
                 scaler=joblib.load(weights / 'x_scaler.joblib'), basis_type='lc')
    duty = np.array([30., 35., 40., 45., 50.])
    pitch, _, forces, lift_zero, _ = loadPolarData(
        [0, *duty.astype(int)], 2, ridge, removeOulier=True, folder_polar=str(folder) + '/')
    table = np.asarray([force[0, :] - lift_zero(angles)
                        for force, angles in zip(forces, pitch)], dtype=float)
    return duty, np.deg2rad(np.asarray(pitch[0], dtype=float)), table


def fast_interp_jax(U, theta, U_grid, theta_grid, values):
    """Original bilinear polar, used only by the simulated plant."""
    Uc = jnp.clip(U, U_grid[0], U_grid[-1])
    tc = jnp.clip(theta, theta_grid[0], theta_grid[-1])
    i = jnp.clip(jnp.searchsorted(U_grid, Uc, side='right')-1, 0, len(U_grid)-2)
    j = jnp.clip(jnp.searchsorted(theta_grid, tc, side='right')-1, 0, len(theta_grid)-2)
    r = (Uc-U_grid[i])/(U_grid[i+1]-U_grid[i])
    s = (tc-theta_grid[j])/(theta_grid[j+1]-theta_grid[j])
    return ((1-r)*(1-s)*values[i, j] + r*(1-s)*values[i+1, j]
            + (1-r)*s*values[i, j+1] + r*s*values[i+1, j+1])


def twin_lift_jax(U, theta, coefficients):
    """Six-coefficient local lift polar; same basis as the bench estimator."""
    x = jnp.clip(theta, -np.deg2rad(15), np.deg2rad(15))/np.deg2rad(15)
    z = (jnp.clip(U, U_min, U_max)-40.0)/10.0
    return jnp.dot(jnp.array([1., x, x*x, z, x*z, z*z]), coefficients)


def predict_dynamics_jax(state, pulse, wing_coeff):
    """Original semi-implicit Euler step; coefficients are an explicit input."""
    theta, rate, motor = state
    a0_, a1_, b0_, b1_ = wing_coeff
    motor_next = motor + pulse*delta_theta
    acceleration = -a1_*rate-a0_*theta+b1_*pulse*delta_theta/dt+b0_*motor_next
    rate_next = rate+dt*acceleration
    return jnp.array([theta+dt*rate_next, rate_next, motor_next])


def update_fan_delay_jax(command, effective, buffer):
    buffer_next = jnp.concatenate((buffer[1:], jnp.reshape(command, (1,))))
    delayed = buffer_next[0] if round(td/dt) > 0 else command
    effective_next = effective+dt*(delayed-effective)/tau_fan_duty_step[0]
    return effective_next, buffer_next


def make_controller(horizon=th, max_iterations=maxiter):
    """Bounded multi-action MPC; only the twin arrays enter its predictions."""
    count = round(horizon/dt)
    if count < 1 or not np.isclose(count*dt, horizon):
        raise ValueError('horizon must be a positive multiple of dt')
    n_actions = int(np.ceil(count/control_stride))
    lower = jnp.tile(jnp.array([u_min, U_min]), n_actions)
    upper = jnp.tile(jnp.array([u_max, U_max]), n_actions)

    def cost(controls, state0, t_curr, effective0, buffer0, polar, wing):
        motor_sequence, fan_sequence = controls[0::2], controls[1::2]

        def step(carry, k):
            state, effective, buffer, pending = carry
            index = jnp.minimum(k//control_stride, n_actions-1)
            pending = jnp.where(k % control_stride == 0, motor_sequence[index], pending)
            pulse = jnp.clip(pending, -1., 1.)
            state = predict_dynamics_jax(state, pulse, wing)
            effective, buffer = update_fan_delay_jax(fan_sequence[index], effective, buffer)
            lift = twin_lift_jax(effective, state[0], polar)
            error = lift-L_ref_jax(t_curr+(k+1)*dt)
            value = error**2+w_alpha*state[0]**2+w_U*effective**2
            # The quadratic twin is fitted only within +/-15 degrees.
            value += 1e6*jnp.maximum(jnp.abs(state[0])-np.deg2rad(15), 0.)**2
            return (state, effective, buffer, pending-pulse), value

        _, values = jax.lax.scan(step, (state0, effective0, buffer0, jnp.array(0.)), jnp.arange(count))
        return (jnp.sum(values)+w_smooth_cost_step*jnp.sum(jnp.diff(motor_sequence)**2)
                +w_smooth_cost_duty*jnp.sum(jnp.diff(fan_sequence)**2))

    solver = LBFGSB(fun=cost, maxiter=max_iterations, tol=tol, jit=True)

    @jax.jit
    def solve(guess, state, current_time, effective, buffer, polar, wing):
        solution = solver.run(jnp.clip(guess, lower, upper), bounds=(lower, upper),
                              state0=state, t_curr=current_time, effective0=effective,
                              buffer0=buffer, polar=polar, wing=wing)
        return solution.params, solution.state.iter_num, solution.state.value
    return solve


def plant_step(state, pulse, wing):
    """NumPy plant step, independent of the MPC's parameter arrays/JAX cache."""
    theta, rate, motor = state
    motor_next = motor+pulse*delta_theta
    acceleration = -wing[1]*rate-wing[0]*theta+wing[3]*pulse*delta_theta/dt+wing[2]*motor_next
    rate_next = rate+dt*acceleration
    return np.array([theta+dt*rate_next, rate_next, motor_next])


def run_simulation(*, repetitions=5, duration=Tf, horizon=th, max_iterations=maxiter,
                   noise_lift=0.2, noise_angle_deg=0.01, seed=7, update_twin=True,
                   output=None, verbose=False, polar_data=None,
                   initial_wing=None, initial_polar=None):
    """Repeat closed-loop trials; fit only measured signals after each trial."""
    n_steps = round(duration/dt)
    if repetitions < 1 or n_steps < 1 or not np.isclose(n_steps*dt, duration):
        raise ValueError('positive repetitions and a duration divisible by dt are required')
    if noise_lift < 0 or noise_angle_deg < 0 or max_iterations < 1:
        raise ValueError('invalid noise level or solver iteration count')
    duty_grid, angle_grid, lift_table = (load_polar() if polar_data is None else polar_data)
    duty_grid, angle_grid, lift_table = [np.asarray(v, dtype=float).copy()
                                         for v in (duty_grid, angle_grid, lift_table)]
    plant_wing = np.array([a0, a1, b0, b1])
    polar_reference = compress_polar(angle_grid, duty_grid, lift_table)
    wing = plant_wing*twin_wing_scale if initial_wing is None else np.asarray(initial_wing).copy()
    polar = (polar_reference*twin_polar_scale+np.array([twin_lift_offset, 0, 0, 0, 0, 0])
             if initial_polar is None else np.asarray(initial_polar).copy())
    if (wing.shape != (4,) or polar.shape != (6,) or np.any(wing[:3] <= 0)
            or not np.all(np.isfinite(np.r_[wing, polar]))
            or dt*dt*wing[0]+2*dt*wing[1] >= 4):
        raise ValueError('invalid initial twin or unstable discrete wing model')
    for frozen in (plant_wing, duty_grid, angle_grid, lift_table):
        frozen.setflags(write=False)
    polar_grid_features = polar_features(angle_grid[None, :], duty_grid[:, None])
    polar_domain = np.abs(angle_grid) <= np.deg2rad(15)+1e-10
    polar_error = lambda c: float(np.sqrt(np.mean(((polar_grid_features @ c-lift_table)[:, polar_domain])**2)))
    plant_lift = jax.jit(lambda U, theta: fast_interp_jax(
        U, theta, jnp.asarray(duty_grid), jnp.asarray(angle_grid), jnp.asarray(lift_table)))
    solve = make_controller(horizon, max_iterations)
    n_actions = int(np.ceil(round(horizon/dt)/control_stride))
    buffer_length = max(round(td/dt)+1, 2)
    history = dict(runs=[], plant_wing=plant_wing, plant_polar_reference=polar_reference,
                   initial_wing=wing.copy(), initial_polar=polar.copy(),
                   wing_history=[wing.copy()], polar_history=[polar.copy()],
                   polar_grid_rmse=[polar_error(polar)],
                   config=dict(repetitions=repetitions, duration=duration, dt=dt,
                               control_interval=dT_sc_control, force_interval=dT_sampling,
                               horizon=horizon, max_iterations=max_iterations,
                               noise_lift_gf=noise_lift, noise_angle_deg=noise_angle_deg,
                               seed=seed, update_twin=update_twin, fan_tau=tau_fan_duty_step[0],
                               fan_dead_time=td, force_units='gram-force',
                               w_alpha=w_alpha, w_U=w_U,
                               w_smooth_step=w_smooth_cost_step, w_smooth_duty=w_smooth_cost_duty,
                               reference_case=lift_reference.ref,
                               wing_order=['a0', 'a1', 'b0', 'b1']))
    rng = np.random.default_rng(seed)
    output = None if output is None else Path(output)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        np.savez(output / 'plant.npz', wing=plant_wing, duty_grid=duty_grid,
                 angle_grid=angle_grid, lift_table=lift_table, polar_reference=polar_reference)

    # Compile before timing trials. Explicit twin inputs are reused each episode.
    guess = jnp.asarray(np.tile([0., U_min], n_actions), dtype=jnp.float32)
    warm = solve(guess, jnp.zeros(3), jnp.array(0.), jnp.array(U_min),
                 jnp.full(buffer_length, U_min), jnp.asarray(polar, dtype=jnp.float32),
                 jnp.asarray(wing, dtype=jnp.float32))
    warm[0].block_until_ready()

    for episode in range(repetitions):
        before = time.perf_counter()
        state = np.zeros(3)
        effective = estimated_effective = U_min
        fan_buffer = np.full(buffer_length, U_min)
        guess = np.tile([0., U_min], n_actions)
        frozen_polar = jnp.asarray(polar, dtype=jnp.float32)
        frozen_wing = jnp.asarray(wing, dtype=jnp.float32)
        measured_theta = rng.normal(0., np.deg2rad(noise_angle_deg))
        run = {key: [] for key in ('time', 'theta_true', 'theta_measured', 'theta_rate_measured',
             'motor_angle', 'pulse', 'fan_command', 'effective_duty', 'lift_true', 'lift_measured',
             'force_t', 'force_theta', 'force_lift', 'force_duty', 'motor_t', 'motor_event_angle',
             'mpc_time', 'mpc_actions', 'mpc_cost', 'mpc_iterations', 'mpc_solve_seconds')}
        run.update(twin_wing_before=wing.copy(), twin_polar_before=polar.copy())
        run['motor_t'].append(0.)
        run['motor_event_angle'].append(0.)
        outcome = 'completed'
        pending = 0
        command = U_min
        rate_estimate = 0.
        for k in range(n_steps+1):
            current_time = k*dt
            true_lift = float(plant_lift(effective, state[0]))
            measured_lift = true_lift+rng.normal(0., noise_lift)
            for key, value in dict(time=current_time, theta_true=state[0],
                theta_measured=measured_theta, theta_rate_measured=rate_estimate,
                motor_angle=state[2], pulse=0, fan_command=command,
                effective_duty=effective, lift_true=true_lift, lift_measured=measured_lift).items():
                run[key].append(value)
            if k % force_stride == 0:
                for key, value in zip(('force_t', 'force_theta', 'force_lift', 'force_duty'),
                                      (current_time, measured_theta, measured_lift, estimated_effective)):
                    run[key].append(value)
            if not np.all(np.isfinite(state)) or abs(state[0]) > np.deg2rad(17):
                outcome = 'pitch_limit_or_nonfinite_state'
                break
            if k == n_steps:
                break
            if k % control_stride == 0:
                if len(run['theta_measured']) >= 5:
                    rate_estimate = float(np.polyfit(np.arange(5)*dt, run['theta_measured'][-5:], 1)[0])
                run['theta_rate_measured'][-1] = rate_estimate
                # MPC sees encoder-derived state and known commands, never true wing rate.
                measured_state = jnp.array([measured_theta, rate_estimate, state[2]], dtype=jnp.float32)
                solve_start = time.perf_counter()
                controls, iterations, cost = solve(jnp.asarray(guess, dtype=jnp.float32),
                    measured_state, jnp.array(current_time, dtype=jnp.float32),
                    jnp.array(estimated_effective, dtype=jnp.float32), jnp.asarray(fan_buffer, dtype=jnp.float32),
                    frozen_polar, frozen_wing)
                controls = np.asarray(controls)
                if not np.all(np.isfinite(controls)) or not np.isfinite(float(cost)):
                    outcome = 'solver_failure'
                    break
                pending = int(np.clip(np.round(controls[0]), u_min, u_max))
                command = float(np.clip(controls[1], U_min, U_max))
                run['mpc_time'].append(current_time)
                run['mpc_actions'].append([pending, command])
                run['mpc_iterations'].append(int(iterations))
                run['mpc_cost'].append(float(cost))
                run['mpc_solve_seconds'].append(time.perf_counter()-solve_start)
                guess[:-2] = controls[2:]
                guess[-2:] = [0., controls[-1]]
            pulse = int(np.clip(pending, -1, 1))
            pending -= pulse
            run['pulse'][-1], run['fan_command'][-1] = pulse, command
            state = plant_step(state, pulse, plant_wing)
            if pulse:
                # End-of-step convention matches the discrete identification replay.
                run['motor_t'].append((k+1)*dt)
                run['motor_event_angle'].append(state[2])
            fan_buffer = np.r_[fan_buffer[1:], command]
            delayed = fan_buffer[0] if round(td/dt) > 0 else command
            effective += dt*(delayed-effective)/tau_fan_duty_step[0]
            estimated_effective += dt*(delayed-estimated_effective)/tau_fan_duty_step[0]
            measured_theta = state[0]+rng.normal(0., np.deg2rad(noise_angle_deg))

        for key, value in list(run.items()):
            if isinstance(value, list):
                run[key] = np.asarray(value)
        run['outcome'] = outcome
        run['tracking_rmse'] = float(np.sqrt(np.mean((run['lift_true']-L_ref_np(run['time']))**2)))
        skipped = dict(accepted=False, reason='twinning disabled' if not update_twin else outcome)
        run['polar_report'], run['wing_report'] = skipped.copy(), skipped.copy()
        if update_twin and outcome == 'completed':
            # Fit measurements only. Truth is retained solely for diagnostic plots.
            in_domain = np.abs(run['force_theta']) <= np.deg2rad(15)
            polar, run['polar_report'] = fit_polar(run['force_theta'][in_domain],
                run['force_duty'][in_domain], run['force_lift'][in_domain], polar)
            wing, run['wing_report'] = fit_wing(run['time'], run['theta_measured'],
                run['motor_t'], run['motor_event_angle'], wing, model_dt=dt, integration='semi_implicit')
        run['twin_wing_after'], run['twin_polar_after'] = wing.copy(), polar.copy()
        run['elapsed_seconds'] = time.perf_counter()-before
        history['runs'].append(run)
        history['wing_history'].append(wing.copy())
        history['polar_history'].append(polar.copy())
        history['polar_grid_rmse'].append(polar_error(polar))
        if verbose:
            print(f'Run {episode+1}/{repetitions}: tracking RMSE={run["tracking_rmse"]:.3f} gf; '
                  f'polar: {run["polar_report"]["reason"]}; wing: {run["wing_report"]["reason"]}', flush=True)
        if output is not None:
            np.savez_compressed(output / f'run_{episode+1:03d}.npz',
                                **{k: v for k, v in run.items() if isinstance(v, np.ndarray)})
        if outcome != 'completed':
            break
    for key in ('wing_history', 'polar_history', 'polar_grid_rmse'):
        history[key] = np.asarray(history[key])
    if output is not None:
        np.savez(output / 'twin_history.npz', wing=history['wing_history'], polar=history['polar_history'],
                 plant_wing=plant_wing, polar_reference=polar_reference, polar_grid_rmse=history['polar_grid_rmse'])
        summary = dict(config=history['config'], runs=[{
            key: run[key] for key in ('outcome', 'tracking_rmse', 'polar_report', 'wing_report', 'elapsed_seconds')}
            for run in history['runs']])
        (output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return history


#%% RUN


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repetitions', type=int, default=35)
parser.add_argument('--duration', type=float, default=Tf)
parser.add_argument('--horizon', type=float, default=th)
parser.add_argument('--max-iterations', type=int, default=maxiter)
parser.add_argument('--noise-lift', type=float, default=10, help='force noise standard deviation [gf]')
parser.add_argument('--noise-angle-deg', type=float, default=0.01)
parser.add_argument('--seed', type=int, default=7)
parser.add_argument('--no-twinning', action='store_true', help='keep the initial wrong twin fixed')
parser.add_argument('--no-plot', action='store_true', help='save figures without opening windows')
parser.add_argument('--output', type=Path, default=HERE / 'SIM_RESULTS' / ('twin_'+time.strftime('%Y%m%d_%H%M%S')))
args = parser.parse_args()
history = run_simulation(repetitions=args.repetitions, duration=args.duration, horizon=args.horizon,
    max_iterations=args.max_iterations, noise_lift=args.noise_lift, noise_angle_deg=args.noise_angle_deg,
    seed=args.seed, update_twin=not args.no_twinning, output=args.output, verbose=True)


#%% Plot
def plot_results(history, output=None, show=True):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 9),
        sharex=True,
        constrained_layout=True
    )

    # ---------------------------------------------------------
    # Run progression: early = light, late = dark
    # ---------------------------------------------------------
    n_runs = len(history['runs'])   

    base_cmap = plt.cm.Blues
    run_cmap = LinearSegmentedColormap.from_list(
        "run_progression",
        base_cmap(np.linspace(0.25, 0.95, 256))
    )

    run_colors = [
        run_cmap(i / max(n_runs - 1, 1))
        for i in range(n_runs)
    ]

    # ---------------------------------------------------------
    # Experiment results
    # ---------------------------------------------------------
    for i, run in enumerate(history['runs']):
        color = run_colors[i]

        axes[0].plot(
            run['time'],
            run['lift_true'],
            color=color,
            label=f'Run {i+1}',
            linewidth=1.8,
        )

        axes[1].plot(
            run['time'],
            np.rad2deg(run['theta_true']),
            color=color,
            linewidth=1.8,
        )

        axes[2].plot(
            run['time'],
            run['effective_duty'],
            color=color,
            linewidth=1.8,
        )

    # Reference
    times = history['runs'][0]['time']
    axes[0].plot(
        times,
        L_ref_np(times),
        'k--',
        linewidth=2,
        label='Reference'
    )

    for axis, label in zip(
        axes,
        ('Lift [gf]',
         'Wing pitch [deg]',
         'Effective fan duty [%]')
    ):
        axis.set_ylabel(label)
        axis.grid(True, alpha=.3)

    axes[0].legend(ncol=3)
    axes[-1].set_xlabel('Time in experiment [s]')

    fig.suptitle(
        'Fixed simulated plant; MPC twin updated between experiments'
    )

    # ---------------------------------------------------------
    # Learning plots
    # ---------------------------------------------------------
    learning, ax = plt.subplots(
        1, 4,
        figsize=(13, 4),
        constrained_layout=True
    )

    for i, name in enumerate(('a0', 'a1', 'b0', 'b1')):
        ax[0].plot(
            history['wing_history'][:, i] /
            history['plant_wing'][i],
            'o-',
            label=name
        )

    ax[0].axhline(
        1.,
        color='k',
        ls='--',
        label='Plant'
    )

    ax[0].set_ylabel(
        'Twin coefficient / plant coefficient'
    )
    ax[0].legend()

    ax[1].plot(
        history['polar_grid_rmse'],
        'o-'
    )
    ax[1].set_ylabel(
        'Polar RMSE over calibration grid [gf]'
    )

    ax[2].plot(
        np.arange(1, len(history['runs']) + 1),
        [r['tracking_rmse'] for r in history['runs']],
        'o-'
    )
    ax[2].set_ylabel('Tracking RMSE [gf]')

    for i, name in enumerate(
        ('c0', 'c1', 'c2', 'c3', 'c4', 'c5')
    ):
        ax[3].plot(
            history['polar_history'][:, i],
            'o-',
            label=name
        )

    for panel in ax:
        panel.set_xlabel(
            'Completed experiment (0 = initial twin)'
        )
        panel.grid(True, alpha=.3)

    # ---------------------------------------------------------
    # Save / show
    # ---------------------------------------------------------
    if output is not None:
        fig.savefig(
            Path(output) / 'lift_tracking.png',
            dpi=150
        )
        learning.savefig(
            Path(output) / 'twin_learning.png',
            dpi=150
        )

    if show:
        plt.show()
    else:
        plt.close(fig)
        plt.close(learning)
plot_results(history, args.output, show=not args.no_plot)
print(f'Saved simulation and identification results to {args.output}')


#### Twin
import matplotlib.pyplot as plt

alpha_deg = np.linspace(-15, 15, 100)
alpha_rad = jnp.asarray(np.deg2rad(alpha_deg))

# Exact polar table used by this simulation.
with np.load(Path(args.output) / "plant.npz") as plant:
    duty_grid = jnp.asarray(plant["duty_grid"])
    angle_grid = jnp.asarray(plant["angle_grid"])
    lift_table = jnp.asarray(plant["lift_table"])

twin_coeff_0 = jnp.asarray(history["runs"][0]["twin_polar_before"])
twin_coeff_last = jnp.asarray(history["runs"][-1]["twin_polar_before"])
# For the final fitted twin instead:
# twin_coeff = jnp.asarray(history["polar_history"][-1])

fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)

for duty, color in zip([30, 40, 50], ["tab:blue", "tab:orange", "tab:green"]):
    lift_plant = jax.vmap(
        lambda angle: fast_interp_jax(
            duty, angle, duty_grid, angle_grid, lift_table
        )
    )(alpha_rad)

    lift_twin_0 = jax.vmap(
        lambda angle: twin_lift_jax(duty, angle, twin_coeff_0)
    )(alpha_rad)
    
    lift_twin_last = jax.vmap(
        lambda angle: twin_lift_jax(duty, angle, twin_coeff_last)
    )(alpha_rad)

    ax.plot(alpha_deg, np.asarray(lift_plant), color=color,
            linestyle="-", label=f"Plant — {duty}%")
    ax.plot(alpha_deg, np.asarray(lift_twin_0), color=color,
            linestyle="--", label=f"Twin first it — {duty}%")
    ax.plot(alpha_deg, np.asarray(lift_twin_last), color=color,
            linestyle="-.", label=f"Twin last it — {duty}%")

ax.set(xlabel="Angle of attack [deg]", ylabel="Lift [gf]",
       xlim=(-15, 15), title="Plant and MPC twin lift polars")
ax.grid(True, alpha=0.3)
for i, run in enumerate(history["runs"]):
    ax.scatter(
        np.rad2deg(run["force_theta"]),
        run["force_lift"],
        color="0.25",
        s=10,
        alpha=0.12,
        edgecolors="none",
        zorder=3,
        label="Measured lift — all runs" if i == 0 else None,
    )

ax.legend(ncol=2)
# fig.savefig(Path(args.output) / "polar_comparison.png", dpi=150)
# if not args.no_plot:
#     plt.show()
# else:
#     plt.close(fig)

#### Noise in true lift
lift_true_last = history['runs'][-1]['lift_true']
lift_meas_last = history['runs'][-1]['lift_measured']
times = history['runs'][-1]['time']

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(times,
    lift_true_last,
    linewidth=2.2,
    label='True lift'
)
ax.plot(times,
    lift_meas_last,
    linewidth=1.8,
    linestyle='--',
    label='Measured lift'
)


ax.plot(times, L_ref_np(times), 'k--', label='Reference')

ax.set_title('True vs. Measured Lift', fontsize=14, fontweight='bold')
ax.set_xlabel('Sample')
ax.set_ylabel('Lift')

ax.grid(True, alpha=0.25)
ax.legend(frameon=False)

# Remove unnecessary borders
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

fig.tight_layout()
plt.show()

