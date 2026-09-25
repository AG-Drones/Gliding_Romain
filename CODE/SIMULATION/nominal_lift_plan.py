"""Offline, full-course lift planning. Existing MPC launchers are unchanged."""
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from gliding_mpc_lib import DroneDynamics, FanArrayDynamics
from gliding_mpc_lib.mpc_lift import GlidingLiftMPC


class FullCourseMPC(GlidingLiftMPC):
    """Reuse the polar, integrator, constraints and solver over the entire flight."""

    def cost(self, lifts, state, target, wind, previous_lift_n):
        states, _ = self.predict(lifts, state, wind)
        # Destination is enforced below. Prefer arriving with forward speed,
        # close to the desired height and with little vertical motion.
        final = states[-1]
        changes = jnp.diff(jnp.r_[previous_lift_n, lifts])/self.weight_n
        return (40.*(final[1]-target[1])**2 + 4.*final[3]**2
                - 10.*final[2] + self.parameters.lift_smoothness*jnp.sum(changes**2))

    def constraint_residuals(self, lifts, state, wind):
        original = super().constraint_residuals(lifts, state, wind)
        states, _ = self.predict(lifts, state, wind)
        # No reversing to claim a later crossing of the finish line.
        # The goal is the same finish-line crossing used by the simulation;
        # final height and vertical speed are preferences, not new hard limits.
        return jnp.concatenate([original, states[:, 2]-1.e-3,
                                states[-1:, 0]-self.course.finish_x_m])


@dataclass
class NominalPlan:
    time_s: np.ndarray
    states: np.ndarray
    lift_n: np.ndarray
    drag_n: np.ndarray
    alpha_rad: np.ndarray
    feasible: bool
    constraint_violation: float
    solver_converged: bool

    def save(self, path):
        """Include status so an unsuccessful candidate cannot masquerade as a reference."""
        np.savez(path, **vars(self))


def plan_full_course(controller, initial_state, target_state,
                     durations_s=(3., 4., 5.), verbose=True):
    """Try fixed arrival times with zero wind; return a validated plan or candidate.

    Failure means no feasible plan was found, not proof of unreachability.
    Uses the supplied controller's exact polar, fan, limits and model time step.
    """
    if controller.course is None:
        raise ValueError('Full-course planning requires an obstacle course')
    if not durations_s:
        raise ValueError('Provide at least one arrival time')
    candidates = []
    for duration in durations_s:
        simulation = replace(controller.simulation, horizon_s=duration)
        planner = FullCourseMPC(
            DroneDynamics(controller.drone.parameters, simulation),
            FanArrayDynamics(controller.fan.parameters, simulation),
            controller.aerodynamics, simulation, course=controller.course,
            parameters=controller.parameters, weights=controller.weights,
            maximum_alpha_rad=controller.maximum_alpha_rad,
            fixed_fan_duty_percent=controller.fixed_fan_duty_percent)
        wind = jnp.zeros(2)
        solution = planner.solve(planner.initial_guess(wind), initial_state,
                                 target_state, wind, planner.weight_n)
        # Recheck the returned (float32) controls in double precision.
        with jax.enable_x64():
            lifts = jnp.asarray(solution.lift_references_n, dtype=jnp.float64)
            start = jnp.asarray(initial_state, dtype=jnp.float64)
            zero = jnp.zeros(2, dtype=jnp.float64)
            states, alphas = planner.predict(lifts, start, zero)
            residuals = np.asarray(planner.constraint_residuals(lifts, start, zero))
            finite = np.isfinite(residuals).all() and np.isfinite(states).all()
            violation = float(max(0., -residuals.min())) if finite else float('inf')
            indices = np.arange(simulation.horizon_steps)//planner.action_stride
            forces = jax.vmap(lambda l: planner.forces_from_lift(l, zero))(lifts)
        plan = NominalPlan(
            np.arange(simulation.horizon_steps+1)*simulation.model_dt_s,
            np.concatenate([np.asarray(initial_state)[None, :], np.asarray(states)]),
            np.asarray(forces[0])[indices], np.asarray(forces[1])[indices],
            np.asarray(alphas), violation <= planner.parameters.constraint_tolerance,
            violation, solution.converged)
        candidates.append(plan)
        if verbose:
            print(f'Arrival {duration:g} s: feasible={plan.feasible}, '
                  f'violation={violation:.3g}, final state={plan.states[-1]}', flush=True)
    feasible = [p for p in candidates if p.feasible]
    return (max(feasible, key=lambda p: p.states[-1, 2]) if feasible else
            min(candidates, key=lambda p: p.constraint_violation))


def plot_nominal_plan(plan, course):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    axes[0].plot(plan.states[:, 0], plan.states[:, 1])
    for obstacle in course.obstacles:
        centre = (obstacle.x_m, course.initial_height_m+obstacle.height_offset_m)
        axes[0].add_patch(Circle(centre, obstacle.radius_m, color='gray'))
        axes[0].add_patch(Circle(centre, obstacle.radius_m+course.vehicle_radius_m+
                                course.safety_margin_m, fill=False, linestyle='--'))
    axes[0].axvline(course.finish_x_m, linestyle=':', color='green')
    axes[0].set(xlabel='x [m]', ylabel='Height [m]',
                title='Feasible nominal plan' if plan.feasible else 'Infeasible candidate — do not track')
    axes[1].plot(plan.time_s, plan.states[:, 2], label='Horizontal')
    axes[1].plot(plan.time_s, plan.states[:, 3], label='Vertical')
    axes[1].set(ylabel='Velocity [m/s]')
    axes[2].step(plan.time_s[:-1], plan.lift_n, where='post', label='Lift')
    axes[2].step(plan.time_s[:-1], plan.drag_n, where='post', label='Drag')
    axes[2].set(xlabel='Time [s]', ylabel='Force [N]')
    for ax in axes[1:]:
        ax.legend()
    fig.tight_layout()
    return fig
