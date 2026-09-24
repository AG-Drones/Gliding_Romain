"""Lift-input MPC with an ideal force-tracking inner loop (no wing dynamics)."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jaxopt import LBFGSB

from .config import MPCWeights


@dataclass(frozen=True)
class LiftMPCParameters:
    maximum_iterations: int = 60
    tolerance: float = 1e-3
    lift_smoothness: float = 0.01  # Penalizes changes normalized by weight.


@dataclass(frozen=True)
class LiftMPCSolution:
    lift_references_n: jnp.ndarray
    drag_references_n: jnp.ndarray
    iterations: jnp.ndarray
    cost: jnp.ndarray
    error: jnp.ndarray
    failed_linesearch: jnp.ndarray


class GlidingLiftMPC:
    """Optimize lift in N; drag is constrained by a single invertible polar branch.

    The fan is independent and already settled at a fixed duty. No motor pulses
    or wing actuator states appear in the prediction. The plant uses ideal,
    instantaneous lift tracking, clipped to the current achievable range.
    """

    def __init__(self, drone, fan, aerodynamics, simulation, *,
                 fixed_fan_duty_percent=35.0, maximum_alpha_rad=np.deg2rad(15.),
                 course=None, parameters=None, weights=None):
        self.drone, self.fan, self.aerodynamics = drone, fan, aerodynamics
        self.simulation, self.course = simulation, course
        self.parameters = parameters or LiftMPCParameters()
        self.weights = weights or MPCWeights()
        self.maximum_alpha_rad = maximum_alpha_rad
        self.fixed_fan_duty_percent = float(fixed_fan_duty_percent)
        p = fan.parameters
        if not (p.minimum_duty_percent <= fixed_fan_duty_percent <= p.maximum_duty_percent):
            raise ValueError('Fan duty must lie within the fan calibration')
        if not (float(aerodynamics.duty_grid[0]) <= fixed_fan_duty_percent <= float(aerodynamics.duty_grid[-1])):
            raise ValueError('Fan duty must lie within the aerodynamic calibration')
        self.fan_speed = fan.airspeed_from_duty(jnp.asarray(fixed_fan_duty_percent))
        self.weight_n = drone.parameters.mass_kg * drone.parameters.gravity_m_s2
        # Keep consecutive increasing segments, never sort lift samples across
        # stall: sorting would connect physically unrelated polar branches.
        grid = np.asarray(aerodynamics.alpha_grid_rad)
        low = max(float(grid[0]), -maximum_alpha_rad)
        high = min(float(grid[-1]), maximum_alpha_rad)
        if not low < high:
            raise ValueError('No usable angle interval in the polar')
        angles = np.unique(np.r_[low, grid[(grid > low) & (grid < high)], high])
        lifts = np.asarray(jax.vmap(lambda a: aerodynamics.forces(
            fixed_fan_duty_percent, a)[0])(jnp.asarray(angles)))
        if not np.isfinite(lifts).all():
            raise ValueError('Nonfinite lift calibration')
        branches, start = [], 0
        for i in range(len(lifts)-1):
            if lifts[i+1] - lifts[i] <= 1e-7:
                if i > start:
                    branches.append((start, i+1))
                start = i+1
        if len(lifts)-1 > start:
            branches.append((start, len(lifts)))
        if not branches:
            raise ValueError('Polar needs a strictly increasing lift branch')
        def rank(branch):
            a, b = branch
            contains_trim = lifts[a] <= self.weight_n <= lifts[b-1]
            trim_angle = np.interp(self.weight_n, lifts[a:b], angles[a:b])
            return (not contains_trim, abs(trim_angle), -(lifts[b-1]-lifts[a]))
        a, b = min(branches, key=rank)
        self.alpha_branch = jnp.asarray(angles[a:b], dtype=jnp.float32)
        self._solver = LBFGSB(fun=self.cost, maxiter=self.parameters.maximum_iterations,
                             tol=self.parameters.tolerance, jit=True)
        self._solve_jit = jax.jit(self._solve_impl)

    def relative_flow(self, wind):
        return self.drone.relative_flow(self.fan_speed, wind)

    def force_table(self, wind):
        speed, _, _ = self.relative_flow(wind)
        return jax.vmap(lambda alpha: self.aerodynamics.forces_in_wind(
            self.fixed_fan_duty_percent, alpha, self.fan_speed, speed))(self.alpha_branch)

    def lift_bounds(self, wind):
        lifts, _ = self.force_table(wind)
        return lifts[0], lifts[-1]

    def forces_from_lift(self, reference_n, wind):
        lifts, _ = self.force_table(wind)
        lift = jnp.clip(reference_n, lifts[0], lifts[-1])
        # The branch may collapse to zero under a future zero-flow force model.
        # Use a safe interpolation grid in that case, then select neutral AoA.
        collapsed = lifts[-1] - lifts[0] <= 1e-8
        interpolation_lifts = jnp.where(collapsed, jnp.arange(lifts.size, dtype=lifts.dtype), lifts)
        alpha = jnp.interp(lift, interpolation_lifts, self.alpha_branch)
        alpha = jnp.where(collapsed, jnp.clip(0., self.alpha_branch[0], self.alpha_branch[-1]), alpha)
        speed, _, _ = self.relative_flow(wind)
        _, drag = self.aerodynamics.forces_in_wind(
            self.fixed_fan_duty_percent, alpha, self.fan_speed, speed)
        return lift, drag, alpha

    def advance_model(self, state, lift_reference_n, wind):
        """Ideal inner-loop placeholder; replace with measured forces for the rig."""
        lift, drag, alpha = self.forces_from_lift(lift_reference_n, wind)
        next_state = self.drone.step(state, lift, drag, wind, self.fan_speed)
        return next_state, lift, drag, alpha

    def initial_guess(self, wind):
        low, high = self.lift_bounds(wind)
        return jnp.full((self.simulation.horizon_actions,), jnp.clip(self.weight_n, low, high))

    @staticmethod
    def shift_warm_start(lifts):
        return jnp.concatenate([lifts[1:], lifts[-1:]])

    def state_cost(self, state, alpha, wind, target):
        w = self.weights
        speed, tangent, _ = self.relative_flow(wind)
        if self.course is not None:
            gamma = jnp.arctan2(tangent[1], tangent[0])
            return (self.course.tracking_cost(state)
                    + self.course.safety_cost(state, alpha, gamma, self.maximum_alpha_rad)
                    + w.alpha * alpha**2)
        position = (state[:2]-target[:2])/w.position_scale_m
        velocity = (state[2:]-target[2:])/w.velocity_scale_m_s
        low = jnp.maximum(self.drone.parameters.minimum_airspeed_m_s-speed, 0.)
        high = jnp.maximum(speed-self.drone.parameters.maximum_airspeed_m_s, 0.)
        return (w.stage_position*jnp.sum(position**2) + w.stage_velocity*jnp.sum(velocity**2)
                + w.alpha*alpha**2 + w.below_ground*jnp.minimum(state[1], 0.)**2
                + w.airspeed_limit*(low**2+high**2))

    def terminal_cost(self, state, target):
        if self.course is not None:
            return self.course.terminal_weight*self.course.tracking_cost(state)
        w = self.weights
        return (w.terminal_position*jnp.sum(((state[:2]-target[:2])/w.position_scale_m)**2)
                + w.terminal_velocity*jnp.sum(((state[2:]-target[2:])/w.velocity_scale_m_s)**2))

    def cost(self, lift_references_n, state, target, wind, previous_lift_n):
        def step(state, k):
            reference = lift_references_n[k // self.simulation.control_stride]
            next_state, _, _, alpha = self.advance_model(state, reference, wind)
            return next_state, self.state_cost(next_state, alpha, wind, target)
        final, costs = jax.lax.scan(step, state, jnp.arange(self.simulation.horizon_steps))
        changes = jnp.diff(jnp.concatenate([jnp.reshape(previous_lift_n, (1,)), lift_references_n]))
        return (self.simulation.model_dt_s*jnp.sum(costs) + self.terminal_cost(final, target)
                + self.parameters.lift_smoothness*jnp.sum((changes/self.weight_n)**2))

    def _solve_impl(self, guess, state, target, wind, previous_lift_n):
        low, high = self.lift_bounds(wind)
        bounds = (jnp.full_like(guess, low), jnp.full_like(guess, high))
        result = self._solver.run(jnp.clip(guess, *bounds), bounds, state, target, wind, previous_lift_n)
        return (result.params, result.state.iter_num, result.state.value,
                result.state.error, result.state.failed_linesearch)

    def solve(self, guess, state, target, wind, previous_lift_n):
        lifts, iterations, cost, error, failed = self._solve_jit(guess, state, target, wind, previous_lift_n)
        drags = jax.vmap(lambda lift: self.forces_from_lift(lift, wind)[1])(lifts)
        return LiftMPCSolution(lifts, drags, iterations, cost, error, failed)
