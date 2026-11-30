"""Lift-input MPC with an ideal force-tracking inner loop (no wing dynamics)."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from jax import enable_x64

from .config import MPCWeights


@dataclass(frozen=True)
class LiftMPCParameters:
    planning_interval_s: float = 0.2
    maximum_iterations: int = 100
    tolerance: float = 1e-6
    constraint_tolerance: float = 1e-5
    vertical_speed_margin_m_s: float = 0.2
    objective_scale: float = 1000.0
    angle_margin_rad: float = np.deg2rad(2.0)
    lift_smoothness: float = 0.01  # Penalizes changes normalized by weight.


@dataclass(frozen=True)
class LiftMPCSolution:
    lift_references_n: jnp.ndarray
    drag_references_n: jnp.ndarray
    iterations: jnp.ndarray
    cost: jnp.ndarray
    error: jnp.ndarray
    failed_linesearch: jnp.ndarray
    converged: bool
    constraint_violation: float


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
        self.objective_scale = self.parameters.objective_scale if course is not None else 1.0
        self.maximum_alpha_rad = maximum_alpha_rad
        self.fixed_fan_duty_percent = float(fixed_fan_duty_percent)
        p = fan.parameters
        if not (p.minimum_duty_percent <= fixed_fan_duty_percent <= p.maximum_duty_percent):
            raise ValueError('Fan duty must lie within the fan calibration')
        if not (float(aerodynamics.duty_grid[0]) <= fixed_fan_duty_percent <= float(aerodynamics.duty_grid[-1])):
            raise ValueError('Fan duty must lie within the aerodynamic calibration')
        self.fan_speed = fan.airspeed_from_duty(jnp.asarray(fixed_fan_duty_percent))
        self.weight_n = drone.parameters.mass_kg * drone.parameters.gravity_m_s2
        ratio = self.parameters.planning_interval_s/simulation.model_dt_s
        if ratio < 1 or not np.isclose(ratio,round(ratio),rtol=0.,atol=1e-8):
            raise ValueError('Planning interval must be a positive integer multiple of model_dt_s')
        self.action_stride = max(simulation.control_stride,int(round(ratio)))
        self.number_actions = (simulation.horizon_steps+self.action_stride-1)//self.action_stride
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
        if not 0 <= self.parameters.vertical_speed_margin_m_s < (course.maximum_vertical_speed_m_s if course else np.inf):
            raise ValueError('Vertical-speed margin must be below the physical limit')
        if not 0 <= self.parameters.angle_margin_rad < min(maximum_alpha_rad, course.maximum_pitch_rad if course else maximum_alpha_rad):
            raise ValueError("Angle margin must be below the angle limits")
        if self.parameters.objective_scale <= 0:
            raise ValueError('Objective scale must be positive')
        # Local x64 contexts do not change the original pitch controller's precision.
        self._metrics_jit = jax.jit(self._optimization_metrics)
        self._jacobian_jit = jax.jit(jax.jacfwd(self._optimization_metrics, argnums=0))

    def relative_flow(self, wind):
        return self.drone.relative_flow(self.fan_speed, wind)

    def force_table(self, wind):
        speed, _, _ = self.relative_flow(wind)
        return jax.vmap(lambda alpha: self.aerodynamics.forces_in_wind(
            self.fixed_fan_duty_percent, alpha, self.fan_speed, speed, self.fan.parameters))(self.alpha_branch)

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
            self.fixed_fan_duty_percent, alpha, self.fan_speed, speed, self.fan.parameters)
        return lift, drag, alpha

    def advance_model(self, state, lift_reference_n, wind):
        """Ideal inner-loop placeholder; replace with measured forces for the rig."""
        lift, drag, alpha = self.forces_from_lift(lift_reference_n, wind)
        next_state = self.drone.step(state, lift, drag, wind, self.fan_speed)
        return next_state, lift, drag, alpha

    def initial_guess(self, wind):
        low, high = self.lift_bounds(wind)
        return jnp.full((self.number_actions,), jnp.clip(self.weight_n, low, high))

    def shift_warm_start(self, lifts):
        # Replanning may be faster than the spacing of prediction controls.
        # Interpolate a seed for the new grid instead of discarding a whole block.
        shift = self.simulation.control_stride/self.action_stride
        indices = jnp.arange(lifts.size,dtype=lifts.dtype)
        return jnp.interp(indices+shift,indices,lifts)

    def state_cost(self, state, alpha, wind, target):
        w = self.weights
        speed, tangent, _ = self.relative_flow(wind)
        if self.course is not None:
            gamma = jnp.arctan2(tangent[1], tangent[0])
            return (self.course.tracking_cost(state)
                    + self.course.safety_cost(state, alpha, gamma, self.maximum_alpha_rad)
                    + w.alpha * alpha**2)
            # return (self.course.target_cost(state,target)
            #         + self.course.safety_cost(state, alpha, gamma, self.maximum_alpha_rad)
            #         + w.alpha * alpha**2)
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
            #return (self.course.terminal_weight* self.course.target_cost(state, target))
        w = self.weights
        return (w.terminal_position*jnp.sum(((state[:2]-target[:2])/w.position_scale_m)**2)
                + w.terminal_velocity*jnp.sum(((state[2:]-target[2:])/w.velocity_scale_m_s)**2))

    def cost(self, lift_references_n, state, target, wind, previous_lift_n):
        def step(state, k):
            reference = lift_references_n[k // self.action_stride]
            next_state, _, _, alpha = self.advance_model(state, reference, wind)
            return next_state, self.state_cost(next_state, alpha, wind, target)
        final, costs = jax.lax.scan(step, state, jnp.arange(self.simulation.horizon_steps))
        changes = jnp.diff(jnp.concatenate([jnp.reshape(previous_lift_n, (1,)), lift_references_n]))
        return (self.simulation.model_dt_s*jnp.sum(costs) + self.terminal_cost(final, target)
                + self.parameters.lift_smoothness*jnp.sum((changes/self.weight_n)**2))

    def predict(self, lifts, state, wind):
        def step(state, k):
            next_state, _, _, alpha = self.advance_model(
                state, lifts[k // self.action_stride], wind)
            return next_state, (next_state, alpha)
        _, (states, alphas) = jax.lax.scan(
            step, state, jnp.arange(self.simulation.horizon_steps))
        return states, alphas

    def constraint_residuals(self, lifts, state, wind):
        """Nonnegative means feasible, including swept obstacle clearance."""
        if self.course is None:
            return jnp.ones(1)
        c = self.course
        states, alphas = self.predict(lifts, state, wind)
        speed_limit = c.maximum_vertical_speed_m_s - self.parameters.vertical_speed_margin_m_s
        margin = c.vehicle_radius_m + c.safety_margin_m
        _, tangent, _ = self.relative_flow(wind)
        gamma = jnp.arctan2(tangent[1], tangent[0])
        residuals = [
            (speed_limit - states[:, 3])/c.maximum_vertical_speed_m_s,
            (speed_limit + states[:, 3])/c.maximum_vertical_speed_m_s,
            states[:, 1] - (c.minimum_height_m + margin),
            c.maximum_height_m - margin - states[:, 1],
            (self.maximum_alpha_rad-self.parameters.angle_margin_rad-alphas)/self.maximum_alpha_rad,
            (self.maximum_alpha_rad-self.parameters.angle_margin_rad+alphas)/self.maximum_alpha_rad,
            (c.maximum_pitch_rad-self.parameters.angle_margin_rad-alphas-gamma)/c.maximum_pitch_rad,
            (c.maximum_pitch_rad-self.parameters.angle_margin_rad+alphas+gamma)/c.maximum_pitch_rad,
            jnp.reshape(1.-jnp.abs(gamma)/c.maximum_flow_angle_rad, (1,)),
        ]
        starts = jnp.concatenate([state[None, :2], states[:-1, :2]])
        ends = states[:, :2]
        delta = ends-starts
        for obstacle in c.obstacles:
            centre = jnp.asarray([obstacle.x_m, c.initial_height_m+obstacle.height_offset_m])
            radius = obstacle.radius_m+margin
            fraction = jnp.clip(jnp.sum((centre-starts)*delta, axis=1)
                               /jnp.maximum(jnp.sum(delta**2,axis=1),1e-12),0.,1.)
            closest = starts+fraction[:,None]*delta
            residuals.append(jnp.sum((closest-centre)**2,axis=1)/radius**2-1.)
        return jnp.concatenate(residuals)

    def _optimization_metrics(self, scaled_lifts, state, target, wind, previous_lift_n):
        lifts = scaled_lifts*self.weight_n
        objective = self.cost(lifts, state, target, wind, previous_lift_n)/self.objective_scale
        return jnp.concatenate([jnp.reshape(objective,(1,)),
                                self.constraint_residuals(lifts,state,wind)])

    def solve(self, guess, state, target, wind, previous_lift_n):
        """Constrained SLSQP with JAX derivatives; force API remains in newtons.

        error/constraint_violation report feasibility, not a gradient norm.
        A feasible iterate may be used at an iteration limit, explicitly flagged.
        An infeasible result is never silently applied by the simulation.
        """
        wind = jnp.zeros_like(wind)  # MPC has no gust preview or wind feedforward.
        with enable_x64():
            args = tuple(jnp.asarray(x,dtype=jnp.float64) for x in
                         (state,target,wind,previous_lift_n))
            low, high = map(float,self.lift_bounds(args[2]))
            x0 = np.clip(np.asarray(guess,dtype=float),low,high)/self.weight_n
            cache = {}
            def values(x):
                if 'x' not in cache or not np.array_equal(x,cache['x']):
                    cache.clear()
                    cache['x'] = x.copy()
                    cache['value'] = np.asarray(self._metrics_jit(jnp.asarray(x),*args))
                return cache['value']
            def jacobian(x):
                values(x)
                if 'jac' not in cache:
                    cache['jac'] = np.asarray(self._jacobian_jit(jnp.asarray(x),*args))
                return cache['jac']
            def optimize(seed):
                return minimize(lambda x: values(x)[0],seed,
                    jac=lambda x: jacobian(x)[0], method='SLSQP',
                    bounds=[(low/self.weight_n,high/self.weight_n)]*len(x0),
                    constraints=[dict(type='ineq',fun=lambda x: values(x)[1:],
                                      jac=lambda x: jacobian(x)[1:])],
                    options=dict(maxiter=self.parameters.maximum_iterations,ftol=self.parameters.tolerance))
            result = optimize(x0)
            # Above/below an obstacle are separate local solutions. Retry only
            # when the shifted previous solution cannot produce a feasible plan.
            if np.min(values(result.x)[1:]) < -self.parameters.constraint_tolerance:
                candidates = [result]
                for bias in (0., .3, -.3):
                    seed = np.ones_like(x0)
                    seed[:max(1,len(seed)//3)] += bias
                    seed = np.clip(seed,low/self.weight_n,high/self.weight_n)
                    candidate = optimize(seed)
                    candidates.append(candidate)
                    if np.min(values(candidate.x)[1:]) >= -self.parameters.constraint_tolerance:
                        result = candidate
                        break
                else:
                    result = min(candidates,key=lambda r: max(0.,-np.min(values(r.x)[1:])))
            metrics = values(result.x)
            violation = float(max(0.,-np.min(metrics[1:])))
            lifts = jnp.asarray(result.x*self.weight_n)
            drags = jax.vmap(lambda lift: self.forces_from_lift(lift,args[2])[1])(lifts)
            return LiftMPCSolution(jnp.asarray(lifts,dtype=jnp.float32),jnp.asarray(drags,dtype=jnp.float32),result.nit,
                metrics[0]*self.objective_scale,violation,result.status==8,
                bool(result.success),violation)
