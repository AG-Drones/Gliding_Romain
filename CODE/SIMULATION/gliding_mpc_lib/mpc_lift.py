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
        
        # Init based on gliding_mpc_lift_simulation
        self.drone, self.fan, self.aerodynamics = drone, fan, aerodynamics
        self.simulation, self.course = simulation, course
        self.parameters = parameters or LiftMPCParameters()
        self.weights = weights or MPCWeights()
        self.objective_scale = self.parameters.objective_scale if course is not None else 1.0
        self.maximum_alpha_rad = maximum_alpha_rad
        self.fixed_fan_duty_percent = float(fixed_fan_duty_percent)
        p = fan.parameters
        
        # Checks
        if not (p.minimum_duty_percent <= fixed_fan_duty_percent <= p.maximum_duty_percent):
            raise ValueError('Fan duty must lie within the fan calibration')
        if not (float(aerodynamics.duty_grid[0]) <= fixed_fan_duty_percent <= float(aerodynamics.duty_grid[-1])):
            raise ValueError('Fan duty must lie within the aerodynamic calibration')
        
        self.fan_speed = fan.airspeed_from_duty(jnp.asarray(fixed_fan_duty_percent)) # duty (%) in m/s
        self.weight_n  = drone.parameters.mass_kg * drone.parameters.gravity_m_s2    # drone w
        ratio = self.parameters.planning_interval_s/simulation.model_dt_s            # control_dt/simulation_dt
        if ratio < 1 or not np.isclose(ratio,round(ratio),rtol=0.,atol=1e-8):
            raise ValueError('Planning interval must be a positive integer multiple of model_dt_s')
        self.action_stride  = max(simulation.control_stride,int(round(ratio)))       # number of simulation steps for each control action
        self.number_actions = (simulation.horizon_steps+self.action_stride-1)//self.action_stride
       
        # Keep consecutive increasing segments, never sort lift samples across
        # stall: sorting would connect physically unrelated polar branches.
        grid = np.asarray(aerodynamics.alpha_grid_rad)
        
        low = max(float(grid[0]), -maximum_alpha_rad)
        high = min(float(grid[-1]), maximum_alpha_rad)
        
        if not low < high:
            raise ValueError("No usable angle interval in the polar")
        
        angles = np.unique(
            np.r_[low, grid[(grid > low) & (grid < high)], high]
        )
        
        self.alpha_branch = jnp.asarray(angles, dtype=jnp.float32)
        
        self._metrics_jit = jax.jit(self._optimization_metrics)
        self._jacobian_jit = jax.jit(
            jax.jacfwd(self._optimization_metrics, argnums=0)
        )

    def relative_flow(self, wind):
        return self.drone.relative_flow(self.fan_speed, wind) # norm of the diff fan speed and wind vel. (drone vel: not taken)

    def force_table(self, wind):
        speed, _, _ = self.relative_flow(wind) # absolute vel face by the drone (i.e. no drone vel)
        return jax.vmap(lambda alpha: self.aerodynamics.forces_in_wind(
            self.fixed_fan_duty_percent, alpha, wind[0], self.fan.parameters))(self.alpha_branch)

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
        _, drag = self.aerodynamics.forces_in_wind(self.fixed_fan_duty_percent, alpha, wind[0], self.fan.parameters)
        return lift, drag, alpha

    def advance_model(self, state, lift_reference_n, wind):
        """Ideal inner-loop placeholder; replace with measured forces for the rig."""
        lift, drag, alpha = self.forces_from_lift(lift_reference_n, wind)
        drag=0
        next_state = self.drone.step(state, lift, drag, wind, self.fan_speed)
        return next_state, lift, drag, alpha

    def initial_guess(self):
        'gives the MPC optimizer a starting sequence of lift commands for its first solve'
        return jnp.full(self.number_actions, self.weight_n)

    def shift_warm_start(self, lifts):
        shift = self.simulation.control_stride/self.action_stride
        indices = jnp.arange(lifts.size,dtype=lifts.dtype)
        return jnp.interp(indices+shift,indices,lifts)

    def state_cost(self, state, alpha, wind, target):
        w = self.weights
        position = (state[:2]-target[:2])/w.position_scale_m
        velocity = (state[2:]-target[2:])/w.velocity_scale_m_s
        return (w.stage_position*jnp.sum(position**2) + w.stage_velocity*jnp.sum(velocity**2)
                + w.alpha*alpha**2 + w.below_ground*jnp.minimum(state[1], 0.)**2)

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
        """
        Solve the MPC optimization problem using SLSQP.
    
        Find the optimal sequence of lift forces that minimizes the
        objective function while satisfying physical and trajectory constraints.
        """
    
        # Ignore wind in the MPC prediction (no gust preview).
        wind = jnp.zeros_like(wind)
    
        # Use 64-bit precision for numerical optimization.
        with enable_x64():
    
            # Convert inputs to JAX float64 arrays.
            args = tuple(
                jnp.asarray(x, dtype=jnp.float64)
                for x in (state, target, wind, previous_lift_n)
            )
    
            # Get the minimum and maximum achievable lift (in newtons).
            low, high = map(float, self.lift_bounds(args[2]))
    
            # Clip the initial lift guess to physical limits.
            # Normalize by aircraft weight to improve numerical scaling.
            # x = 1 means lift equals aircraft weight.
            x0 = np.clip(
                np.asarray(guess, dtype=float), low, high
            ) / self.weight_n
    
            # Cache objective, constraints, and derivatives to avoid
            # recalculating them when SLSQP evaluates the same solution.
            cache = {}
    
            def values(x):
                # Recalculate only when the optimization variables change.
                if 'x' not in cache or not np.array_equal(x, cache['x']):
                    cache.clear()
                    cache['x'] = x.copy()
    
                    # _metrics_jit returns:
                    # [objective, constraint_1, constraint_2, ...]
                    cache['value'] = np.asarray(
                        self._metrics_jit(jnp.asarray(x), *args)
                    )
    
                return cache['value']
    
            def jacobian(x):
                # Ensure the cache corresponds to the current x.
                values(x)
    
                # Calculate derivatives only if not already cached.
                if 'jac' not in cache:
                    # Jacobian contains derivatives of the objective
                    # and all constraints with respect to lift commands.
                    cache['jac'] = np.asarray(
                        self._jacobian_jit(jnp.asarray(x), *args)
                    )
    
                return cache['jac']
    
            def optimize(seed):
                # Run SLSQP starting from the provided initial guess.
                return minimize(
                    # Minimize the first metric (objective function).
                    fun=lambda x: values(x)[0],
    
                    # Initial normalized lift sequence.
                    x0=seed,
    
                    # Gradient of the objective calculated using JAX.
                    jac=lambda x: jacobian(x)[0],
    
                    # Sequential Least Squares Programming:
                    # supports bounds and nonlinear constraints.
                    method='SLSQP',
    
                    # Apply physical lift limits to every lift command.
                    bounds=[
                        (low / self.weight_n, high / self.weight_n)
                    ] * len(x0),
    
                    # All constraints must satisfy g(x) >= 0.
                    # Metrics after index 0 are the constraints.
                    constraints=[{
                        'type': 'ineq',
                        'fun': lambda x: values(x)[1:],
                        'jac': lambda x: jacobian(x)[1:]
                    }],
    
                    # Maximum iterations and convergence tolerance.
                    options={
                        'maxiter': self.parameters.maximum_iterations,
                        'ftol': self.parameters.tolerance
                    }
                )
    
            # First optimization attempt using the supplied guess.
            result = optimize(x0)
    
            # Check whether any constraint is violated beyond tolerance.
            # Negative constraint values indicate violations.
            if np.min(values(result.x)[1:]) < -self.parameters.constraint_tolerance:
    
                # Store all attempted solutions in case none is feasible.
                candidates = [result]
    
                # Try different initial guesses because SLSQP is a local
                # optimizer and may converge to different solutions.
                for bias in (0.0, 0.3, -0.3):
    
                    # Start with lift equal to aircraft weight (x = 1).
                    seed = np.ones_like(x0)
    
                    # Modify the first third of the lift sequence.
                    # Positive bias encourages higher initial lift;
                    # negative bias encourages lower initial lift.
                    seed[:max(1, len(seed) // 3)] += bias
    
                    # Ensure the new guess respects lift bounds.
                    seed = np.clip(
                        seed,
                        low / self.weight_n,
                        high / self.weight_n
                    )
    
                    # Retry optimization with the new guess.
                    candidate = optimize(seed)
                    candidates.append(candidate)
    
                    # If constraints are satisfied, accept this solution.
                    if np.min(values(candidate.x)[1:]) >= -self.parameters.constraint_tolerance:
                        result = candidate
                        break
    
                else:
                    # If every retry fails, choose the solution with
                    # the smallest maximum constraint violation.
                    result = min(
                        candidates,
                        key=lambda r: max(
                            0.0, -np.min(values(r.x)[1:])
                        )
                    )
    
            # Evaluate final objective and constraints.
            metrics = values(result.x)
    
            # Maximum constraint violation:
            # 0 means all constraints are satisfied.
            violation = float(
                max(0.0, -np.min(metrics[1:]))
            )
    
            # Convert normalized lift commands back to newtons.
            lifts = jnp.asarray(result.x * self.weight_n)
    
            # Calculate corresponding drag forces for each lift command.
            # args[2] is wind, which is zero in this MPC.
            drags = jax.vmap(
                lambda lift: self.forces_from_lift(lift, args[2])[1]
            )(lifts)
    
            # Package the optimized trajectory and solver diagnostics.
            return LiftMPCSolution(
                jnp.asarray(lifts, dtype=jnp.float32),  # Lift sequence (N)
                jnp.asarray(drags, dtype=jnp.float32),  # Drag sequence (N)
                result.nit,                             # SLSQP iterations
                metrics[0] * self.objective_scale,       # Objective value
                violation,                              # Constraint violation
                result.status == 8,                     # SLSQP line-search status
                bool(result.success),                   # SciPy success flag
                violation                               # Constraint violation
            )
