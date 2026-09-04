"""Trajectory MPC that reuses the original JAX scan and multi-pulse logic."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxopt import LBFGSB

from .actuators import FanArrayDynamics, WingActuatorDynamics
from .aerodynamics import AerodynamicModel
from .config import MPCParameters, MPCWeights, SimulationParameters
from .drone_dynamics import DroneDynamics


@dataclass(frozen=True)
class MPCSolution:
    pulse_counts: jnp.ndarray
    iterations: jnp.ndarray
    cost: jnp.ndarray


class GlidingMPC:
    """MPC over wing pulse counts; fan duty follows predicted relative speed."""

    def __init__(
        self,
        drone: DroneDynamics,
        wing: WingActuatorDynamics,
        fan: FanArrayDynamics,
        aerodynamics: AerodynamicModel,
        simulation: SimulationParameters,
        parameters: MPCParameters,
        weights: MPCWeights,
    ):
        self.drone = drone
        self.wing = wing
        self.fan = fan
        self.aerodynamics = aerodynamics
        self.simulation = simulation
        self.parameters = parameters
        self.weights = weights
        self.lower_bounds = jnp.full(
            (simulation.horizon_actions,), parameters.minimum_pulse_count
        )
        self.upper_bounds = jnp.full(
            (simulation.horizon_actions,), parameters.maximum_pulse_count
        )
        self._solver = LBFGSB(
            fun=self.cost,
            maxiter=parameters.maximum_iterations,
            tol=parameters.tolerance,
            jit=True,
        )
        # JIT the complete solver call, as in the original lift-tracking code.
        # JAXopt's ``jit=True`` compiles its updates, but without this wrapper
        # Python still dispatches the outer optimization loop at every MPC tick.
        self._solve_jit = jax.jit(self._solve_impl)

    def initial_guess(self):
        return jnp.zeros(self.simulation.horizon_actions, dtype=jnp.float32)

    def solve(
        self,
        initial_guess,
        drone_state,
        wing_state,
        fan_duty,
        fan_history,
        current_time,
        target_state,
        wind_estimate,
    ):
        initial_guess = jnp.clip(
            initial_guess, self.lower_bounds, self.upper_bounds
        )
        pulse_counts, iterations, cost = self._solve_jit(
            initial_guess,
            drone_state,
            wing_state,
            fan_duty,
            fan_history,
            current_time,
            target_state,
            wind_estimate,
        )
        return MPCSolution(
            pulse_counts=pulse_counts,
            iterations=iterations,
            cost=cost,
        )

    def _solve_impl(
        self,
        initial_guess,
        drone_state,
        wing_state,
        fan_duty,
        fan_history,
        current_time,
        target_state,
        wind_estimate,
    ):
        """Run one fully compiled bounded MPC optimization."""
        result = self._solver.run(
            init_params=initial_guess,
            bounds=(self.lower_bounds, self.upper_bounds),
            drone_state0=drone_state,
            wing_state0=wing_state,
            fan_duty0=fan_duty,
            fan_history0=fan_history,
            current_time=current_time,
            target_state=target_state,
            wind_estimate=wind_estimate,
        )
        return result.params, result.state.iter_num, result.state.value

    @staticmethod
    def shift_warm_start(pulse_counts, intervals=1):
        intervals = min(intervals, pulse_counts.shape[0])
        return jnp.concatenate(
            [pulse_counts[intervals:], jnp.repeat(pulse_counts[-1:], intervals)]
        )

    def cost(
        self,
        pulse_counts,
        drone_state0,
        wing_state0,
        fan_duty0,
        fan_history0,
        current_time,
        target_state,
        wind_estimate,
    ):
        stride = self.simulation.control_stride
        number_of_actions = self.simulation.horizon_actions

        def scan_step(carry, model_step):
            (
                drone_state,
                wing_state,
                pending_pulses,
                fan_duty,
                fan_history,
            ) = carry

            action_index = jnp.minimum(model_step // stride, number_of_actions - 1)
            apply_new_action = (model_step % stride) == 0
            pending_pulses = jnp.where(
                apply_new_action,
                pulse_counts[action_index],
                pending_pulses,
            )
            motor_pulse = jnp.clip(pending_pulses, -1.0, 1.0)
            pending_pulses_next = pending_pulses - motor_pulse

            wing_state_next = self.wing.step(wing_state, motor_pulse)
            relative_speed, tangent, normal = self.drone.relative_flow( # faced by the wing
                drone_state, wind_estimate
            ) # drone_state
            fan_command = self.fan.duty_from_airspeed(relative_speed)
            fan_duty_next, fan_history_next = self.fan.step(
                fan_command, fan_duty, fan_history
            )
            lift_n, drag_n = self.aerodynamics.forces(
                fan_duty_next, wing_state_next[0]
            )
            drone_state_next = self.drone.step(
                drone_state, lift_n, drag_n, wind_estimate
            )

            stage_cost = self._stage_cost(
                drone_state_next,
                wing_state_next[0],
                relative_speed,
                target_state,
            )
            carry_next = (
                drone_state_next,
                wing_state_next,
                pending_pulses_next,
                fan_duty_next,
                fan_history_next,
            )
            return carry_next, stage_cost

        initial_carry = (
            drone_state0,
            wing_state0,
            jnp.asarray(0.0),
            fan_duty0,
            fan_history0,
        )
        final_carry, stage_costs = jax.lax.scan(
            scan_step,
            initial_carry,
            jnp.arange(self.simulation.horizon_steps, dtype=jnp.int32),
        )
        final_drone_state = final_carry[0]
        smoothness = self.weights.action_smoothness * jnp.sum(
            jnp.diff(pulse_counts) ** 2
        )
        return (
            self.simulation.model_dt_s * jnp.sum(stage_costs)
            + self._terminal_cost(final_drone_state, target_state)
            + smoothness
        )

    def _stage_cost(self, drone_state, alpha, relative_speed, target_state):
        w = self.weights
        position_error = (
            drone_state[0:2] - target_state[0:2]
        ) / w.position_scale_m
        velocity_error = (
            drone_state[2:4] - target_state[2:4]
        ) / w.velocity_scale_m_s
        alpha_excess = jnp.maximum(
            jnp.abs(alpha) - self.wing.parameters.maximum_alpha_rad, 0.0
        )
        low_speed = jnp.maximum(
            self.drone.parameters.minimum_airspeed_m_s - relative_speed, 0.0
        )
        high_speed = jnp.maximum(
            relative_speed - self.drone.parameters.maximum_airspeed_m_s, 0.0
        )
        below_ground = jnp.minimum(drone_state[1], 0.0)
        return (
            w.stage_position * jnp.sum(position_error**2)
            + w.stage_velocity * jnp.sum(velocity_error**2)
            + w.alpha * alpha**2
            + w.alpha_limit * alpha_excess**2
            + w.airspeed_limit * (low_speed**2 + high_speed**2)
            + w.below_ground * below_ground**2
        )

    def _terminal_cost(self, drone_state, target_state):
        w = self.weights
        position_error = (
            drone_state[0:2] - target_state[0:2]
        ) / w.position_scale_m
        velocity_error = (
            drone_state[2:4] - target_state[2:4]
        ) / w.velocity_scale_m_s
        return (
            w.terminal_position * jnp.sum(position_error**2)
            + w.terminal_velocity * jnp.sum(velocity_error**2)
        )
