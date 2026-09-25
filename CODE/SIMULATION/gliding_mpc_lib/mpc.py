"""Trajectory MPC that reuses the original JAX scan and multi-pulse logic."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxopt import LBFGSB

from .actuators import FanArrayDynamics, WingActuatorDynamics
from .aerodynamics import AerodynamicModel
from .config import MPCParameters, MPCWeights, SimulationParameters
from .drone_dynamics import DroneDynamics
from .scenarios import ObstacleCourse


@dataclass(frozen=True)
class MPCSolution:
    pulse_counts: jnp.ndarray
    iterations: jnp.ndarray
    cost: jnp.ndarray


class GlidingMPC:
    """Wing-pulse MPC for landing (default) or a spatial obstacle course."""

    def __init__(
        self,
        drone: DroneDynamics,
        wing: WingActuatorDynamics,
        fan: FanArrayDynamics,
        aerodynamics: AerodynamicModel,
        simulation: SimulationParameters,
        parameters: MPCParameters,
        weights: MPCWeights,
        course: ObstacleCourse | None = None,
        fixed_fan_duty_percent: float | None = None,
    ):
        self.drone = drone
        self.wing = wing
        self.fan = fan
        self.aerodynamics = aerodynamics
        self.simulation = simulation
        self.parameters = parameters
        self.weights = weights
        self.course = course
        if fixed_fan_duty_percent is None and course is not None:
            fixed_fan_duty_percent = course.fixed_fan_duty_percent
        if fixed_fan_duty_percent is None:
            fixed_fan_duty_percent = 35.0
        self.fixed_fan_duty_percent = fixed_fan_duty_percent
        if fixed_fan_duty_percent is not None and not (
            fan.parameters.minimum_duty_percent <= fixed_fan_duty_percent
            <= fan.parameters.maximum_duty_percent
        ):
            raise ValueError("Fixed fan duty must lie within the calibrated fan limits")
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

    def advance_model(self, drone_state, wing_state, fan_duty, fan_history,
                      motor_pulse, wind_velocity):
        """Shared plant/prediction step; keep fan and angle conventions identical."""
        wing_next = self.wing.step(wing_state, motor_pulse)
        fan_command = jnp.asarray(self.fixed_fan_duty_percent)
        duty_next, history_next = self.fan.step(fan_command, fan_duty, fan_history)
        fan_speed = self.fan.airspeed_from_duty(duty_next)
        speed, _, _ = self.drone.relative_flow(fan_speed, wind_velocity)
        lift, drag = self.aerodynamics.forces_in_wind(duty_next, wing_next[0], fan_speed, speed, self.fan.parameters)
        drone_next = self.drone.step(drone_state, lift, drag, wind_velocity, fan_speed)
        return drone_next, wing_next, duty_next, history_next, lift, drag

    def relative_flow(self, fan_duty, wind_velocity):
        """Use the same actual facility flow for prediction and diagnostics."""
        print(self.fan.airspeed_from_duty(fan_duty),'--',wind_velocity)
        return self.drone.relative_flow(self.fan.airspeed_from_duty(fan_duty), wind_velocity)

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

            (drone_state_next, wing_state_next, fan_duty_next,
             fan_history_next, _, _) = self.advance_model(
                drone_state, wing_state, fan_duty, fan_history, motor_pulse, wind_estimate
            )
            if self.course is None:
                relative_speed, _, _ = self.relative_flow(fan_duty_next, wind_estimate)
                stage_cost = self._stage_cost(
                    drone_state_next, wing_state_next[0], relative_speed, target_state
                )
            else:
                _, tangent, _ = self.relative_flow(fan_duty_next, wind_estimate)
                gamma = jnp.arctan2(tangent[1], tangent[0])
                stage_cost = (
                    self.course.tracking_cost(drone_state_next)
                    + self.course.safety_cost(drone_state_next, wing_state_next[0], gamma,
                                              self.wing.parameters.maximum_alpha_rad)
                    + self.weights.alpha * wing_state_next[0]**2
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
        if self.course is not None:
            # The horizon endpoint tracks the local route, not the distant finish.
            return self.course.terminal_weight * self.course.tracking_cost(drone_state)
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
