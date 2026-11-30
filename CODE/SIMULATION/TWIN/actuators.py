"""Wing and fan-array dynamics used by both the MPC and the simulator."""

from dataclasses import dataclass

import jax.numpy as jnp

from .config import FanParameters, SimulationParameters, WingParameters


@dataclass(frozen=True)
class WingActuatorDynamics:
    parameters: WingParameters
    simulation: SimulationParameters

    @staticmethod
    def initial_state():
        """Return [wing angle, wing angular rate, motor angle]."""
        return jnp.zeros(3, dtype=jnp.float32)

    def step(self, state, motor_pulse):
        """Advance the identified flexible-coupling model by one model step."""
        theta_w, theta_w_dot, theta_m = state
        dt = self.simulation.model_dt_s
        p = self.parameters

        theta_m_next = theta_m + motor_pulse * p.motor_step_rad
        theta_m_dot = (theta_m_next - theta_m) / dt
        theta_w_ddot = (
            -p.a1 * theta_w_dot
            - p.a0 * theta_w
            + p.b1 * theta_m_dot
            + p.b0 * theta_m_next
        )

        theta_w_dot_next = theta_w_dot + theta_w_ddot * dt
        theta_w_next = theta_w + theta_w_dot_next * dt
        return jnp.stack([theta_w_next, theta_w_dot_next, theta_m_next])


@dataclass(frozen=True)
class FanArrayDynamics:
    parameters: FanParameters
    simulation: SimulationParameters

    @property
    def delay_steps(self) -> int:
        return int(round(self.parameters.dead_time_s / self.simulation.model_dt_s))


    def step(self, commanded_duty, current_duty, command_history):
        """Advance the first-order fan model including an optional dead time."""
        history_next = jnp.concatenate(
            [command_history[1:], jnp.reshape(commanded_duty, (1,))]
        )

        delayed_command = commanded_duty

        tau = max(self.parameters.time_constant_s, 1.0e-6)
        duty_next = current_duty + self.simulation.model_dt_s * (
            delayed_command - current_duty
        ) / tau
        return duty_next, history_next
