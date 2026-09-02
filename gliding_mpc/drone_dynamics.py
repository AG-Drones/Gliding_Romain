"""Virtual two-dimensional drone/glider dynamics."""

from dataclasses import dataclass

import jax.numpy as jnp

from .config import DroneParameters, SimulationParameters


@dataclass(frozen=True)
class DroneDynamics:
    """Point-mass glider with state [x, height, vx, vertical_velocity]."""

    parameters: DroneParameters
    simulation: SimulationParameters

    @staticmethod
    def initial_state(x_m, height_m, vx_m_s, vertical_velocity_m_s=0.0):
        return jnp.asarray(
            [x_m, height_m, vx_m_s, vertical_velocity_m_s],
            dtype=jnp.float32,
        )

    def relative_flow(self, state, wind_velocity):
        """Return total relative speed and wind-axis unit vectors."""
        air_relative_velocity = state[2:4] - wind_velocity
        speed = jnp.linalg.norm(air_relative_velocity)
        safe_speed = jnp.maximum(speed, 1.0e-4)
        tangent = air_relative_velocity / safe_speed  # drag direction
        normal = jnp.stack([-tangent[1], tangent[0]]) # lift direction
        return speed, tangent, normal

    def step(self, state, lift_n, drag_n, wind_velocity):
        """Advance ground-relative motion using measured aerodynamic forces."""
        _, tangent, normal = self.relative_flow(state, wind_velocity)
        aerodynamic_force = -drag_n * tangent + lift_n * normal
        acceleration = aerodynamic_force / self.parameters.mass_kg
        acceleration = acceleration + jnp.asarray(
            [0.0, -self.parameters.gravity_m_s2]
        )

        dt = self.simulation.model_dt_s
        velocity_next = state[2:4] + acceleration * dt
        # Semi-implicit Euler matches the stable update used for the wing model.
        position_next = state[0:2] + velocity_next * dt
        return jnp.concatenate([position_next, velocity_next])
