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

    def relative_flow(self, fan_speed_m_s, wind_velocity):
        """Facility flow, independent of virtual velocity; positive wind x is tailwind."""
        air_relative_velocity = jnp.stack([fan_speed_m_s, jnp.zeros_like(fan_speed_m_s)]) - wind_velocity # 2D rel. velocity
        # Regularize before sqrt so autodiff remains finite at cancelled flow.
        speed_squared = jnp.sum(air_relative_velocity**2)
        safe_speed    = jnp.sqrt(jnp.maximum(speed_squared, 1.0e-8)) # to avoid div. by zero in Jax automatic differentiation
        speed = jnp.where(speed_squared > 1.0e-8, safe_speed, 0.0)
        
        
        # Direction is undefined at rest; a horizontal fallback also keeps
        # atan2 in the MPC's angle penalties differentiable. Loads are zero.
        tangent = jnp.where(speed_squared > 1.0e-8,
                            air_relative_velocity / safe_speed, jnp.asarray([1.0, 0.0]))
        normal = jnp.stack([-tangent[1], tangent[0]]) # lift direction
        
        
        return speed, tangent, normal

    def step(self, state, lift_n, drag_n, wind_velocity, fan_speed_m_s):
        """Advance ground-relative motion using measured aerodynamic forces."""
        _, tangent, normal = self.relative_flow(fan_speed_m_s, wind_velocity)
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
