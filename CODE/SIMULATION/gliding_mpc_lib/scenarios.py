"""A small, spatially referenced obstacle course for the existing point-mass MPC."""

from dataclasses import dataclass
from math import isfinite, radians

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class Obstacle:
    x_m: float
    height_offset_m: float
    radius_m: float = 0.12


@dataclass(frozen=True)
class ObstacleCourse:
    """Known circular obstacles; all heights are relative to the starting height.

    Horizontal motion remains force driven: there is no added thrust or imposed
    forward speed. The finite course descends gently to account for drag losses.
    The reference selects which side of each obstacle to pass, avoiding the
    ambiguous local minima of a repulsive obstacle penalty alone.
    """

    initial_height_m: float = 10.0
    initial_speed_m_s: float = 7.0
    fixed_fan_duty_percent: float | None = 35.0
    height_half_range_m: float = 2.0
    vehicle_radius_m: float = 0.05
    safety_margin_m: float = 0.08
    maximum_vertical_speed_m_s: float = 12
    maximum_flow_angle_rad: float = radians(15.0)
    maximum_pitch_rad: float = radians(15.0)
    # (horizontal position, height relative to the initial position).
    reference_points: tuple = (
        (0.0, 0.0), (3.0, -0.10), (6.0, -0.50),
        (9.0, -0.45), (12.0, -0.90), (15.0, -1.30),
    )
    obstacles: tuple = (
        Obstacle(3.0, -0.42), Obstacle(6.0, -0.18),
        Obstacle(9.0, -0.77), Obstacle(12.0, -0.58),
    )
    height_weight: float = 40.0
    vertical_speed_weight: float = 4.0
    safety_weight: float = 2000.0
    terminal_weight: float = 5.0

    def __post_init__(self):
        if not isfinite(self.initial_height_m):
            raise ValueError("initial_height_m must be finite")
        positive = (
            self.initial_speed_m_s, self.height_half_range_m,
            self.vehicle_radius_m, self.maximum_vertical_speed_m_s,
            self.maximum_flow_angle_rad, self.maximum_pitch_rad,
        )
        if any(not isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("Course speeds, sizes and angle limits must be positive and finite")
        if not isfinite(self.safety_margin_m) or self.safety_margin_m < 0.0:
            raise ValueError("safety_margin_m must be nonnegative and finite")
        if any(not isfinite(value) or value < 0 for value in
               (self.height_weight, self.vertical_speed_weight, self.safety_weight, self.terminal_weight)):
            raise ValueError("Course weights must be nonnegative and finite")
        if self.vehicle_radius_m + self.safety_margin_m >= self.height_half_range_m:
            raise ValueError("The vehicle and safety margin must fit inside the corridor")
        points = np.asarray(self.reference_points, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
                or not np.isfinite(points).all() or np.any(np.diff(points[:, 0]) <= 0)):
            raise ValueError("reference_points must have finite heights and strictly increasing x")
        usable_height = self.height_half_range_m - self.vehicle_radius_m - self.safety_margin_m
        if points[0, 1] != 0.0 or np.any(np.abs(points[:, 1]) > usable_height):
            raise ValueError("The reference must start at offset zero and fit inside the corridor")
        for obstacle in self.obstacles:
            if not all(isfinite(v) for v in (obstacle.x_m, obstacle.height_offset_m, obstacle.radius_m)):
                raise ValueError("Obstacle geometry must be finite")
            if obstacle.radius_m <= 0.0:
                raise ValueError("Obstacle radii must be positive")
            if not points[0, 0] < obstacle.x_m < points[-1, 0]:
                raise ValueError("Obstacles must lie between the start and finish")
            if abs(obstacle.height_offset_m) + obstacle.radius_m > self.height_half_range_m:
                raise ValueError("Obstacles must fit inside the altitude corridor")

    @property
    def finish_x_m(self):
        return self.reference_points[-1][0]

    @property
    def minimum_height_m(self):
        return self.initial_height_m - self.height_half_range_m

    @property
    def maximum_height_m(self):
        return self.initial_height_m + self.height_half_range_m

    def reference(self, x_m, horizontal_speed_m_s):
        """Height and vertical-speed reference at x (not a fixed arrival time).

        Cubic smoothstep joins the waypoints with continuous height and slope.
        The same JAX implementation is used in prediction and in the plots.
        """
        points = jnp.asarray(self.reference_points)
        index = jnp.clip(jnp.searchsorted(points[:, 0], x_m, side="right") - 1,
                         0, points.shape[0] - 2)
        x0, h0 = points[index]
        x1, h1 = points[index + 1]
        s = jnp.clip((x_m - x0) / (x1 - x0), 0.0, 1.0)
        height = self.initial_height_m + h0 + (h1 - h0) * s**2 * (3.0 - 2.0 * s)
        slope = (h1 - h0) * 6.0 * s * (1.0 - s) / (x1 - x0)
        return height, slope * horizontal_speed_m_s

    def tracking_cost(self, state):
        height, vertical_speed = self.reference(state[0], state[2])
        return (self.height_weight * (state[1] - height)**2
                + self.vertical_speed_weight * (state[3] - vertical_speed)**2)

    def target_cost(self, state,target):
        position_error  = (state[:2]-target[:2])
        velocity_error  = (state[2:]-target[2:])
        return (self.height_weight * jnp.sum(position_error**2)
                + self.vertical_speed_weight * jnp.sum(velocity_error**2))

    def safety_cost(self, state, alpha, gamma_air, maximum_alpha_rad):
        """Soft penalties, NOT hard collision/angle guarantees with L-BFGS-B."""
        margin = self.vehicle_radius_m + self.safety_margin_m
        below = jnp.maximum(self.minimum_height_m + margin - state[1], 0.0)
        above = jnp.maximum(state[1] - self.maximum_height_m + margin, 0.0)
        vertical_excess = jnp.maximum(jnp.abs(state[3]) / self.maximum_vertical_speed_m_s - 1, 0)
        flow_excess = jnp.maximum(jnp.abs(gamma_air) / self.maximum_flow_angle_rad - 1, 0)
        # Implied virtual pitch, not another simulated attitude degree of freedom.
        pitch_excess = jnp.maximum(jnp.abs(alpha + gamma_air) / self.maximum_pitch_rad - 1, 0)
        alpha_excess = jnp.maximum(jnp.abs(alpha) / maximum_alpha_rad - 1, 0)
        penalty = (below**2 + above**2 + vertical_excess**2 + flow_excess**2
                   + pitch_excess**2 + alpha_excess**2)
        if self.obstacles:
            circles = jnp.asarray([(o.x_m, self.initial_height_m + o.height_offset_m,
                                    o.radius_m + margin) for o in self.obstacles])
            distance = jnp.sqrt(jnp.sum((state[:2] - circles[:, :2])**2, axis=1) + 1e-8)
            penetration = jnp.maximum(1.0 - distance / circles[:, 2], 0.0)
            penalty = penalty + jnp.sum(penetration**2)
        return self.safety_weight * penalty

    def segment_outcome(self, previous_state, state):
        """Detect physical contact, corridor exits, or finish on a model step.

        Segment-circle testing prevents jumping across an obstacle unnoticed.
        MPC clearance includes an extra margin; physical collision does not.
        """
        start, end = np.asarray(previous_state[:2]), np.asarray(state[:2])
        delta = end - start
        length_squared = float(delta @ delta)
        for obstacle in self.obstacles:
            centre = np.asarray([obstacle.x_m, self.initial_height_m + obstacle.height_offset_m])
            s = np.clip(float((centre - start) @ delta) / max(length_squared, 1e-12), 0, 1)
            if np.linalg.norm(start + s * delta - centre) <= obstacle.radius_m + self.vehicle_radius_m:
                return "collision"
        if (min(start[1], end[1]) - self.vehicle_radius_m < self.minimum_height_m
                or max(start[1], end[1]) + self.vehicle_radius_m > self.maximum_height_m):
            return "corridor_exit"
        if state[0] >= self.finish_x_m:
            return "finished"
        if state[2] <= 0.0:
            return "no_forward_motion"
        return None
