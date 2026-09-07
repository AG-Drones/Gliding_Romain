"""Linearize the MPC wing model and design a discrete lift-tracking LQI."""

from dataclasses import dataclass

import numpy as np

from .config import LQRExperimentConfig


GRAM_FORCE_TO_NEWTON = 9.80665e-3


@dataclass(frozen=True)
class TrimPoint:
    fan_duty_percent: float
    lift_n: float
    alpha_rad: float
    lift_slope_n_rad: float


class AerodynamicTrimMap:
    """Invert the calibrated bilinear lift table on a non-stalled branch."""

    def __init__(self, aerodynamics):
        self.duty_grid = np.asarray(aerodynamics.duty_grid, dtype=float)
        self.alpha_grid = np.asarray(aerodynamics.alpha_grid_rad, dtype=float)
        self.lift_table = np.asarray(aerodynamics.lift_table_n, dtype=float)
        if self.lift_table.shape != (len(self.duty_grid), len(self.alpha_grid)):
            raise ValueError("Aerodynamic lift table dimensions do not match its grids")
        if len(self.duty_grid) < 2 or len(self.alpha_grid) < 2:
            raise ValueError("Aerodynamic lift interpolation requires at least two grid points")
        if np.any(np.diff(self.duty_grid) <= 0) or np.any(np.diff(self.alpha_grid) <= 0):
            raise ValueError("Aerodynamic duty and angle grids must increase strictly")
        if not np.all(np.isfinite(self.lift_table)):
            raise ValueError("Aerodynamic lift table contains non-finite values")

    def lift_curve(self, fan_duty_percent):
        duty = float(np.clip(
            fan_duty_percent, self.duty_grid[0], self.duty_grid[-1]
        ))
        upper = int(np.searchsorted(self.duty_grid, duty, side="right"))
        lower = int(np.clip(upper - 1, 0, len(self.duty_grid) - 2))
        upper = lower + 1
        fraction = ((duty - self.duty_grid[lower])
                    / (self.duty_grid[upper] - self.duty_grid[lower]))
        curve = ((1.0 - fraction) * self.lift_table[lower]
                 + fraction * self.lift_table[upper])
        return duty, curve

    def trim(self, fan_duty_percent, lift_n, *, alpha_limit_rad,
             preferred_alpha_rad=0.0):
        duty, curve = self.lift_curve(fan_duty_percent)
        target = float(lift_n)
        candidates = []
        for index in range(len(self.alpha_grid) - 1):
            alpha_1, alpha_2 = self.alpha_grid[index:index + 2]
            if alpha_2 < -alpha_limit_rad or alpha_1 > alpha_limit_rad:
                continue
            lift_1, lift_2 = curve[index:index + 2]
            if lift_2 == lift_1:
                continue
            fraction = (target - lift_1) / (lift_2 - lift_1)
            if -1.0e-12 <= fraction <= 1.0 + 1.0e-12:
                alpha = alpha_1 + fraction * (alpha_2 - alpha_1)
                if abs(alpha) <= alpha_limit_rad + 1.0e-12:
                    slope = (lift_2 - lift_1) / (alpha_2 - alpha_1)
                    candidates.append((float(alpha), float(slope)))
        if not candidates:
            mask = np.abs(self.alpha_grid) <= alpha_limit_rad + 1.0e-12
            available = curve[mask]
            low = float(np.min(available)) if len(available) else float("nan")
            high = float(np.max(available)) if len(available) else float("nan")
            raise ValueError(
                f"Requested lift {target:.4f} N is outside the achievable range "
                f"[{low:.4f}, {high:.4f}] N at {duty:.2f}% fan duty and "
                f"|pitch| <= {np.rad2deg(alpha_limit_rad):.1f} deg"
            )
        # Avoid a stalled, negative-slope equilibrium when a normal branch exists.
        positive_slope = [candidate for candidate in candidates if candidate[1] > 0.0]
        usable = positive_slope or candidates
        alpha, slope = min(usable, key=lambda item: abs(item[0] - preferred_alpha_rad))
        return TrimPoint(duty, target, alpha, slope)


@dataclass(frozen=True)
class LQRDesign:
    gain: np.ndarray
    state_matrix: np.ndarray
    input_matrix: np.ndarray
    state_cost: np.ndarray
    input_cost: np.ndarray
    closed_loop_eigenvalues: np.ndarray
    design_trim: TrimPoint
    state_scales: np.ndarray
    lift_output: np.ndarray
    controllability_rank: int


def _linearize_wing_step(wing, trim_alpha_rad):
    equilibrium = np.asarray(
        [trim_alpha_rad, 0.0, trim_alpha_rad], dtype=float
    )

    def advance(state, pulse):
        return np.asarray(wing.step(state, pulse), dtype=float)

    state_epsilon = np.asarray([1.0e-4, 1.0e-3, 1.0e-4])
    state_matrix = np.empty((3, 3), dtype=float)
    for index, epsilon in enumerate(state_epsilon):
        offset = np.zeros(3)
        offset[index] = epsilon
        state_matrix[:, index] = (
            advance(equilibrium + offset, 0.0)
            - advance(equilibrium - offset, 0.0)
        ) / (2.0 * epsilon)
    pulse_epsilon = 1.0e-3
    input_matrix = (
        advance(equilibrium, pulse_epsilon)
        - advance(equilibrium, -pulse_epsilon)
    )[:, None] / (2.0 * pulse_epsilon)
    return state_matrix, input_matrix


def _lift_to_control_interval(step_a, step_b, number_of_steps):
    """Lift the local pending-pulse model to one control interval.

    The MPC and the rig apply a requested pulse bundle at the start of the
    interval. Around zero, the pending-pulse/clipping rule applies the complete
    fractional pulse on the first fine step and zero thereafter. Larger integer
    bundles are likewise emitted sequentially near the interval start.
    """
    control_a = np.linalg.matrix_power(step_a, number_of_steps)
    control_b = np.linalg.matrix_power(step_a, number_of_steps - 1) @ step_b
    return control_a, control_b


def _solve_discrete_are(a, b, q, r, *, tolerance, max_iterations):
    """Dependency-light Riccati iteration for the small stabilizable system."""
    p = q.copy()
    for _ in range(max_iterations):
        middle = r + b.T @ p @ b
        p_next = (
            q + a.T @ p @ a
            - a.T @ p @ b @ np.linalg.solve(middle, b.T @ p @ a)
        )
        p_next = 0.5 * (p_next + p_next.T)
        if np.max(np.abs(p_next - p)) <= tolerance:
            return p_next
        p = p_next
    raise RuntimeError("Discrete Riccati iteration did not converge")


def design_lqi(wing, trim_map, config: LQRExperimentConfig):
    """Design the gain from the identified wing and calibrated lift models."""
    model = config.model
    weights = config.weights
    target_lift_n = model.design_lift_g * GRAM_FORCE_TO_NEWTON
    trim = trim_map.trim(
        model.design_fan_duty_percent,
        target_lift_n,
        alpha_limit_rad=config.control.motor_angle_limit,
    )
    step_a, step_b = _linearize_wing_step(wing, trim.alpha_rad)
    stride = int(round(config.decision_period / model.model_dt_s))
    physical_a, physical_b = _lift_to_control_interval(step_a, step_b, stride)

    scales = np.asarray([
        model.wing_angle_scale_rad,
        model.wing_rate_scale_rad_s,
        model.motor_angle_scale_rad,
    ])
    scaled_a = physical_a * scales[None, :] / scales[:, None]
    scaled_b = physical_b / scales[:, None]
    lift_scale_n = model.lift_error_scale_g * GRAM_FORCE_TO_NEWTON
    lift_output = np.asarray([[
        trim.lift_slope_n_rad * model.wing_angle_scale_rad / lift_scale_n,
        0.0,
        0.0,
    ]])

    # z_k contains the integrated error at the current measurement. Therefore
    # z_(k+1) = z_k + dt*C*x_(k+1), including the current pulse contribution.
    dt = config.decision_period
    augmented_a = np.block([
        [scaled_a, np.zeros((3, 1))],
        [dt * lift_output @ scaled_a, np.ones((1, 1))],
    ])
    augmented_b = np.vstack((scaled_b, dt * lift_output @ scaled_b))

    controllability = np.hstack([
        np.linalg.matrix_power(augmented_a, index) @ augmented_b
        for index in range(4)
    ])
    rank = int(np.linalg.matrix_rank(controllability))
    if rank != 4:
        raise ValueError(f"Augmented wing/lift model is not controllable (rank {rank}/4)")

    q = np.zeros((4, 4), dtype=float)
    q[:3, :3] = (
        weights.lift_error * lift_output.T @ lift_output
        + np.diag([weights.wing_angle, weights.wing_rate, weights.motor_angle])
    )
    q[3, 3] = weights.integral_error
    r = np.asarray([[weights.pulse_effort]], dtype=float)
    p = _solve_discrete_are(
        augmented_a,
        augmented_b,
        q,
        r,
        tolerance=model.dare_tolerance,
        max_iterations=model.dare_max_iterations,
    )
    gain = np.linalg.solve(
        r + augmented_b.T @ p @ augmented_b,
        augmented_b.T @ p @ augmented_a,
    )
    eigenvalues = np.linalg.eigvals(augmented_a - augmented_b @ gain)
    if np.max(np.abs(eigenvalues)) >= 1.0:
        raise ValueError("Designed LQI closed loop is not discrete-time stable")
    return LQRDesign(
        gain=gain,
        state_matrix=augmented_a,
        input_matrix=augmented_b,
        state_cost=q,
        input_cost=r,
        closed_loop_eigenvalues=eigenvalues,
        design_trim=trim,
        state_scales=scales,
        lift_output=lift_output,
        controllability_rank=rank,
    )
