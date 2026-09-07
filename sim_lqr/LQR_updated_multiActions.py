"""Single-file LQR replacement for ``MPCJAX_updated_multiActions.py``.

The nonlinear lift table, fan lag, flexible-wing dynamics, quantized motor
pulses, reference signal, and simulation loop are retained. The MPC horizon
and optimizer are replaced by the same pitch-only LQI structure used on the
testbench. Fan PWM is a prescribed disturbance, not a control input.
"""

import argparse
from pathlib import Path
import sys

import numpy as np


# Simulation and identified actuator parameters.
TF = 15.0
DT = 0.005
CONTROL_INTERVAL = 0.25
ZETA = 0.029
WN = 109.44
NUMERATOR_RATE = -5.12
MOTOR_STEP_RAD = np.deg2rad(0.225)
FAN_TIME_CONSTANT_S = 2.6

# Testbench-equivalent constraints.
MAX_PULSES_PER_DECISION = 10
MOTOR_ANGLE_LIMIT_RAD = np.deg2rad(12.0)
PITCH_SOFT_LIMIT_RAD = np.deg2rad(12.0)
PITCH_LIMIT_RAD = np.deg2rad(15.0)
HARD_PITCH_LIMIT_RAD = np.deg2rad(19.0)
INTEGRAL_LIMIT = 2.0

# State normalization and LQI weights from the testbench controller.
LIFT_ERROR_SCALE_G = 40.0
WING_ANGLE_SCALE_RAD = np.deg2rad(12.0)
WING_RATE_SCALE_RAD_S = np.deg2rad(50.0)
MOTOR_ANGLE_SCALE_RAD = np.deg2rad(12.0)
Q_LIFT = 10.0
Q_WING_ANGLE = 0.2
Q_WING_RATE = 0.05
Q_MOTOR_ANGLE = 0.05
Q_INTEGRAL = 2.0
R_PULSES = 0.25


def lift_reference(time_s):
    """Original ``reference_lift.py`` ref_2 signal, in gram-force."""
    time_s = np.asarray(time_s, dtype=float)
    return np.where(
        time_s < 4.0,
        20.0,
        np.where(
            time_s < 5.5,
            40.0,
            40.0 + 20.0 * np.sin(2.0 * np.pi * 0.1 * (time_s - 5.5)),
        ),
    )


def fan_command(time_s):
    """Testbench fan-gust profile: 40 -> 45 -> 40 -> 50 -> 40 percent."""
    if time_s < 3.0:
        return 40.0
    if time_s < 6.0:
        return 45.0
    if time_s < 9.0:
        return 40.0
    if time_s < 12.0:
        return 50.0
    return 40.0


def _find_directory(candidates, label):
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"{label} not found; checked: {checked}")


def load_experimental_polar(repository, weight_calibration=37,
                            polar_calibration=37, repeats=2):
    """Load the lift table from either original or refactored folder names."""
    import joblib

    root = Path(repository).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from UTILS.utils import loadPolarData

    weights = _find_directory((
        root / "calibration_data" / "weight_output"
        / f"CALIBRATION_{weight_calibration}",
        root / "Post processing" / "weight_output"
        / f"CALIBRATION_{weight_calibration}",
    ), "Calibration weights")
    polar = _find_directory((
        root / "calibration_data" / f"polar_{polar_calibration}",
        root / "DIOGENIS" / f"polar_{polar_calibration}",
    ), "Polar calibration")

    ridge = joblib.load(weights / "ridge_model.joblib")
    scaler = joblib.load(weights / "x_scaler.joblib")
    ridge_dictionary = {
        "model": ridge,
        "scaler": scaler,
        "basis_type": "lc",
    }
    duty_with_zero = [0, 30, 35, 40, 45, 50]
    pitch_list, _, force_list, lift_zero, _ = loadPolarData(
        duty_with_zero,
        repeats,
        ridge_dictionary,
        removeOulier=True,
        folder_polar=str(polar) + "/",
    )
    alpha_grid = np.deg2rad(np.asarray(pitch_list[0], dtype=float))
    lift_table = np.asarray([
        force[0, :] - lift_zero(pitch)
        for force, pitch in zip(force_list, pitch_list)
    ], dtype=float)
    return np.asarray(duty_with_zero[1:], dtype=float), alpha_grid, lift_table


def synthetic_polar(wing_area_m2=0.0525, air_density_kg_m3=1.225):
    """Analytic lift table for a dependency-free smoke test."""
    duty_grid = np.linspace(30.0, 50.0, 9)
    alpha_grid = np.deg2rad(np.linspace(-15.0, 15.0, 31))
    speed = 5.0 + 0.5 * (duty_grid - 30.0)
    dynamic_pressure = 0.5 * air_density_kg_m3 * speed[:, None] ** 2
    lift_coefficient = np.clip(
        2.0 * np.pi * alpha_grid[None, :], -1.2, 1.2
    )
    lift_newton = dynamic_pressure * wing_area_m2 * lift_coefficient
    lift_gram_force = lift_newton / 9.80665e-3
    return duty_grid, alpha_grid, lift_gram_force


def lift_curve(duty, duty_grid, lift_table):
    duty = float(np.clip(duty, duty_grid[0], duty_grid[-1]))
    upper = int(np.searchsorted(duty_grid, duty, side="right"))
    lower = int(np.clip(upper - 1, 0, len(duty_grid) - 2))
    upper = lower + 1
    fraction = (
        (duty - duty_grid[lower])
        / (duty_grid[upper] - duty_grid[lower])
    )
    return (1.0 - fraction) * lift_table[lower] + fraction * lift_table[upper]


def interpolated_lift(duty, alpha, duty_grid, alpha_grid, lift_table):
    curve = lift_curve(duty, duty_grid, lift_table)
    return float(np.interp(
        np.clip(alpha, alpha_grid[0], alpha_grid[-1]), alpha_grid, curve
    ))


def aerodynamic_trim(duty, target_lift_g, duty_grid, alpha_grid, lift_table,
                     preferred_alpha=0.0):
    """Invert the lift table on a positive-slope, non-stalled branch."""
    curve = lift_curve(duty, duty_grid, lift_table)
    candidates = []
    for index in range(len(alpha_grid) - 1):
        alpha_1, alpha_2 = alpha_grid[index:index + 2]
        if alpha_2 < -MOTOR_ANGLE_LIMIT_RAD or alpha_1 > MOTOR_ANGLE_LIMIT_RAD:
            continue
        lift_1, lift_2 = curve[index:index + 2]
        if lift_2 == lift_1:
            continue
        fraction = (target_lift_g - lift_1) / (lift_2 - lift_1)
        if -1.0e-12 <= fraction <= 1.0 + 1.0e-12:
            alpha = alpha_1 + fraction * (alpha_2 - alpha_1)
            if abs(alpha) <= MOTOR_ANGLE_LIMIT_RAD + 1.0e-12:
                slope = (lift_2 - lift_1) / (alpha_2 - alpha_1)
                candidates.append((float(alpha), float(slope)))
    positive_slope = [item for item in candidates if item[1] > 0.0]
    usable = positive_slope or candidates
    if not usable:
        mask = np.abs(alpha_grid) <= MOTOR_ANGLE_LIMIT_RAD + 1.0e-12
        raise ValueError(
            f"{target_lift_g:.2f} g is outside the lift range "
            f"[{curve[mask].min():.2f}, {curve[mask].max():.2f}] g at "
            f"fan duty {duty:.2f}%"
        )
    return min(usable, key=lambda item: abs(item[0] - preferred_alpha))


def wing_step(state, pulse, dt=DT):
    """Identified flexible-wing state [angle, rate, motor angle]."""
    angle, rate, motor_angle = np.asarray(state, dtype=float)
    a1 = 2.0 * ZETA * WN
    a0 = WN**2
    b1 = NUMERATOR_RATE
    b0 = WN**2
    motor_next = motor_angle + float(pulse) * MOTOR_STEP_RAD
    motor_rate = (motor_next - motor_angle) / dt
    acceleration = (
        -a1 * rate - a0 * angle + b1 * motor_rate + b0 * motor_next
    )
    rate_next = rate + acceleration * dt
    angle_next = angle + rate_next * dt
    return np.asarray([angle_next, rate_next, motor_next])


def linearize_control_interval(trim_alpha, control_steps):
    """Linearize the fine plant and lift it to one LQI decision interval."""
    equilibrium = np.asarray([trim_alpha, 0.0, trim_alpha])
    state_epsilon = np.asarray([1.0e-4, 1.0e-3, 1.0e-4])
    step_a = np.empty((3, 3))
    for index, epsilon in enumerate(state_epsilon):
        offset = np.zeros(3)
        offset[index] = epsilon
        step_a[:, index] = (
            wing_step(equilibrium + offset, 0.0)
            - wing_step(equilibrium - offset, 0.0)
        ) / (2.0 * epsilon)
    pulse_epsilon = 1.0e-3
    step_b = (
        wing_step(equilibrium, pulse_epsilon)
        - wing_step(equilibrium, -pulse_epsilon)
    )[:, None] / (2.0 * pulse_epsilon)
    control_a = np.linalg.matrix_power(step_a, control_steps)
    control_b = np.linalg.matrix_power(step_a, control_steps - 1) @ step_b
    return control_a, control_b


def solve_discrete_are(a, b, q, r, tolerance=1.0e-10,
                       maximum_iterations=10_000):
    """Small dependency-free Riccati iteration."""
    p = q.copy()
    for _ in range(maximum_iterations):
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


def design_lqi(duty_grid, alpha_grid, lift_table, control_steps,
               design_lift_g=30.0, design_fan_duty=40.0):
    trim_alpha, lift_slope = aerodynamic_trim(
        design_fan_duty,
        design_lift_g,
        duty_grid,
        alpha_grid,
        lift_table,
    )
    physical_a, physical_b = linearize_control_interval(
        trim_alpha, control_steps
    )
    scales = np.asarray([
        WING_ANGLE_SCALE_RAD,
        WING_RATE_SCALE_RAD_S,
        MOTOR_ANGLE_SCALE_RAD,
    ])
    scaled_a = physical_a * scales[None, :] / scales[:, None]
    scaled_b = physical_b / scales[:, None]
    lift_output = np.asarray([[
        lift_slope * WING_ANGLE_SCALE_RAD / LIFT_ERROR_SCALE_G,
        0.0,
        0.0,
    ]])
    augmented_a = np.block([
        [scaled_a, np.zeros((3, 1))],
        [CONTROL_INTERVAL * lift_output @ scaled_a, np.ones((1, 1))],
    ])
    augmented_b = np.vstack((
        scaled_b,
        CONTROL_INTERVAL * lift_output @ scaled_b,
    ))
    controllability = np.hstack([
        np.linalg.matrix_power(augmented_a, index) @ augmented_b
        for index in range(4)
    ])
    if np.linalg.matrix_rank(controllability) != 4:
        raise ValueError("The augmented wing/lift model is not controllable")
    q = np.zeros((4, 4))
    q[:3, :3] = (
        Q_LIFT * lift_output.T @ lift_output
        + np.diag([Q_WING_ANGLE, Q_WING_RATE, Q_MOTOR_ANGLE])
    )
    q[3, 3] = Q_INTEGRAL
    r = np.asarray([[R_PULSES]])
    p = solve_discrete_are(augmented_a, augmented_b, q, r)
    gain = np.linalg.solve(
        r + augmented_b.T @ p @ augmented_b,
        augmented_b.T @ p @ augmented_a,
    )
    poles = np.linalg.eigvals(augmented_a - augmented_b @ gain)
    if np.max(np.abs(poles)) >= 1.0:
        raise ValueError("The designed discrete LQI is unstable")
    return gain, scales, trim_alpha, poles


class LQIController:
    def __init__(self, gain, scales, duty_grid, alpha_grid, lift_table,
                 design_trim):
        self.gain = gain
        self.scales = scales
        self.duty_grid = duty_grid
        self.alpha_grid = alpha_grid
        self.lift_table = lift_table
        self.motor_angle_estimate = 0.0
        self.integral_error = 0.0
        self.previous_trim = design_trim

    def _feedback(self, angle, rate, trim, integral_error):
        state = np.asarray([
            (angle - trim) / self.scales[0],
            rate / self.scales[1],
            (self.motor_angle_estimate - trim) / self.scales[2],
            integral_error,
        ])
        return -float((self.gain @ state).item())

    def _limit(self, raw_pulses, measured_angle):
        requested = int(np.rint(raw_pulses))
        lower_angle = int(np.ceil(
            (-MOTOR_ANGLE_LIMIT_RAD - self.motor_angle_estimate)
            / MOTOR_STEP_RAD - 1.0e-12
        ))
        upper_angle = int(np.floor(
            (MOTOR_ANGLE_LIMIT_RAD - self.motor_angle_estimate)
            / MOTOR_STEP_RAD + 1.0e-12
        ))
        lower = max(-MAX_PULSES_PER_DECISION, lower_angle)
        upper = min(MAX_PULSES_PER_DECISION, upper_angle)
        limited = int(np.clip(requested, lower, upper))
        if measured_angle >= PITCH_SOFT_LIMIT_RAD and limited > 0:
            return 0
        if measured_angle <= -PITCH_SOFT_LIMIT_RAD and limited < 0:
            return 0
        return limited

    def command(self, lift_g, angle, rate, reference_g, effective_fan):
        trim, _ = aerodynamic_trim(
            effective_fan,
            reference_g,
            self.duty_grid,
            self.alpha_grid,
            self.lift_table,
            preferred_alpha=self.previous_trim,
        )
        self.previous_trim = trim
        normalized_error = (lift_g - reference_g) / LIFT_ERROR_SCALE_G
        candidate_integral = float(np.clip(
            self.integral_error + CONTROL_INTERVAL * normalized_error,
            -INTEGRAL_LIMIT,
            INTEGRAL_LIMIT,
        ))
        raw = self._feedback(angle, rate, trim, candidate_integral)
        pulses = self._limit(raw, angle)
        saturated = pulses != int(np.rint(raw))

        raw_without_update = self._feedback(
            angle, rate, trim, self.integral_error
        )
        if not saturated or abs(raw) <= abs(raw_without_update):
            self.integral_error = candidate_integral
        else:
            raw = raw_without_update
            pulses = self._limit(raw, angle)
            saturated = pulses != int(np.rint(raw))

        self.motor_angle_estimate += pulses * MOTOR_STEP_RAD
        return pulses, raw, trim, normalized_error, saturated


def run_simulation(duty_grid, alpha_grid, lift_table, duration_s=TF):
    control_steps_float = CONTROL_INTERVAL / DT
    control_steps = int(round(control_steps_float))
    if not np.isclose(control_steps, control_steps_float):
        raise ValueError("CONTROL_INTERVAL must be an integer multiple of DT")
    number_of_steps_float = duration_s / DT
    number_of_steps = int(round(number_of_steps_float))
    if not np.isclose(number_of_steps, number_of_steps_float):
        raise ValueError("duration must be an integer multiple of DT")

    gain, scales, design_trim, poles = design_lqi(
        duty_grid, alpha_grid, lift_table, control_steps
    )
    controller = LQIController(
        gain, scales, duty_grid, alpha_grid, lift_table, design_trim
    )
    print("LQI gain [wing angle, wing rate, motor angle, integral]:")
    print(np.array2string(gain, precision=6, suppress_small=True))
    print("Closed-loop pole magnitudes:", np.abs(poles))

    wing_state = np.zeros(3)
    effective_fan = fan_command(0.0)  # fan is pre-settled before acquisition
    pending_pulses = 0
    outcome = "duration_complete"
    history = {
        "time": [], "lift": [], "reference": [], "wing_angle": [],
        "wing_rate": [], "motor_angle": [], "fan_command": [],
        "effective_fan": [], "applied_pulse": [], "control_time": [],
        "pulse_command": [], "raw_pulses": [], "trim_angle": [],
        "integral_error": [], "saturated": [],
    }

    for step in range(number_of_steps):
        time_s = step * DT
        commanded_fan = fan_command(time_s)
        lift_g = interpolated_lift(
            effective_fan, wing_state[0], duty_grid, alpha_grid, lift_table
        )
        if step % control_steps == 0:
            reference_g = float(lift_reference(time_s))
            try:
                command = controller.command(
                    lift_g,
                    wing_state[0],
                    wing_state[1],
                    reference_g,
                    effective_fan,
                )
            except ValueError as error:
                outcome = f"infeasible_trim: {error}"
                break
            pending_pulses, raw, trim, _, saturated = command
            history["control_time"].append(time_s)
            history["pulse_command"].append(pending_pulses)
            history["raw_pulses"].append(raw)
            history["trim_angle"].append(trim)
            history["integral_error"].append(controller.integral_error)
            history["saturated"].append(saturated)

        applied_pulse = int(np.clip(pending_pulses, -1, 1))
        pending_pulses -= applied_pulse
        wing_state = wing_step(wing_state, applied_pulse)
        effective_fan += DT * (
            commanded_fan - effective_fan
        ) / FAN_TIME_CONSTANT_S
        next_time = time_s + DT
        lift_g = interpolated_lift(
            effective_fan, wing_state[0], duty_grid, alpha_grid, lift_table
        )

        history["time"].append(next_time)
        history["lift"].append(lift_g)
        history["reference"].append(float(lift_reference(next_time)))
        history["wing_angle"].append(wing_state[0])
        history["wing_rate"].append(wing_state[1])
        history["motor_angle"].append(wing_state[2])
        history["fan_command"].append(commanded_fan)
        history["effective_fan"].append(effective_fan)
        history["applied_pulse"].append(applied_pulse)

        values = np.asarray([*wing_state, effective_fan, lift_g])
        if not np.all(np.isfinite(values)):
            outcome = "nonfinite_state"
            break
        if abs(wing_state[0]) > HARD_PITCH_LIMIT_RAD:
            outcome = "hard_pitch_limit"
            break
        if abs(wing_state[0]) > PITCH_LIMIT_RAD:
            outcome = "pitch_limit"
            break

    history = {name: np.asarray(values) for name, values in history.items()}
    history["outcome"] = outcome
    error = history["lift"] - history["reference"]
    history["tracking_rmse_g"] = (
        float(np.sqrt(np.mean(error**2))) if len(error) else float("nan")
    )
    print(
        f"Outcome: {outcome}; {len(history['time'])} model steps; "
        f"tracking RMSE: {history['tracking_rmse_g']:.3f} g"
    )
    return history


def plot_history(history):
    import matplotlib.pyplot as plt

    time_s = history["time"]
    figure, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(time_s, history["reference"], "--k", label="reference")
    axes[0].plot(time_s, history["lift"], label="simulated lift")
    axes[0].set_ylabel("lift (g)")
    axes[0].legend()
    axes[1].plot(time_s, np.rad2deg(history["wing_angle"]), label="wing")
    axes[1].plot(time_s, np.rad2deg(history["motor_angle"]), label="motor")
    axes[1].plot(
        history["control_time"],
        np.rad2deg(history["trim_angle"]),
        "--",
        label="aerodynamic trim",
    )
    axes[1].set_ylabel("angle (deg)")
    axes[1].legend()
    axes[2].step(
        history["control_time"], history["pulse_command"], where="post"
    )
    axes[2].set_ylabel("pulse command")
    axes[3].step(time_s, history["fan_command"], where="post", label="command")
    axes[3].plot(time_s, history["effective_fan"], label="effective fan")
    axes[3].set(xlabel="time (s)", ylabel="fan PWM (%)")
    axes[3].legend()
    for axis in axes:
        axis.grid(True)
    figure.suptitle(
        f"LQI simulation: {history['outcome']}; "
        f"RMSE={history['tracking_rmse_g']:.2f} g"
    )
    figure.tight_layout()
    plt.show()


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Single-file LQI version of MPCJAX_updated_multiActions"
    )
    parser.add_argument(
        "--repository",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Original repository root (defaults to the parent of sim_lqr)",
    )
    parser.add_argument("--synthetic-polar", action="store_true")
    parser.add_argument("--weight-calibration", type=int, default=37)
    parser.add_argument("--polar-calibration", type=int, default=37)
    parser.add_argument("--duration", type=float, default=TF)
    parser.add_argument("--save", type=Path, help="Optional .npz output path")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    if arguments.synthetic_polar:
        polar = synthetic_polar()
    else:
        polar = load_experimental_polar(
            arguments.repository,
            weight_calibration=arguments.weight_calibration,
            polar_calibration=arguments.polar_calibration,
        )
    history = run_simulation(*polar, duration_s=arguments.duration)
    if arguments.save is not None:
        output = arguments.save.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **history)
        print(f"Saved {output}")
    if not arguments.no_plot and len(history["time"]):
        plot_history(history)
    return 0 if history["outcome"] == "duration_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
