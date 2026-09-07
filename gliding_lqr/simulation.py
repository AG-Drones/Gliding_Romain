"""Hardware-free nonlinear simulation of the testbench LQI controller."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gliding_rl.gusts import make_episode_fan_profile

from .model import GRAM_FORCE_TO_NEWTON


@dataclass(frozen=True)
class SimulatedMeasurement:
    """The subset of a rig measurement consumed by ``LiftLQIController``."""

    lift: float
    pitch: float
    pitch_rate: float
    timestamp: float


@dataclass
class LQRSimulationResult:
    """Fine-step plant history plus commands issued at LQR decision times."""

    fan_profile: tuple = ()
    time_s: list = field(default_factory=list)
    lift_g: list = field(default_factory=list)
    reference_lift_g: list = field(default_factory=list)
    pitch_deg: list = field(default_factory=list)
    pitch_rate_deg_s: list = field(default_factory=list)
    motor_angle_deg: list = field(default_factory=list)
    fan_command_percent: list = field(default_factory=list)
    effective_fan_percent: list = field(default_factory=list)
    applied_pulse: list = field(default_factory=list)
    control_times_s: list = field(default_factory=list)
    signed_pulses: list = field(default_factory=list)
    raw_pulses: list = field(default_factory=list)
    trim_pitch_deg: list = field(default_factory=list)
    normalized_lift_error: list = field(default_factory=list)
    integral_error: list = field(default_factory=list)
    saturated: list = field(default_factory=list)
    outcome: str = "duration_complete"

    def arrays(self):
        names = (
            "time_s", "lift_g", "reference_lift_g", "pitch_deg",
            "pitch_rate_deg_s", "motor_angle_deg", "fan_command_percent",
            "effective_fan_percent", "applied_pulse", "control_times_s",
            "signed_pulses", "raw_pulses", "trim_pitch_deg",
            "normalized_lift_error", "integral_error", "saturated",
        )
        return {name: np.asarray(getattr(self, name)) for name in names}

    @property
    def tracking_rmse_g(self):
        if not self.lift_g:
            return float("nan")
        error = np.asarray(self.lift_g) - np.asarray(self.reference_lift_g)
        return float(np.sqrt(np.mean(error**2)))


def prescribed_fan_duty(episode_time_s, control, profile):
    """Evaluate the same bounded, rounded fan schedule used on the testbench."""
    offset = 0.0
    for start_time, disturbance in profile:
        if episode_time_s < start_time:
            break
        offset = disturbance
    return int(np.clip(
        np.rint(control.fan_reference + offset), control.fan_min, control.fan_max
    ))


def _scalar_reference(reference_lift, time_s):
    value = np.asarray(reference_lift(float(time_s)), dtype=float)
    if value.size != 1 or not np.isfinite(value).all():
        raise ValueError("reference_lift must return one finite value")
    return float(value.reshape(-1)[0])


def run_simulation(
    controller,
    wing,
    fan,
    aerodynamics,
    reference_lift,
    config,
    *,
    fan_profile=None,
    episode_index=0,
    initial_pitch_rad=0.0,
):
    """Simulate the nonlinear plant under the physical testbench LQI policy.

    Motor bundles are executed one pulse per fine model step, exactly as in the
    MPC simulation. The LQI is evaluated only at ``decision_frequency_hz``.
    Fan duty follows the configured profile and is not a control input.
    """
    dt = float(wing.simulation.model_dt_s)
    if not np.isclose(dt, fan.simulation.model_dt_s):
        raise ValueError("Wing and fan models must use the same model time step")
    if not np.isclose(dt, config.model.model_dt_s):
        raise ValueError("Plant and LQI design must use the same model time step")
    decision_steps_float = config.decision_period / dt
    decision_steps = int(round(decision_steps_float))
    if decision_steps < 1 or not np.isclose(decision_steps, decision_steps_float):
        raise ValueError("decision period must be an integer number of model steps")
    if config.control.maximum_pulses_per_decision > decision_steps:
        raise ValueError(
            "maximum_pulses_per_decision cannot exceed the fine steps in a decision interval"
        )
    if not np.isfinite(initial_pitch_rad):
        raise ValueError("initial_pitch_rad must be finite")

    if fan_profile is None:
        fan_profile = make_episode_fan_profile(
            config.control, config.duration_s, episode_index
        )
    result = LQRSimulationResult(fan_profile=tuple(fan_profile))
    fan_command = prescribed_fan_duty(0.0, config.control, fan_profile)
    # Rig.prepare_episode lets the fan settle before a bench run. Starting the
    # simulated effective duty at the first command reproduces that condition.
    effective_fan = float(fan_command)
    fan_history = fan.initial_history(effective_fan)
    wing_state = np.asarray(
        [initial_pitch_rad, 0.0, initial_pitch_rad], dtype=float
    )
    controller.reset(motor_angle_rad=initial_pitch_rad)
    pending_pulses = 0
    number_of_steps_float = config.duration_s / dt
    number_of_steps = int(round(number_of_steps_float))
    if number_of_steps < 1 or not np.isclose(number_of_steps, number_of_steps_float):
        raise ValueError("simulation duration must be an integer number of model steps")

    for model_step in range(number_of_steps):
        current_time = model_step * dt
        fan_command = prescribed_fan_duty(
            current_time, config.control, fan_profile
        )
        lift_n, _ = aerodynamics.forces(effective_fan, wing_state[0])
        lift_g = float(np.asarray(lift_n)) / GRAM_FORCE_TO_NEWTON

        if model_step % decision_steps == 0:
            reference_g = _scalar_reference(reference_lift, current_time)
            measurement = SimulatedMeasurement(
                lift=lift_g,
                pitch=float(wing_state[0]),
                pitch_rate=float(wing_state[1]),
                timestamp=current_time,
            )
            try:
                command = controller.command(
                    measurement, reference_g, effective_fan
                )
            except ValueError as error:
                result.outcome = f"infeasible_trim: {error}"
                break
            pending_pulses = command.signed_pulses
            controller.commit(command.signed_pulses)
            result.control_times_s.append(current_time)
            result.signed_pulses.append(command.signed_pulses)
            result.raw_pulses.append(command.raw_pulses)
            result.trim_pitch_deg.append(np.rad2deg(command.trim_pitch_rad))
            result.normalized_lift_error.append(command.normalized_lift_error)
            result.integral_error.append(command.integral_error)
            result.saturated.append(command.saturated)

        applied_pulse = int(np.clip(pending_pulses, -1, 1))
        pending_pulses -= applied_pulse
        wing_state = np.asarray(
            wing.step(wing_state, float(applied_pulse)), dtype=float
        )
        effective_fan, fan_history = fan.step(
            float(fan_command), effective_fan, fan_history
        )
        effective_fan = float(np.asarray(effective_fan))
        lift_n, _ = aerodynamics.forces(effective_fan, wing_state[0])
        lift_g = float(np.asarray(lift_n)) / GRAM_FORCE_TO_NEWTON
        next_time = current_time + dt
        reference_g = _scalar_reference(reference_lift, next_time)

        result.time_s.append(next_time)
        result.lift_g.append(lift_g)
        result.reference_lift_g.append(reference_g)
        result.pitch_deg.append(float(np.rad2deg(wing_state[0])))
        result.pitch_rate_deg_s.append(float(np.rad2deg(wing_state[1])))
        result.motor_angle_deg.append(float(np.rad2deg(wing_state[2])))
        result.fan_command_percent.append(float(fan_command))
        result.effective_fan_percent.append(effective_fan)
        result.applied_pulse.append(applied_pulse)

        finite_state = np.asarray([
            *wing_state, effective_fan, lift_g, reference_g
        ])
        if not np.all(np.isfinite(finite_state)):
            result.outcome = "nonfinite_state"
            break
        if abs(wing_state[0]) > config.control.hard_pitch_limit:
            result.outcome = "hard_pitch_limit"
            break
        if (config.control.abort_if_out_of_bounds
                and abs(wing_state[0]) > config.control.pitch_limit):
            result.outcome = "pitch_limit"
            break

    return result


def save_simulation(result, output_path):
    """Save one simulation to a compressed NumPy archive."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        **result.arrays(),
        fan_profile=np.asarray(result.fan_profile, dtype=float),
        outcome=np.asarray(result.outcome),
        tracking_rmse_g=np.asarray(result.tracking_rmse_g),
    )
    return output_path


def plot_simulation(result, show=True):
    """Plot lift tracking, actuator motion, commands, and the fan gust."""
    if not result.time_s:
        raise ValueError("No LQR simulation samples were recorded")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(result.time_s, result.reference_lift_g, "--k", label="reference")
    axes[0].plot(result.time_s, result.lift_g, label="simulated lift")
    axes[0].set_ylabel("lift (g)")
    axes[0].legend()
    axes[1].plot(result.time_s, result.pitch_deg, label="wing pitch")
    axes[1].plot(result.time_s, result.motor_angle_deg, label="motor angle")
    axes[1].plot(result.control_times_s, result.trim_pitch_deg, "--", label="aero trim")
    axes[1].set_ylabel("angle (deg)")
    axes[1].legend()
    axes[2].step(result.control_times_s, result.signed_pulses, where="post",
                 label="requested bundle")
    axes[2].step(result.time_s, result.applied_pulse, where="post", alpha=0.55,
                 label="applied fine-step pulse")
    axes[2].set_ylabel("pulses")
    axes[2].legend()
    axes[3].step(result.time_s, result.fan_command_percent, where="post",
                 label="fan command")
    axes[3].plot(result.time_s, result.effective_fan_percent,
                 label="effective fan")
    axes[3].set(xlabel="time (s)", ylabel="fan PWM (%)")
    axes[3].legend()
    for axis in axes:
        axis.grid(True)
    figure.suptitle(
        f"LQI simulation: {result.outcome}; RMSE={result.tracking_rmse_g:.2f} g"
    )
    figure.tight_layout()
    if show:
        plt.show()
    return figure
