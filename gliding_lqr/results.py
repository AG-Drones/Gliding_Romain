"""Acquisition logs, persistence and plots for LQR testbench runs."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

import numpy as np


@dataclass
class LQRRunLog:
    episode_index: int = 0
    repetition_index: int = 0
    fan_profile: tuple = ()
    measurement_times: list = field(default_factory=list)
    lift_g: list = field(default_factory=list)
    reference_lift_g: list = field(default_factory=list)
    pitch_deg: list = field(default_factory=list)
    pitch_rate_deg_s: list = field(default_factory=list)
    fan_command_percent: list = field(default_factory=list)
    effective_fan_percent: list = field(default_factory=list)
    control_times: list = field(default_factory=list)
    signed_pulses: list = field(default_factory=list)
    raw_pulses: list = field(default_factory=list)
    trim_pitch_deg: list = field(default_factory=list)
    motor_angle_estimate_deg: list = field(default_factory=list)
    normalized_lift_error: list = field(default_factory=list)
    integral_error: list = field(default_factory=list)
    saturated: list = field(default_factory=list)
    aborted: bool = False
    stop_reason: str = ""

    def measurement(self, elapsed, measured, reference, fan_command, effective_fan):
        self.measurement_times.append(float(elapsed))
        self.lift_g.append(float(measured.lift))
        self.reference_lift_g.append(float(reference))
        self.pitch_deg.append(float(np.rad2deg(measured.pitch)))
        self.pitch_rate_deg_s.append(float(np.rad2deg(measured.pitch_rate)))
        self.fan_command_percent.append(float(fan_command))
        self.effective_fan_percent.append(float(effective_fan))

    def control(self, elapsed, command, motor_angle_after_rad):
        self.control_times.append(float(elapsed))
        self.signed_pulses.append(command.signed_pulses)
        self.raw_pulses.append(command.raw_pulses)
        self.trim_pitch_deg.append(float(np.rad2deg(command.trim_pitch_rad)))
        self.motor_angle_estimate_deg.append(float(np.rad2deg(motor_angle_after_rad)))
        self.normalized_lift_error.append(command.normalized_lift_error)
        self.integral_error.append(command.integral_error)
        self.saturated.append(command.saturated)

    def arrays(self):
        names = (
            "measurement_times", "lift_g", "reference_lift_g", "pitch_deg",
            "pitch_rate_deg_s", "fan_command_percent", "effective_fan_percent",
            "control_times", "signed_pulses", "raw_pulses", "trim_pitch_deg",
            "motor_angle_estimate_deg", "normalized_lift_error",
            "integral_error", "saturated",
        )
        return {name: np.asarray(getattr(self, name)) for name in names}


def save_results(logs, config, design, output_folder=None):
    folder = Path(output_folder or config.output_folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    run_metadata = []
    for log in logs:
        stem = (
            f"{config.test_name}_episode_{log.episode_index:03d}"
            f"_repeat_{log.repetition_index:03d}"
        )
        np.savez(folder / f"{stem}.npz", **log.arrays())
        run_metadata.append({
            "episode_index": log.episode_index,
            "repetition_index": log.repetition_index,
            "fan_profile": log.fan_profile,
            "aborted": log.aborted,
            "stop_reason": log.stop_reason,
            "samples": len(log.measurement_times),
            "actions": len(log.control_times),
        })
    metadata = {
        "config": asdict(config),
        "design": {
            "gain": design.gain.tolist(),
            "state_matrix": design.state_matrix.tolist(),
            "input_matrix": design.input_matrix.tolist(),
            "state_cost": design.state_cost.tolist(),
            "input_cost": design.input_cost.tolist(),
            "closed_loop_eigenvalues": [
                {"real": float(value.real), "imag": float(value.imag)}
                for value in design.closed_loop_eigenvalues
            ],
            "design_trim_pitch_deg": float(np.rad2deg(design.design_trim.alpha_rad)),
            "design_lift_slope_n_rad": design.design_trim.lift_slope_n_rad,
            "controllability_rank": design.controllability_rank,
        },
        "runs": run_metadata,
    }
    (folder / f"config_{config.test_name}.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return folder


def plot_results(logs, show=True):
    import matplotlib.pyplot as plt

    usable = [log for log in logs if log.measurement_times]
    if not usable:
        raise ValueError("No LQR measurements were recorded")
    log = usable[-1]
    figure, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(log.measurement_times, log.reference_lift_g, "--k", label="reference")
    axes[0].plot(log.measurement_times, log.lift_g, label="measured")
    axes[0].set_ylabel("lift (g)")
    axes[0].legend()
    axes[1].plot(log.measurement_times, log.pitch_deg, label="wing pitch")
    axes[1].plot(log.control_times, log.trim_pitch_deg, "--", label="aero trim")
    axes[1].set_ylabel("angle (deg)")
    axes[1].legend()
    axes[2].step(log.control_times, log.signed_pulses, where="post")
    axes[2].set_ylabel("pulses")
    axes[3].step(log.measurement_times, log.fan_command_percent,
                 where="post", label="command")
    axes[3].plot(log.measurement_times, log.effective_fan_percent,
                 label="modeled effective duty")
    axes[3].set(xlabel="time (s)", ylabel="fan PWM (%)")
    axes[3].legend()
    for axis in axes:
        axis.grid(True)
    figure.suptitle(f"LQR run: {log.stop_reason}")
    figure.tight_layout()
    if show:
        plt.show()
    return figure
