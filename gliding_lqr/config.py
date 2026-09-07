"""Configuration for the pitch-only lift-tracking LQR experiment."""

from dataclasses import dataclass, field
from math import isfinite, radians

from gliding_rl.config import ControlConfig, RigConfig


@dataclass(frozen=True)
class LQRControlConfig(ControlConfig):
    """The fan is a prescribed gust and signed motor pulses control pitch."""

    number_of_actions: int = 1
    maximum_pulses_per_decision: int = 10
    motor_angle_limit: float = radians(12.0)
    integral_limit: float = 2.0

    def __post_init__(self):
        super().__post_init__()
        if self.number_of_actions != 1:
            raise ValueError("LQR controls pitch only; fan duty is a disturbance")
        if (isinstance(self.maximum_pulses_per_decision, bool)
                or not isinstance(self.maximum_pulses_per_decision, int)
                or self.maximum_pulses_per_decision < 1):
            raise ValueError("maximum_pulses_per_decision must be a positive integer")
        if not 0.0 < self.motor_angle_limit <= self.pitch_limit:
            raise ValueError("motor_angle_limit must be positive and no larger than pitch_limit")
        if not isfinite(self.integral_limit) or self.integral_limit <= 0.0:
            raise ValueError("integral_limit must be finite and positive")


@dataclass(frozen=True)
class LQRModelConfig:
    """Linearization point, state scaling and numerical design settings."""

    model_dt_s: float = 0.005
    design_lift_g: float = 30.0
    design_fan_duty_percent: float = 40.0
    lift_error_scale_g: float = 40.0
    wing_angle_scale_rad: float = radians(12.0)
    wing_rate_scale_rad_s: float = radians(50.0)
    motor_angle_scale_rad: float = radians(12.0)
    weight_calibration: int = 37
    polar_calibration: int = 37
    polar_repeats: int = 2
    dare_tolerance: float = 1.0e-10
    dare_max_iterations: int = 10_000

    def __post_init__(self):
        positive = (
            self.model_dt_s,
            self.lift_error_scale_g,
            self.wing_angle_scale_rad,
            self.wing_rate_scale_rad_s,
            self.motor_angle_scale_rad,
            self.polar_repeats,
            self.dare_tolerance,
            self.dare_max_iterations,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("LQR model scales, time step and solver settings must be positive")


@dataclass(frozen=True)
class LQRWeights:
    """Weights for normalized lift/actuator states and pulse effort."""

    lift_error: float = 10.0
    wing_angle: float = 0.2
    wing_rate: float = 0.05
    motor_angle: float = 0.05
    integral_error: float = 2.0
    pulse_effort: float = 0.25

    def __post_init__(self):
        values = (
            self.lift_error,
            self.wing_angle,
            self.wing_rate,
            self.motor_angle,
            self.integral_error,
            self.pulse_effort,
        )
        if any(not isfinite(value) or value < 0.0 for value in values):
            raise ValueError("LQR weights must be finite and nonnegative")
        if self.pulse_effort <= 0.0:
            raise ValueError("pulse_effort must be positive")


@dataclass(frozen=True)
class LQRExperimentConfig:
    control: LQRControlConfig = field(default_factory=LQRControlConfig)
    model: LQRModelConfig = field(default_factory=LQRModelConfig)
    weights: LQRWeights = field(default_factory=LQRWeights)
    rig: RigConfig = field(default_factory=RigConfig)
    episodes: int = 1
    repetitions: int = 1
    duration_s: float = 15.0
    decision_frequency_hz: float = 4.0
    output_folder: str = "./data_control/lqr/"
    test_name: str = "LQR"
    plot_results: bool = True

    def __post_init__(self):
        values = (
            self.episodes,
            self.repetitions,
            self.duration_s,
            self.decision_frequency_hz,
        )
        if any(value <= 0 for value in values):
            raise ValueError("Episode counts, duration and decision frequency must be positive")
        ratio = self.decision_period / self.model.model_dt_s
        if abs(ratio - round(ratio)) > 1.0e-10:
            raise ValueError("decision period must be an integer multiple of model_dt_s")

    @property
    def decision_period(self):
        return 1.0 / self.decision_frequency_hz
