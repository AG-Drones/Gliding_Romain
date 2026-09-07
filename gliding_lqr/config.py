"""Configuration for the pitch-only lift-tracking LQR experiment."""

from dataclasses import dataclass, field
from math import isfinite, radians
from typing import Optional

@dataclass(frozen=True)
class LQRControlConfig:
    """The fan is a prescribed gust and signed motor pulses control pitch."""

    number_of_actions: int = 1
    fan_min: int = 40
    fan_max: int = 50
    fan_reference: int = 40
    fan_profile: tuple = (
        (0.0, 0.0), (3.0, 5.0), (6.0, 0.0), (9.0, 10.0), (12.0, 0.0)
    )
    fan_gust_mode: str = "profile"
    random_fan_offset_bounds: tuple = (0.0, 10.0)
    random_fan_hold_s: tuple = (1.0, 3.0)
    random_fan_seed: Optional[int] = None
    pitch_soft_limit: float = radians(12.0)
    pitch_limit: float = radians(15.0)
    hard_pitch_limit: float = radians(19.0)
    abort_if_out_of_bounds: bool = True
    lift_bounds: tuple = (-100.0, 250.0)
    maximum_pulses_per_decision: int = 10
    motor_angle_limit: float = radians(12.0)
    integral_limit: float = 2.0

    def __post_init__(self):
        if self.number_of_actions != 1:
            raise ValueError("LQR controls pitch only; fan duty is a disturbance")
        if self.fan_min >= self.fan_max:
            raise ValueError("Fan bounds must have positive width")
        if not self.fan_min <= self.fan_reference <= self.fan_max:
            raise ValueError("Fan reference must lie inside the fan bounds")
        if any(a[0] >= b[0] for a, b in zip(self.fan_profile, self.fan_profile[1:])):
            raise ValueError("Fan profile times must increase strictly")
        if self.fan_gust_mode not in ("profile", "random"):
            raise ValueError('fan_gust_mode must be "profile" or "random"')
        low, high = self.random_fan_offset_bounds
        if not (isfinite(low) and isfinite(high) and low <= high):
            raise ValueError("Random fan offsets must be finite and ordered")
        low, high = self.random_fan_hold_s
        if not (isfinite(low) and isfinite(high) and 0.0 < low <= high):
            raise ValueError("Random fan hold times must be finite, positive and ordered")
        seed = self.random_fan_seed
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        ):
            raise ValueError("Random fan seed must be None or a nonnegative integer")
        if not 0.0 < self.pitch_soft_limit <= self.pitch_limit < self.hard_pitch_limit:
            raise ValueError("Pitch limits must be positive and strictly ordered")
        if self.lift_bounds[0] >= self.lift_bounds[1]:
            raise ValueError("Lift bounds must have positive width")
        if (isinstance(self.maximum_pulses_per_decision, bool)
                or not isinstance(self.maximum_pulses_per_decision, int)
                or self.maximum_pulses_per_decision < 1):
            raise ValueError("maximum_pulses_per_decision must be a positive integer")
        if not 0.0 < self.motor_angle_limit <= self.pitch_limit:
            raise ValueError("motor_angle_limit must be positive and no larger than pitch_limit")
        if not isfinite(self.integral_limit) or self.integral_limit <= 0.0:
            raise ValueError("integral_limit must be finite and positive")


@dataclass(frozen=True)
class RigConfig:
    """Serial, calibration, and acquisition settings for the original rig."""

    encoder_port: str = "/dev/ttyUSB0"
    fan_port: str = "/dev/ttyUSB1"
    calibration_number: int = 37
    basis_type: str = "lc_reduced"
    weight_folder: str = "../calibration_data/weight_output/CALIBRATION_{calibration}/"
    polar_folder: str = "../calibration_data/polar_{calibration}/"
    zero_encoder_path: str = "./ZERO_ENCODER/zeroEncoder.npy"
    motor_delay_us: int = 1000
    motor_resolution: int = 1600
    motor_tolerance_steps: int = 1
    load_cell_count: int = 8
    channel: str = "A"
    gain: int = 128
    samples_per_read: int = 3
    initial_fan_duty: int = 30
    settling_time_s: float = 2.0
    filter_raw_outliers: bool = True
    median_lift: bool = True
    lift_filter_alpha: float = 1.0
    pitch_rate_filter_alpha: float = 0.3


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
