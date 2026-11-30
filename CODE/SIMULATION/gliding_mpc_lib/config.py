"""Configuration values kept separate from the models and control loop."""

from dataclasses import dataclass
from math import radians


@dataclass(frozen=True)
class SimulationParameters:
    final_time_s: float = 15.0
    model_dt_s: float = 0.005
    control_interval_s: float = 0.2 # how often the MPC solves again
    horizon_s: float = 1.9

    def __post_init__(self):
        if self.model_dt_s <= 0.0:
            raise ValueError("model_dt_s must be positive")
        if self.control_interval_s < self.model_dt_s:
            raise ValueError("control_interval_s must be at least one model step")
        if self.horizon_s < self.control_interval_s:
            raise ValueError("horizon_s must contain at least one control interval")
        if not _is_integer_ratio(self.control_interval_s, self.model_dt_s):
            raise ValueError("control_interval_s must be an integer multiple of model_dt_s")
        if not _is_integer_ratio(self.horizon_s, self.model_dt_s):
            raise ValueError("horizon_s must be an integer multiple of model_dt_s")

    @property
    def control_stride(self) -> int:
        return int(round(self.control_interval_s / self.model_dt_s))

    @property
    def horizon_steps(self) -> int:
        return int(round(self.horizon_s / self.model_dt_s))

    @property
    def horizon_actions(self) -> int:
        quotient, remainder = divmod(self.horizon_steps, self.control_stride)
        return quotient + int(remainder > 0)


@dataclass(frozen=True)
class DroneParameters:
    """Parameters of the virtual 2-D point-mass glider."""

    mass_kg: float = 0.030
    gravity_m_s2: float = 9.80665
    minimum_airspeed_m_s: float = 5.0
    maximum_airspeed_m_s: float = 15.0


@dataclass(frozen=True)
class WingParameters:
    """Identified dynamics retained from the lift-tracking script."""

    zeta: float = 0.029
    natural_frequency_rad_s: float = 109.44
    numerator_rate: float = -5.12
    motor_step_rad: float = radians(0.225)
    maximum_alpha_rad: float = radians(15.0)

    @property
    def a0(self) -> float:
        return self.natural_frequency_rad_s**2

    @property
    def a1(self) -> float:
        return 2.0 * self.zeta * self.natural_frequency_rad_s

    @property
    def b0(self) -> float:
        return self.natural_frequency_rad_s**2

    @property
    def b1(self) -> float:
        return self.numerator_rate


@dataclass(frozen=True)
class FanParameters:
    """Fan calibration and first-order facility dynamics."""

    minimum_duty_percent: float = 30.0
    maximum_duty_percent: float = 50.0
    minimum_speed_m_s: float = 5.0
    maximum_speed_m_s: float = 15.0
    time_constant_s: float = 2.6
    dead_time_s: float = 0.0


@dataclass(frozen=True)
class MPCWeights:
    stage_position: float = 1.0
    stage_velocity: float = 0.05
    terminal_position: float = 25.0
    terminal_velocity: float = 1.0
    alpha: float = 0.05
    alpha_limit: float = 50.0
    airspeed_limit: float = 25.0
    below_ground: float = 100.0
    action_smoothness: float = 0.01
    position_scale_m: float = 10.0
    velocity_scale_m_s: float = 5.0


@dataclass(frozen=True)
class MPCParameters:
    minimum_pulse_count: float = -20.0
    maximum_pulse_count: float = 20.0
    maximum_iterations: int = 20
    tolerance: float = 1.0e-2


@dataclass(frozen=True)
class TargetState:
    x_m: float
    height_m: float = 0.0
    horizontal_speed_m_s: float = 7.0
    vertical_speed_m_s: float = -0.5

    def as_tuple(self):
        return (
            self.x_m,
            self.height_m,
            self.horizontal_speed_m_s,
            self.vertical_speed_m_s,
        )


def _is_integer_ratio(numerator: float, denominator: float) -> bool:
    ratio = numerator / denominator
    return abs(ratio - round(ratio)) < 1.0e-10
