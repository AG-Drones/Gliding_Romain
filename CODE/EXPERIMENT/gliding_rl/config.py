"""Experiment settings. Edit the switches below for the first trials."""

from dataclasses import dataclass, field
from math import isfinite, radians
from typing import Optional


H = 1                          # Number of observations, including the current one
INCLUDE_FAN_DUTY = False        # Optional known disturbance input
NB_CONTROL_ACTIONS = 1         # 1: pitch; 2: pitch + fan (requires a fresh agent)
FAN_GUST_MODE = "gaussian_process"       # "profile", "random", or "gaussian_process"


@dataclass(frozen=True)
class ObservationConfig:
    history_length: int = H
    include_fan_duty: bool = INCLUDE_FAN_DUTY
    error_bounds: tuple = (-70.0, 70.0)
    reference_bounds: tuple = (0.0, 250.0)  # Lift units used by the calibration
    pitch_bounds: tuple = (radians(-15), radians(15))
    pitch_rate_bounds: tuple = (radians(-50), radians(50))
    fan_bounds: tuple = (40.0, 50.0)

    def __post_init__(self):
        if isinstance(self.history_length, bool) or not isinstance(self.history_length, int) or self.history_length < 1:
            raise ValueError("H must be a positive integer")
        for low, high in self.bounds:
            if not low < high:
                raise ValueError("Observation bounds must have positive width")

    @property
    def feature_names(self):
        names = ("lift_error", "reference_lift", "pitch", "pitch_rate")
        return names + (("fan_duty",) if self.include_fan_duty else ())

    @property
    def bounds(self):
        bounds = (self.error_bounds, self.reference_bounds, self.pitch_bounds, self.pitch_rate_bounds)
        return bounds + ((self.fan_bounds,) if self.include_fan_duty else ())

    @property
    def frame_dim(self):
        return len(self.feature_names)

    @property
    def input_dim(self):
        return self.history_length * self.frame_dim


@dataclass(frozen=True)
class ControlConfig:
    number_of_actions: int = NB_CONTROL_ACTIONS  # Number of controlled actuators
    fan_min: int = 40
    fan_max: int = 50
    fan_reference: int = 40
    fan_profile: tuple = ((0.0,0.0),) # ((0., 0.), (3., 5.), (6., 0.), (9., 10.), (12., 0.))
    fan_gust_mode: str = FAN_GUST_MODE
    random_fan_offset_bounds: tuple = (0.0, 10.0)  # PWM percentage points above reference
    random_fan_hold_s: tuple = (1.0, 3.0)           # Random time between command changes
    random_fan_seed: Optional[int] = None         # Integer for reproducible episodes
    gp_fan_mean_offset: float = 8.0               # PWM percentage points above reference
    gp_fan_std: float = 2.0                       # Marginal standard deviation in PWM points
    gp_fan_length_scale_s: float = 3.0            # RBF correlation time
    gp_fan_sample_period_s: float = 0.25           # Spacing of sampled GP knots
    gp_fan_seed: Optional[int] = None              # Integer for reproducible episodes
    pitch_soft_limit: float = radians(12)
    pitch_limit: float = radians(15)
    hard_pitch_limit: float = radians(19)
    abort_if_out_of_bounds: bool = True
    lift_bounds: tuple = (-100.0, 250.0)
    error_scale: float = 40.0
    weight_error: float = 1.0
    weight_pitch_change: float = 0 #0.05
    weight_fan_change: float = 0 #0.05
    weight_pitch_bound: float = 0.0
    weight_pitch: float = 2

    def __post_init__(self):
        if self.number_of_actions not in (1, 2):
            raise ValueError("Choose 1 (pitch) or 2 (pitch + fan) actuators")
        if self.fan_min >= self.fan_max:
            raise ValueError("Fan bounds must have positive width")
        if any(a[0] >= b[0] for a, b in zip(self.fan_profile, self.fan_profile[1:])):
            raise ValueError("Fan profile times must increase strictly")
        if self.fan_gust_mode not in ("profile", "random", "gaussian_process"):
            raise ValueError(
                'FAN_GUST_MODE must be "profile", "random", or "gaussian_process"')
        low, high = self.random_fan_offset_bounds
        if not (isfinite(low) and isfinite(high) and low <= high):
            raise ValueError("Random fan offsets must be finite and ordered")
        low, high = self.random_fan_hold_s
        if not (isfinite(low) and isfinite(high) and 0 < low <= high):
            raise ValueError("Random fan hold times must be finite, positive and ordered")
        seed = self.random_fan_seed
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
            raise ValueError("Random fan seed must be None or a nonnegative integer")
        if not isfinite(self.gp_fan_mean_offset):
            raise ValueError("GP fan mean offset must be finite")
        if not isfinite(self.gp_fan_std) or self.gp_fan_std <= 0:
            raise ValueError("GP fan standard deviation must be finite and positive")
        if not isfinite(self.gp_fan_length_scale_s) or self.gp_fan_length_scale_s <= 0:
            raise ValueError("GP fan length scale must be finite and positive")
        if not isfinite(self.gp_fan_sample_period_s) or self.gp_fan_sample_period_s <= 0:
            raise ValueError("GP fan sample period must be finite and positive")
        seed = self.gp_fan_seed
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
            raise ValueError("GP fan seed must be None or a nonnegative integer")

    @property
    def action_table(self):
        pitch = ((-1, 10), (-1, 7), (-1, 5), (0, 0), (1, 5), (1, 7), (1, 10))
        if self.number_of_actions == 1:
            return pitch
        return tuple((s, n, duty) for s, n in pitch
                     for duty in range(self.fan_min, self.fan_max, 2))


@dataclass(frozen=True)
class AgentConfig:
    train: bool = True
    load_weights: bool = False
    save_weights: bool = True
    checkpoint_path: str = "dqn_checkpoint.pt"
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 64 #64
    buffer_size: int = 1000
    learning_rate: float = 1e-3
    updates_per_episode: int = 400 #150
    start_training_after: int = 5
    epsilon: float = 0.0


@dataclass(frozen=True)
class RigConfig:
    encoder_port: str = "/dev/ttyUSB1"
    fan_port: str = "/dev/ttyUSB0"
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
class ExperimentConfig:
    observations: ObservationConfig = field(default_factory=ObservationConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    rig: RigConfig = field(default_factory=RigConfig)
    episodes: int = 60
    repetitions: int = 1
    duration_s: float = 15.0
    decision_frequency_hz: float = 8.0
    exploration_only_episodes: int = 3
    exploration_every: int = 2
    reduce_exploration_after: int = 15
    later_exploration_every: int = 10
    output_folder: str = "./data_control/dqn_2/"
    test_name: str = "RL"
    plot_results: bool = True

    def __post_init__(self):
        if min(self.episodes, self.repetitions, self.duration_s, self.decision_frequency_hz,
               self.exploration_every, self.later_exploration_every) <= 0:
            raise ValueError("Episode counts, durations and frequencies must be positive")

    @property
    def decision_period(self):
        return 1.0 / self.decision_frequency_hz
