"""Configuration for continuous pitch control with Soft Actor-Critic."""

from dataclasses import dataclass, field
from math import radians

from .config import ControlConfig, ObservationConfig, RigConfig


@dataclass(frozen=True)
class ContinuousPitchConfig(ControlConfig):
    """The SAC action is an absolute pitch target normalized to [-1, 1]."""

    number_of_actions: int = 1
    desired_pitch_limit: float = radians(12.0)
    motor_step_angle: float = radians(0.225)
    maximum_pulses_per_decision: int = 10
    # Keep zero while previous actions are excluded from the observation.
    weight_action_change: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if self.number_of_actions != 1:
            raise ValueError("SAC currently controls pitch only; fan duty is a disturbance")
        if not 0 < self.desired_pitch_limit <= self.pitch_limit:
            raise ValueError("Desired pitch limit must be positive and no larger than pitch_limit")
        if self.motor_step_angle <= 0:
            raise ValueError("Motor step angle must be positive")
        if (isinstance(self.maximum_pulses_per_decision, bool)
                or not isinstance(self.maximum_pulses_per_decision, int)
                or self.maximum_pulses_per_decision < 1):
            raise ValueError("Maximum pulses per decision must be a positive integer")


@dataclass(frozen=True)
class SACAgentConfig:
    train: bool = True
    load_weights: bool = True
    save_weights: bool = True
    checkpoint_path: str = "sac_checkpoint_gusts.pt"
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 64
    buffer_size: int = 5000
    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    alpha_learning_rate: float = 3e-4
    initial_alpha: float = 0.2
    automatic_entropy_tuning: bool = True
    target_entropy: float = -1.0
    random_start_steps: int = 64
    updates_per_episode: int = 100
    evaluation_every: int = 2

    def __post_init__(self):
        if not 0 < self.gamma <= 1:
            raise ValueError("Gamma must be in (0, 1]")
        if not 0 < self.tau <= 1:
            raise ValueError("Tau must be in (0, 1]")
        if min(self.batch_size, self.buffer_size, self.updates_per_episode,
               self.evaluation_every) < 1:
            raise ValueError("Batch, buffer, update and evaluation settings must be positive")
        if self.random_start_steps < 0 or self.initial_alpha <= 0:
            raise ValueError("Random start steps cannot be negative and alpha must be positive")


@dataclass(frozen=True)
class SACExperimentConfig:
    observations: ObservationConfig = field(default_factory=ObservationConfig)
    control: ContinuousPitchConfig = field(default_factory=ContinuousPitchConfig)
    agent: SACAgentConfig = field(default_factory=SACAgentConfig)
    rig: RigConfig = field(default_factory=RigConfig)
    episodes: int = 15
    repetitions: int = 1
    duration_s: float = 15.0
    decision_frequency_hz: float = 4.0
    output_folder: str = "./data_control/sac/testAgent/"
    test_name: str = "SAC"
    plot_results: bool = True

    def __post_init__(self):
        if min(self.episodes, self.repetitions, self.duration_s,
               self.decision_frequency_hz) <= 0:
            raise ValueError("Episode counts, duration and frequency must be positive")

    @property
    def decision_period(self):
        return 1.0 / self.decision_frequency_hz
