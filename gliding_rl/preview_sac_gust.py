"""Preview one Gaussian-process fan gust episode without initializing hardware."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gliding_rl.gusts import make_episode_fan_profile, prescribed_fan_duty
from gliding_rl.sac_config import SACExperimentConfig


EPISODE_INDEX = 0
GP_SEED = None  # Use an integer for a reproducible preview.
PLOT_SAMPLE_PERIOD_S = 0.02


def main():
    # Force GP mode locally, without changing the settings used by SAC_gliding.
    config = SACExperimentConfig()
    control = replace(
        config.control,
        fan_gust_mode="gaussian_process",
        gp_fan_seed=GP_SEED,
    )
    agent_config = replace(
        config.agent,
        train=False,
        load_weights=False,
        save_weights=False,
    )

    # Importing and constructing SACAgent initializes only PyTorch networks.
    # No Rig, serial port, motor, fan-array, or load-cell object is created.
    from gliding_rl.sac_agent import SACAgent
    agent = SACAgent(config.observations, control, agent_config)

    profile = make_episode_fan_profile(
        control, config.duration_s, EPISODE_INDEX)
    knot_times = np.asarray([time_s for time_s, _ in profile])
    knot_offsets = np.asarray([offset for _, offset in profile])
    sample_count = int(np.ceil(
        config.duration_s / PLOT_SAMPLE_PERIOD_S)) + 1
    times = np.linspace(0.0, config.duration_s, sample_count)
    interpolated_offsets = np.interp(times, knot_times, knot_offsets)
    duties = np.asarray([
        prescribed_fan_duty(time_s, control, profile) for time_s in times
    ])

    print(f"SAC agent initialized on {agent.device}; no checkpoint loaded.")
    print(
        f"Observation dimension: {agent.observation_dim}; "
        f"action dimension: {control.number_of_actions}"
    )
    print(
        f"GP episode {EPISODE_INDEX}: duration={config.duration_s:g} s, "
        f"seed={control.gp_fan_seed}, "
        f"length scale={control.gp_fan_length_scale_s:g} s, "
        f"knots={len(profile)}"
    )
    print(
        f"Raw offset range: {interpolated_offsets.min():.3f} to "
        f"{interpolated_offsets.max():.3f} PWM points"
    )
    print(f"Commanded duty range: {duties.min()} to {duties.max()} %")

    import matplotlib.pyplot as plt

    figure, (offset_axis, duty_axis) = plt.subplots(
        2, 1, sharex=True, figsize=(9, 6))
    offset_axis.plot(times, interpolated_offsets, label="Interpolated GP")
    offset_axis.plot(knot_times, knot_offsets, ".", label="GP knots")
    offset_axis.set_ylabel("Fan offset [PWM points]")
    offset_axis.grid(True, alpha=0.3)
    offset_axis.legend()

    duty_axis.step(times, duties, where="post", label="Integer fan command")
    duty_axis.axhline(
        control.fan_reference, linestyle="--", label="Fan reference")
    duty_axis.set_xlabel("Episode time [s]")
    duty_axis.set_ylabel("Fan duty [%]")
    duty_axis.set_ylim(control.fan_min - 0.5, control.fan_max + 0.5)
    duty_axis.grid(True, alpha=0.3)
    duty_axis.legend()

    figure.suptitle("One hardware-free Gaussian-process gust episode")
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
