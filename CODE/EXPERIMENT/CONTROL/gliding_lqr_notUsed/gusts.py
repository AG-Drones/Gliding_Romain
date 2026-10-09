"""Prescribed and random fan disturbances used by LQR runs."""

import numpy as np


def make_episode_fan_profile(config, duration_s, episode_index=0):
    """Return ``(start time, PWM offset)`` pairs for one episode."""
    if config.fan_gust_mode == "profile":
        return tuple(config.fan_profile)
    if not np.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("Random gust duration must be finite and positive")
    if (
        isinstance(episode_index, bool)
        or not isinstance(episode_index, int)
        or episode_index < 0
    ):
        raise ValueError("Episode index must be a nonnegative integer")
    seed = (
        None
        if config.random_fan_seed is None
        else np.random.SeedSequence([config.random_fan_seed, episode_index])
    )
    rng = np.random.default_rng(seed)
    profile = [(0.0, 0.0)]
    start = float(rng.uniform(*config.random_fan_hold_s))
    while start < duration_s:
        profile.append((
            start, float(rng.uniform(*config.random_fan_offset_bounds))
        ))
        start += float(rng.uniform(*config.random_fan_hold_s))
    return tuple(profile)


def prescribed_fan_duty(episode_time_s, config, profile):
    """Evaluate a prepared schedule using the configured rounding and bounds."""
    offset = 0.0
    for start_time, disturbance in profile:
        if episode_time_s < start_time:
            break
        offset = disturbance
    return int(np.clip(
        np.rint(config.fan_reference + offset), config.fan_min, config.fan_max
    ))
