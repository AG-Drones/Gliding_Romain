"""Generate fan forcing once per episode, independently of policy randomness."""

import numpy as np


def make_episode_fan_profile(config, duration_s, episode_index=0):
    """Return (start time, PWM offset) pairs for one episode.

    Random mode holds the reference initially, then samples independent uniform
    offsets and hold times. The caller shares this immutable profile between
    repetitions. A fixed seed plus episode index reproduces the same episode,
    even when earlier runs stopped early or used different exploration actions.
    """
    if config.number_of_actions == 2:
        return ()  # The policy controls fan duty in joint-control mode.
    if config.fan_gust_mode == "profile":
        return tuple(config.fan_profile)
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Random gust duration must be finite and positive")
    if isinstance(episode_index, bool) or not isinstance(episode_index, int) or episode_index < 0:
        raise ValueError("Episode index must be a nonnegative integer")
    seed = (None if config.random_fan_seed is None
            else np.random.SeedSequence([config.random_fan_seed, episode_index]))
    rng = np.random.default_rng(seed)  # Does not consume the policy's RNG stream.
    profile = [(0.0, 0.0)]
    start = float(rng.uniform(*config.random_fan_hold_s))
    while start < duration_s:
        offset = float(rng.uniform(*config.random_fan_offset_bounds))
        profile.append((start, offset))
        start += float(rng.uniform(*config.random_fan_hold_s))
    return tuple(profile)
