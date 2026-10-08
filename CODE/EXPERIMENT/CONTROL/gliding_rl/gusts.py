"""Generate and evaluate fan forcing independently of policy randomness."""

import numpy as np


def _episode_rng(seed, episode_index):
    episode_seed = (None if seed is None
                    else np.random.SeedSequence([seed, episode_index]))
    return np.random.default_rng(episode_seed)


def _gaussian_process_profile(config, duration_s, episode_index):
    """Sample a smooth RBF-kernel GP conditioned to start at zero offset."""
    interval_count = int(np.ceil(duration_s / config.gp_fan_sample_period_s))
    if interval_count > 2000:
        raise ValueError(
            "GP fan profile has more than 2000 intervals; increase its sample period")
    times = np.linspace(0.0, duration_s, interval_count + 1)
    length_scale = config.gp_fan_length_scale_s
    variance = config.gp_fan_std ** 2

    # For g(t) ~ GP(mean, RBF), condition on g(0) = 0 so every episode starts
    # at fan_reference without a discontinuous initial gust.
    correlation_with_start = np.exp(-0.5 * (times / length_scale) ** 2)
    conditional_mean = config.gp_fan_mean_offset * (
        1.0 - correlation_with_start)
    scaled_distance = (times[:, None] - times[None, :]) / length_scale
    covariance = variance * np.exp(-0.5 * scaled_distance ** 2)
    covariance -= variance * np.outer(
        correlation_with_start, correlation_with_start)

    offsets = np.zeros_like(times)
    if interval_count:
        positive_time_covariance = covariance[1:, 1:]
        positive_time_covariance = 0.5 * (
            positive_time_covariance + positive_time_covariance.T)
        jitter = max(variance * 1e-10, 1e-12)
        cholesky = np.linalg.cholesky(
            positive_time_covariance
            + jitter * np.eye(positive_time_covariance.shape[0]))
        rng = _episode_rng(config.gp_fan_seed, episode_index)
        offsets[1:] = (
            conditional_mean[1:]
            + cholesky @ rng.standard_normal(interval_count))
    return tuple((float(time_s), float(offset))
                 for time_s, offset in zip(times, offsets))


def make_episode_fan_profile(config, duration_s, episode_index=0):
    """Return (start time, PWM offset) pairs for one episode.

    Random mode holds the reference initially, then samples independent uniform
    offsets and hold times. Gaussian-process mode uses a squared-exponential
    kernel and is linearly interpolated when evaluated. The caller shares this
    immutable profile between repetitions. A fixed seed plus episode index
    reproduces the same episode, even when earlier runs stopped early or used
    different exploration actions.
    """
    if config.number_of_actions == 2:
        return ()  # The policy controls fan duty in joint-control mode.
    if config.fan_gust_mode == "profile":
        return tuple(config.fan_profile)
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Gust duration must be finite and positive")
    if isinstance(episode_index, bool) or not isinstance(episode_index, int) or episode_index < 0:
        raise ValueError("Episode index must be a nonnegative integer")
    if config.fan_gust_mode == "gaussian_process":
        return _gaussian_process_profile(config, duration_s, episode_index)

    rng = _episode_rng(config.random_fan_seed, episode_index)
    profile = [(0.0, 0.0)]
    start = float(rng.uniform(*config.random_fan_hold_s))
    while start < duration_s:
        offset = float(rng.uniform(*config.random_fan_offset_bounds))
        profile.append((start, offset))
        start += float(rng.uniform(*config.random_fan_hold_s))
    return tuple(profile)


def prescribed_fan_duty(episode_time, config, profile=None):
    """Evaluate a prepared gust profile and apply physical fan limits."""
    profile = config.fan_profile if profile is None else profile
    if not profile:
        offset = 0.0
    elif config.fan_gust_mode == "gaussian_process":
        times, offsets = zip(*profile)
        offset = float(np.interp(
            episode_time, np.asarray(times), np.asarray(offsets)))
    else:
        offset = 0.0
        for start, disturbance in profile:
            if episode_time < start:
                break
            offset = disturbance
    return int(np.clip(
        np.rint(config.fan_reference + offset),
        config.fan_min,
        config.fan_max,
    ))
