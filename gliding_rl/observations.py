"""Normalized sensor/reference observations and an episode-local history."""

from collections import deque

import numpy as np

from .config import ObservationConfig


def make_observation(lift, reference_lift, pitch, pitch_rate, *, config=None, fan_duty=None):
    """One frame; deliberately contains no motor commands or pulse counts."""
    config = config or ObservationConfig()
    values = [lift - reference_lift, reference_lift, pitch, pitch_rate]
    if config.include_fan_duty:
        if fan_duty is None:
            raise ValueError("fan_duty is required when INCLUDE_FAN_DUTY is enabled")
        values.append(fan_duty)
    values = np.asarray(values, dtype=np.float32)
    bounds = np.asarray(config.bounds, dtype=np.float32)
    # Do not clip: preserve excursions outside the nominal normalization range.
    return (values - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])


class ObservationHistory:
    """Flatten [current, previous, ..., oldest] for a feedforward policy.

    Pad the initial window by repeating the first measured frame. Every return
    is an independent float32 array, so subsequent appends cannot mutate replay.
    """

    def __init__(self, config=None):
        self.config = config or ObservationConfig()
        self._frames = deque(maxlen=self.config.history_length)

    def reset(self):
        self._frames.clear()

    def append(self, frame):
        frame = np.asarray(frame, dtype=np.float32)
        if frame.shape != (self.config.frame_dim,):
            raise ValueError(f"Expected one frame of shape ({self.config.frame_dim},)")
        if not self._frames:
            self._frames.extend(frame.copy() for _ in range(self.config.history_length))
        else:
            self._frames.appendleft(frame.copy())
        return np.concatenate(self._frames).astype(np.float32, copy=False)
