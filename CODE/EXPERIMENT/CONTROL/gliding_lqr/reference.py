"""Default lift reference retained from the original MPC experiment."""

import numpy as np


def default_lift_reference(time_s):
    """Return 30 g, then 70 g, then the original 30 +/- 30 g sinusoid."""
    time_s = np.asarray(time_s, dtype=float)
    return np.where(
        time_s < 25.0,
        30.0,
        np.where(
            time_s < 50.0,
            70.0,
            30.0 + 30.0 * np.sin(2.0 * np.pi * 0.3 * (time_s - 50.0)),
        ),
    )
