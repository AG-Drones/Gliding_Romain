"""Lift PI policy whose action is a target wing angle in radians.

Lift measurements and references use gram-force. The two search parameters
are kp_deg and ki_deg_per_s, acting on lift error normalized by lift_scale_g.
Increasing pitch must increase lift in the selected operating range.

The motor controller tracks the returned angle. Fan duty is prescribed by
the experiment. This module only computes the pitch target.
"""

from math import isfinite, radians


class LiftPI:
    def __init__(self, kp_deg, ki_deg_per_s, *,
                 lift_scale_g=40.0, angle_limit_deg=12.0,
                 integral_limit_s=2.0):
        """Gains use degrees per normalized error and per error-second."""
        values = (kp_deg, ki_deg_per_s, lift_scale_g,
                  angle_limit_deg, integral_limit_s)
        if not all(isfinite(value) for value in values):
            raise ValueError("Policy gains and limits must be finite")
        if kp_deg < 0.0 or ki_deg_per_s < 0.0:
            raise ValueError("Policy gains must be nonnegative")
        if min(lift_scale_g, angle_limit_deg, integral_limit_s) <= 0.0:
            raise ValueError("Lift scale and limits must be positive")
        self.kp_rad = radians(kp_deg)
        self.ki_rad_per_s = radians(ki_deg_per_s)
        self.lift_scale_g = float(lift_scale_g)
        self.angle_limit_rad = radians(angle_limit_deg)
        self.integral_limit_s = float(integral_limit_s)
        self.reset()

    def reset(self, initial_pitch_rad=0.0):
        """Start an episode with the settled wing angle as the pitch bias."""
        if (not isfinite(initial_pitch_rad)
                or abs(initial_pitch_rad) > self.angle_limit_rad):
            raise ValueError("Initial pitch must be finite and inside the angle limit")
        self.initial_pitch_rad = float(initial_pitch_rad)
        self.integral_error_s = 0.0

    def command(self, measured_lift_g, reference_lift_g, dt_s):
        """Return the target pitch. dt_s is elapsed time since the last update.

        Call once per new force measurement, using the same force filtering
        in the experiment and twin. Hold the target between measurements.
        Anti-windup accounts for the target angle limit. A motor controller
        with tighter motion limits may require additional anti-windup feedback.
        """
        if not all(isfinite(value) for value in
                   (measured_lift_g, reference_lift_g, dt_s)):
            raise ValueError("Lift values and elapsed time must be finite")
        if dt_s <= 0.0:
            raise ValueError("Elapsed time must be positive")

        error = (reference_lift_g - measured_lift_g) / self.lift_scale_g
        candidate_integral = max(-self.integral_limit_s, min(
            self.integral_error_s + dt_s * error, self.integral_limit_s))
        proportional_pitch = self.initial_pitch_rad + self.kp_rad * error
        raw_pitch = proportional_pitch + self.ki_rad_per_s * candidate_integral
        limited_pitch = max(-self.angle_limit_rad, min(raw_pitch, self.angle_limit_rad))

        # Reject integration only when it pushes further beyond an angle limit.
        integral_change_rad = self.ki_rad_per_s * (
            candidate_integral - self.integral_error_s)
        if (raw_pitch - limited_pitch) * integral_change_rad <= 0.0:
            self.integral_error_s = candidate_integral

        target_pitch = proportional_pitch + self.ki_rad_per_s * self.integral_error_s
        return max(-self.angle_limit_rad, min(target_pitch, self.angle_limit_rad))
