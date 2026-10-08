"""Runtime LQI policy and actuator/fan state bookkeeping."""

from dataclasses import dataclass

import numpy as np

from .config import LQRExperimentConfig
from .model import GRAM_FORCE_TO_NEWTON, AerodynamicTrimMap, LQRDesign


@dataclass(frozen=True)
class LQRCommand:
    signed_pulses: int
    raw_pulses: float
    trim_pitch_rad: float
    motor_angle_estimate_rad: float
    normalized_lift_error: float
    integral_error: float
    saturated: bool

    @property
    def direction(self):
        return int(np.sign(self.signed_pulses))

    @property
    def pulse_count(self):
        return abs(self.signed_pulses)


class LiftLQIController:
    """Aerodynamic trim scheduling plus fixed-gain LQI feedback."""

    def __init__(self, trim_map: AerodynamicTrimMap, design: LQRDesign,
                 config: LQRExperimentConfig, motor_step_rad: float):
        self.trim_map = trim_map
        self.design = design
        self.config = config
        self.motor_step_rad = float(motor_step_rad)
        if self.motor_step_rad <= 0.0:
            raise ValueError("motor_step_rad must be positive")
        self.reset()

    def reset(self, motor_angle_rad=0.0):
        self.motor_angle_estimate_rad = float(motor_angle_rad)
        self.integral_error = 0.0
        self.previous_trim_rad = self.design.design_trim.alpha_rad

    def command(self, measurement, reference_lift_g, effective_fan_duty_percent):
        control = self.config.control
        model = self.config.model
        trim = self.trim_map.trim(
            effective_fan_duty_percent,
            float(reference_lift_g) * GRAM_FORCE_TO_NEWTON,
            alpha_limit_rad=control.motor_angle_limit,
            preferred_alpha_rad=self.previous_trim_rad,
        )
        self.previous_trim_rad = trim.alpha_rad
        lift_error = ((float(measurement.lift) - float(reference_lift_g))
                      / model.lift_error_scale_g)
        candidate_integral = float(np.clip(
            self.integral_error + self.config.decision_period * lift_error,
            -control.integral_limit,
            control.integral_limit,
        ))

        raw_pulses = self._feedback(
            measurement, trim.alpha_rad, candidate_integral
        )
        signed_pulses = self._limit_pulses(raw_pulses, float(measurement.pitch))
        saturated = signed_pulses != int(np.rint(raw_pulses))

        # Conditional integration: retain a new integral value when it is not
        # causing saturation, or when it moves the request back toward zero.
        raw_without_update = self._feedback(
            measurement, trim.alpha_rad, self.integral_error
        )
        if not saturated or abs(raw_pulses) <= abs(raw_without_update):
            self.integral_error = candidate_integral
        else:
            raw_pulses = raw_without_update
            signed_pulses = self._limit_pulses(
                raw_pulses, float(measurement.pitch)
            )
            saturated = signed_pulses != int(np.rint(raw_pulses))

        return LQRCommand(
            signed_pulses=signed_pulses,
            raw_pulses=float(raw_pulses),
            trim_pitch_rad=trim.alpha_rad,
            motor_angle_estimate_rad=self.motor_angle_estimate_rad,
            normalized_lift_error=lift_error,
            integral_error=self.integral_error,
            saturated=saturated,
        )

    def commit(self, signed_pulses):
        """Update the known motor state only after all hardware pulses succeed."""
        self.motor_angle_estimate_rad += int(signed_pulses) * self.motor_step_rad

    def _feedback(self, measurement, trim_alpha_rad, integral_error):
        state = np.asarray([
            (float(measurement.pitch) - trim_alpha_rad)
            / self.config.model.wing_angle_scale_rad,
            float(measurement.pitch_rate)
            / self.config.model.wing_rate_scale_rad_s,
            (self.motor_angle_estimate_rad - trim_alpha_rad)
            / self.config.model.motor_angle_scale_rad,
            integral_error,
        ])
        return -float((self.design.gain @ state).item())

    def _limit_pulses(self, raw_pulses, measured_pitch_rad):
        control = self.config.control
        requested = int(np.rint(raw_pulses))
        lower_angle_count = int(np.ceil(
            (-control.motor_angle_limit - self.motor_angle_estimate_rad)
            / self.motor_step_rad - 1.0e-12
        ))
        upper_angle_count = int(np.floor(
            (control.motor_angle_limit - self.motor_angle_estimate_rad)
            / self.motor_step_rad + 1.0e-12
        ))
        lower = max(-control.maximum_pulses_per_decision, lower_angle_count)
        upper = min(control.maximum_pulses_per_decision, upper_angle_count)
        if lower > upper:
            # This can only occur if the estimate starts beyond the configured
            # motor limit. Permit motion toward the admissible region.
            return -control.maximum_pulses_per_decision if lower < 0 else control.maximum_pulses_per_decision
        limited = int(np.clip(requested, lower, upper))
        if measured_pitch_rad >= control.pitch_soft_limit and limited > 0:
            return 0
        if measured_pitch_rad <= -control.pitch_soft_limit and limited < 0:
            return 0
        return limited


class FanStateEstimator:
    """Advance the MPC fan lag model against real experiment timestamps."""

    def __init__(self, fan_model):
        self.model = fan_model
        self.reset(fan_model.parameters.minimum_duty_percent)

    def reset(self, initial_duty_percent, start_time_s=0.0):
        self.commanded_duty = float(initial_duty_percent)
        self.effective_duty = self.commanded_duty
        self.history = self.model.initial_history(self.commanded_duty)
        self.model_time_s = float(start_time_s)

    def set_command(self, commanded_duty_percent, time_s):
        self.advance_to(time_s)
        self.commanded_duty = float(commanded_duty_percent)

    def advance_to(self, time_s):
        time_s = float(time_s)
        if time_s < self.model_time_s - 1.0e-12:
            raise ValueError("Fan estimator time cannot move backwards")
        dt = self.model.simulation.model_dt_s
        steps = int(np.floor((time_s - self.model_time_s) / dt + 1.0e-10))
        for _ in range(steps):
            self.effective_duty, self.history = self.model.step(
                self.commanded_duty, self.effective_duty, self.history
            )
        self.model_time_s += steps * dt
        return float(np.asarray(self.effective_duty))
