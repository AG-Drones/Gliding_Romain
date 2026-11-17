"""Lift PI, mechanical LQR pulse command, and the identified wing model.

Lift is in gram-force, angles in radians, and time in seconds.
"""
import numpy as np


class LiftPI:
    def __init__(self, kp_deg, ki_deg_per_s):
        self.kp = np.deg2rad(kp_deg)
        self.ki = np.deg2rad(ki_deg_per_s)
        self.reset()

    def reset(self):
        self.integral = 0.

    def command(self, lift_g, reference_g, dt, angle_limit, nominal_pitch):
        # Nominal pitch supplies the required lift; feedback corrects the mismatch.
        error = (reference_g - lift_g) / 40.
        candidate = np.clip(self.integral + dt * error, -2., 2.)
        proportional = nominal_pitch + self.kp * error
        raw = proportional + self.ki * candidate
        limited = np.clip(raw, -angle_limit, angle_limit)
        # Freeze integration when it pushes further beyond the angle limit.
        if (raw - limited) * self.ki * (candidate - self.integral) <= 0.:
            self.integral = candidate
        return np.clip(proportional + self.ki * self.integral, -angle_limit, angle_limit)


def wing_model(dt, motor_step, zeta=0.029, omega=109.44, b1=-5.12):
    """x_next = A @ x + B * pulses, x = [wing angle, rate, motor angle]."""
    a0, a1 = omega**2, 2. * zeta * omega
    pulse_to_rate = (b1 + a0 * dt) * motor_step
    A = np.array([[1. - a0 * dt**2, dt * (1. - a1 * dt), a0 * dt**2],
                  [-a0 * dt, 1. - a1 * dt, a0 * dt],
                  [0., 0., 1.]])
    B = np.array([[dt * pulse_to_rate], [pulse_to_rate], [motor_step]])
    return A, B


def pulse_command(state, target, gain, motor_step, angle_limit, max_pulses):
    raw = -float(gain @ (state - [target, 0., target]))
    lower = max(-max_pulses, int(np.ceil((-angle_limit - state[2]) / motor_step - 1e-10)))
    upper = min(max_pulses, int(np.floor((angle_limit - state[2]) / motor_step + 1e-10)))
    pulses = int(np.clip(np.rint(raw), lower, upper))
    if abs(state[0]) >= angle_limit and pulses * state[0] > 0.:
        pulses = 0
    return pulses
