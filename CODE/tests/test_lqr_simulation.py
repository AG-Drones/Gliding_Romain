"""Checks for the hardware-free nonlinear LQI simulation."""

from dataclasses import replace
from math import radians
import unittest

import numpy as np

from gliding_lqr.config import LQRExperimentConfig
from gliding_lqr.controller import LiftLQIController
from gliding_lqr.gusts import prescribed_fan_duty
from gliding_lqr.model import AerodynamicTrimMap, design_lqi
from gliding_lqr.simulation import run_simulation


class FakeAerodynamics:
    def __init__(self):
        self.duty_grid = np.asarray([30.0, 40.0, 50.0])
        self.alpha_grid_rad = np.asarray([-0.2, 0.0, 0.2])
        self.lift_table_n = np.asarray([
            0.2 + 0.01 * (duty - 40.0) + 3.0 * self.alpha_grid_rad
            for duty in self.duty_grid
        ])

    def forces(self, duty, alpha):
        duty_fraction = (float(duty) - 30.0) / 10.0
        low_index = int(np.clip(np.floor(duty_fraction), 0, 1))
        high_index = low_index + 1
        fraction = float(np.clip(duty_fraction - low_index, 0.0, 1.0))
        curve = ((1.0 - fraction) * self.lift_table_n[low_index]
                 + fraction * self.lift_table_n[high_index])
        return float(np.interp(alpha, self.alpha_grid_rad, curve)), 0.0


class FakeWing:
    class Parameters:
        motor_step_rad = radians(0.225)
        zeta = 0.029
        natural_frequency_rad_s = 109.44
        numerator_rate = -5.12

        @property
        def a0(self):
            return self.natural_frequency_rad_s**2

        @property
        def a1(self):
            return 2.0 * self.zeta * self.natural_frequency_rad_s

        @property
        def b0(self):
            return self.natural_frequency_rad_s**2

        @property
        def b1(self):
            return self.numerator_rate

    class Simulation:
        model_dt_s = 0.005

    def __init__(self):
        self.parameters = self.Parameters()
        self.simulation = self.Simulation()

    def step(self, state, pulse):
        angle, rate, motor = np.asarray(state, dtype=float)
        dt = self.simulation.model_dt_s
        motor_next = motor + pulse * self.parameters.motor_step_rad
        motor_rate = (motor_next - motor) / dt
        acceleration = (
            -self.parameters.a1 * rate
            - self.parameters.a0 * angle
            + self.parameters.b1 * motor_rate
            + self.parameters.b0 * motor_next
        )
        rate_next = rate + acceleration * dt
        angle_next = angle + rate_next * dt
        return np.asarray([angle_next, rate_next, motor_next])


class FakeFan:
    class Simulation:
        model_dt_s = 0.005

    def __init__(self):
        self.simulation = self.Simulation()

    def initial_history(self, duty):
        return np.asarray([duty, duty], dtype=float)

    def step(self, command, effective, history):
        history = np.asarray([history[-1], command], dtype=float)
        effective += self.simulation.model_dt_s * (command - effective) / 0.2
        return effective, history


def make_simulation(duration_s=1.0, fan_profile=None):
    base = LQRExperimentConfig(plot_results=False)
    fan_profile = fan_profile or ((0.0, 0.0), (0.5, 5.0))
    control = replace(base.control, fan_profile=fan_profile)
    config = replace(base, duration_s=duration_s, control=control)
    aerodynamics = FakeAerodynamics()
    wing = FakeWing()
    trim_map = AerodynamicTrimMap(aerodynamics)
    design = design_lqi(wing, trim_map, config)
    controller = LiftLQIController(
        trim_map, design, config, wing.parameters.motor_step_rad
    )
    return controller, wing, FakeFan(), aerodynamics, config


class LQRSimulationTests(unittest.TestCase):
    def test_fan_schedule_is_bounded_and_rounded(self):
        *_, config = make_simulation()
        profile = ((0.0, 0.4), (0.5, 20.0))
        self.assertEqual(prescribed_fan_duty(0.0, config.control, profile), 40)
        self.assertEqual(prescribed_fan_duty(0.5, config.control, profile), 50)

    def test_nonlinear_lqi_simulation_runs_without_hardware(self):
        controller, wing, fan, aerodynamics, config = make_simulation()
        result = run_simulation(
            controller, wing, fan, aerodynamics, lambda _time_s: 30.0, config
        )

        expected_steps = round(config.duration_s / config.model.model_dt_s)
        expected_decisions = round(
            config.duration_s * config.decision_frequency_hz
        )
        self.assertEqual(result.outcome, "duration_complete")
        self.assertEqual(len(result.time_s), expected_steps)
        self.assertEqual(len(result.control_times_s), expected_decisions)
        self.assertTrue(np.all(np.isfinite(result.lift_g)))
        self.assertLessEqual(
            np.max(np.abs(result.signed_pulses)),
            config.control.maximum_pulses_per_decision,
        )
        self.assertGreater(
            result.effective_fan_percent[-1], result.effective_fan_percent[99]
        )

    def test_lqi_reduces_initial_trim_error(self):
        controller, wing, fan, aerodynamics, config = make_simulation(
            duration_s=2.0, fan_profile=((0.0, 0.0),)
        )
        result = run_simulation(
            controller, wing, fan, aerodynamics, lambda _time_s: 30.0, config
        )

        initial_error = abs(result.lift_g[0] - 30.0)
        final_error = abs(np.mean(result.lift_g[-50:]) - 30.0)
        self.assertLess(final_error, initial_error)


if __name__ == "__main__":
    unittest.main()
