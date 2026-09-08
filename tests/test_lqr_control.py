"""Hardware-free checks for the lift-tracking LQR package."""

from dataclasses import replace
from math import radians
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from gliding_lqr.config import LQRExperimentConfig
from gliding_lqr.controller import LiftLQIController, LQRCommand
from gliding_lqr.factory import resolve_rig_config
from gliding_lqr.hardware import Measurement
from gliding_lqr.model import (
    GRAM_FORCE_TO_NEWTON,
    AerodynamicTrimMap,
    design_lqi,
)
from gliding_lqr.runner import run_episode


class FakeAerodynamics:
    def __init__(self):
        self.duty_grid = np.asarray([30.0, 40.0, 50.0])
        self.alpha_grid_rad = np.asarray([-0.2, 0.0, 0.2])
        # Higher fan duty produces more lift, and lift has a positive pitch slope.
        self.lift_table_n = np.asarray([
            0.2 + 0.01 * (duty - 40.0) + 3.0 * self.alpha_grid_rad
            for duty in self.duty_grid
        ])


class FakeWing:
    class Parameters:
        zeta = 0.029
        natural_frequency_rad_s = 109.44
        numerator_rate = -5.12
        motor_step_rad = radians(0.225)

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

    def step(self, state, motor_pulse):
        theta_w, theta_w_dot, theta_m = np.asarray(state, dtype=float)
        dt = self.simulation.model_dt_s
        p = self.parameters
        theta_m_next = theta_m + motor_pulse * p.motor_step_rad
        theta_m_dot = (theta_m_next - theta_m) / dt
        acceleration = (
            -p.a1 * theta_w_dot - p.a0 * theta_w
            + p.b1 * theta_m_dot + p.b0 * theta_m_next
        )
        rate_next = theta_w_dot + acceleration * dt
        angle_next = theta_w + rate_next * dt
        return np.asarray([angle_next, rate_next, theta_m_next])


def make_controller():
    config = LQRExperimentConfig(plot_results=False)
    trim_map = AerodynamicTrimMap(FakeAerodynamics())
    wing = FakeWing()
    design = design_lqi(wing, trim_map, config)
    controller = LiftLQIController(
        trim_map, design, config, wing.parameters.motor_step_rad
    )
    return controller, config


class LQRDesignTests(unittest.TestCase):
    def test_trim_moves_down_when_fan_duty_increases(self):
        trim_map = AerodynamicTrimMap(FakeAerodynamics())
        target = 30.0 * GRAM_FORCE_TO_NEWTON
        low = trim_map.trim(40.0, target, alpha_limit_rad=radians(12))
        high = trim_map.trim(50.0, target, alpha_limit_rad=radians(12))
        self.assertGreater(low.alpha_rad, high.alpha_rad)
        self.assertGreater(low.lift_slope_n_rad, 0.0)

    def test_lqi_is_controllable_and_stable(self):
        controller, _ = make_controller()
        self.assertEqual(controller.design.controllability_rank, 4)
        self.assertLess(
            np.max(np.abs(controller.design.closed_loop_eigenvalues)), 1.0
        )
        self.assertEqual(controller.design.gain.shape, (1, 4))

    def test_gust_commands_pitch_down(self):
        controller, _ = make_controller()
        trim = controller.design.design_trim.alpha_rad
        controller.reset(motor_angle_rad=trim)
        measured = Measurement(
            lift=40.0,
            pitch=trim,
            pitch_rate=0.0,
            timestamp=0.0,
        )
        command = controller.command(measured, 30.0, 50.0)
        self.assertLess(command.signed_pulses, 0)
        controller.commit(command.signed_pulses)
        self.assertLess(controller.motor_angle_estimate_rad, trim)

    def test_pulses_respect_rate_and_motor_angle_limits(self):
        controller, config = make_controller()
        step = controller.motor_step_rad
        controller.reset(motor_angle_rad=config.control.motor_angle_limit - 0.4 * step)
        measured = Measurement(
            lift=30.0,
            pitch=0.0,
            pitch_rate=-100.0,
            timestamp=0.0,
        )
        command = controller.command(measured, 30.0, 40.0)
        self.assertLessEqual(
            abs(command.signed_pulses),
            config.control.maximum_pulses_per_decision,
        )
        controller.commit(command.signed_pulses)
        self.assertLessEqual(
            controller.motor_angle_estimate_rad,
            config.control.motor_angle_limit + 1.0e-12,
        )


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeRig:
    def __init__(self, clock):
        self.clock = clock
        self.pitch = 0.0
        self.current_fan_duty = 40
        self.pulses = []

    def prepare_episode(self, fan_duty):
        self.pitch = 0.0
        self.current_fan_duty = fan_duty

    def set_fan(self, fan_duty):
        self.current_fan_duty = fan_duty

    def read_pitch(self):
        return self.pitch

    def measure(self):
        self.clock.sleep(0.01)
        return Measurement(30.0, self.pitch, 0.0, self.clock.perf_counter())

    def move_pitch(self, direction, pulse_count):
        self.pulses.append(direction * pulse_count)
        self.pitch += direction * pulse_count * radians(0.225)


class FakeController:
    def reset(self, motor_angle_rad=0.0):
        self.motor_angle_estimate_rad = motor_angle_rad

    def command(self, measured, reference, fan_duty):
        return LQRCommand(0, 0.0, 0.0, self.motor_angle_estimate_rad,
                          0.0, 0.0, False)

    def commit(self, signed_pulses):
        pass


class FakeFanEstimator:
    def reset(self, initial_duty, start_time_s=0.0):
        self.duty = float(initial_duty)

    def set_command(self, command, elapsed):
        self.duty = float(command)

    def advance_to(self, elapsed):
        return self.duty


class LQRRunnerTests(unittest.TestCase):
    def test_rig_paths_are_rooted_and_polar_keeps_separator(self):
        config = LQRExperimentConfig(plot_results=False)
        rig = resolve_rig_config(config.rig, ".")
        self.assertTrue(rig.polar_folder.endswith(("/", "\\")))
        self.assertIn("calibration_data", rig.weight_folder)
        self.assertIn("gliding_rl", rig.zero_encoder_path)

    def test_original_flat_repository_paths_are_detected(self):
        config = LQRExperimentConfig(plot_results=False)
        root = Path("original_testbench_layout")

        def is_original_directory(path):
            text = str(path)
            return (
                "Post processing" in text and "CALIBRATION_37" in text
            ) or ("DIOGENIS" in text and "polar_37" in text)

        def is_original_zero(path):
            return "ZERO_ENCODER" in str(path) and "gliding_rl" not in str(path)

        with patch.object(Path, "is_dir", is_original_directory), patch.object(
            Path, "exists", is_original_zero
        ):
            rig = resolve_rig_config(config.rig, root)

        self.assertIn("Post processing", rig.weight_folder)
        self.assertIn("DIOGENIS", rig.polar_folder)
        self.assertIn("ZERO_ENCODER", rig.zero_encoder_path)
        self.assertNotIn("gliding_rl", rig.zero_encoder_path)

    def test_short_episode_closes_without_hardware(self):
        _, base = make_controller()
        config = replace(base, duration_s=0.5)
        clock = FakeClock()
        log = run_episode(
            FakeRig(clock), FakeController(), FakeFanEstimator(),
            lambda _time_s: 30.0, config, clock=clock,
        )
        self.assertFalse(log.aborted)
        self.assertEqual(log.stop_reason, "duration_complete")
        self.assertEqual(len(log.control_times), 2)
        self.assertEqual(len(log.measurement_times), 3)


if __name__ == "__main__":
    unittest.main()
