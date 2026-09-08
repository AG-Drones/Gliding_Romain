"""Hardware-free validation of SAC pitch conversion and experiment wiring."""

from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gliding_rl.SAC_gliding import (
    continuous_pitch_command,
    is_evaluation_episode,
    run_episode,
    run_experiment,
    sac_reward_costs,
)
from gliding_rl.hardware import Measurement
from gliding_rl.sac_config import (
    ContinuousPitchConfig,
    SACAgentConfig,
    SACExperimentConfig,
)
from gliding_rl.sac_replay import SACReplayBuffer
from gliding_rl.sac_results import SACResults


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeRig:
    def __init__(self, clock, motor_step_angle):
        self.clock = clock
        self.motor_step_angle = motor_step_angle
        self.all_pulse_calls = []

    def prepare_episode(self, fan_duty):
        self.pitch = 0.0
        self.current_fan_duty = fan_duty

    def set_fan(self, fan_duty):
        self.current_fan_duty = fan_duty

    def measure(self):
        self.clock.sleep(0.01)
        return Measurement(50.0, self.pitch, 0.0, self.clock.perf_counter())

    def read_pitch(self):
        return self.pitch

    def move_pitch(self, direction, pulse_count):
        # Record each sequential call that the real adapter would make.
        for _ in range(pulse_count):
            self.all_pulse_calls.append(direction)
            self.pitch += direction * self.motor_step_angle


class FakeSACAgent:
    def __init__(self, action=0.01875):
        self.action = action
        self.environment_steps = 0
        self.seen = []
        self.q_values = []
        self.target_values = []
        self.losses = []
        self.actor_losses = []
        self.alpha_losses = []
        self.alpha_values = []

    def act(self, observation, deterministic=False):
        self.seen.append((observation.copy(), deterministic))
        return self.action

    def train_step(self, replay):
        self.losses.append(float(replay.size))

    def snapshot(self):
        return {"fake_sac": True}

    def save(self, path):
        pass


def short_config(**agent_changes):
    agent = replace(
        SACAgentConfig(), train=False, save_weights=False,
        random_start_steps=0, updates_per_episode=1,
        **agent_changes,
    )
    return SACExperimentConfig(
        agent=agent, duration_s=0.5, episodes=1,
        repetitions=1, plot_results=False,
    )


class PitchConversionTests(unittest.TestCase):
    def test_action_is_absolute_pitch_target(self):
        config = ContinuousPitchConfig()
        desired, signed, direction, count, remainder = continuous_pitch_command(
            1.0, 0.0, 0.0, config)
        self.assertAlmostEqual(np.rad2deg(desired), 12.0)
        self.assertEqual((signed, direction, count, remainder), (10, 1, 10, 0.0))
        desired, signed, direction, count, remainder = continuous_pitch_command(
            -1.0, 0.0, 0.0, config)
        self.assertAlmostEqual(np.rad2deg(desired), -12.0)
        self.assertEqual((signed, direction, count, remainder), (-10, -1, 10, 0.0))

    def test_fractional_pulses_are_retained_without_saturation_backlog(self):
        config = ContinuousPitchConfig()
        half_step_action = 0.5 * config.motor_step_angle / config.desired_pitch_limit
        result = continuous_pitch_command(half_step_action, 0.0, 0.0, config)
        self.assertEqual(result[1:4], (0, 0, 0))
        self.assertAlmostEqual(result[4], 0.5)
        result = continuous_pitch_command(half_step_action, 0.0, result[4], config)
        self.assertEqual(result[1:4], (1, 1, 1))
        self.assertAlmostEqual(result[4], 0.0)
        # Saturation discards excess instead of queuing pulses into later decisions.
        result = continuous_pitch_command(1.0, -config.pitch_limit, 0.4, config)
        self.assertEqual(result[1], config.maximum_pulses_per_decision)
        self.assertEqual(result[4], 0.0)

    def test_action_clipping_and_invalid_action(self):
        config = ContinuousPitchConfig()
        high = continuous_pitch_command(5.0, 0.0, 0.0, config)
        expected = continuous_pitch_command(1.0, 0.0, 0.0, config)
        self.assertEqual(high, expected)
        for invalid in (np.nan, [0, 1]):
            with self.assertRaises(ValueError):
                continuous_pitch_command(invalid, 0.0, 0.0, config)

    def test_reward_uses_continuous_action_change(self):
        config = ContinuousPitchConfig(weight_action_change=0.05)
        self.assertEqual(sac_reward_costs(0, 0, 0, config), (0, 0, 0, 0))
        self.assertEqual(
            sac_reward_costs(0, 0, 2, config)[1], config.weight_action_change)
        self.assertEqual(
            sac_reward_costs(0, 0, 2, config),
            sac_reward_costs(0, 0, -2, config),
        )

    def test_configuration_rejects_discrete_fan_control(self):
        with self.assertRaisesRegex(ValueError, "pitch only"):
            ContinuousPitchConfig(number_of_actions=2)
        with self.assertRaises(ValueError):
            ContinuousPitchConfig(maximum_pulses_per_decision=0)


class SACWiringTests(unittest.TestCase):
    def test_gaussian_process_gust_is_used_by_sac_episode(self):
        config = short_config()
        config = replace(config, control=replace(
            config.control,
            fan_gust_mode="gaussian_process",
            gp_fan_seed=17,
            gp_fan_length_scale_s=1.0,
            gp_fan_sample_period_s=0.1,
        ))
        clock = FakeClock()
        rig = FakeRig(clock, config.control.motor_step_angle)
        replay = SACReplayBuffer(config.observations.input_dim, 20)
        log = run_episode(
            rig, FakeSACAgent(), replay, lambda time_s: 50.0, config,
            deterministic=True, clock=clock,
        )
        self.assertEqual(log.fan_gust_mode, "gaussian_process")
        self.assertEqual(log.fan_profile[0], (0.0, 0.0))
        self.assertEqual(log.fan_profile[-1][0], config.duration_s)

    def test_episode_uses_stacked_observations_and_sequential_pulses(self):
        config = short_config()
        clock = FakeClock()
        rig = FakeRig(clock, config.control.motor_step_angle)
        agent = FakeSACAgent()
        replay = SACReplayBuffer(config.observations.input_dim, 20)
        log = run_episode(
            rig, agent, replay, lambda time_s: 50.0, config,
            deterministic=True, clock=clock,
        )
        self.assertEqual(replay.size, 2)
        self.assertEqual(replay.action.dtype, np.float32)
        self.assertEqual(replay.obs.shape[1], config.observations.input_dim)
        self.assertEqual(len(log.actions), 2)
        self.assertEqual(log.pulse_counts, [1, 0])
        self.assertEqual(rig.all_pulse_calls, [1])
        self.assertEqual(log.desired_pitch, [0.225, 0.225])
        self.assertTrue(all(deterministic for _, deterministic in agent.seen))
        np.testing.assert_array_equal(replay.obs[0], agent.seen[0][0])

    def test_terminal_pitch_measurement_does_not_bootstrap(self):
        config = short_config()
        clock = FakeClock()
        class UnsafeRig(FakeRig):
            def move_pitch(self, direction, pulse_count):
                super().move_pitch(direction, pulse_count)
                self.pitch = np.deg2rad(16.0)  # Simulated unexpected overtravel/gust

        rig = UnsafeRig(clock, config.control.motor_step_angle)
        agent = FakeSACAgent(action=1.0)
        replay = SACReplayBuffer(config.observations.input_dim, 20)
        log = run_episode(
            rig, agent, replay, lambda time_s: 50.0, config,
            deterministic=True, clock=clock,
        )
        self.assertTrue(log.aborted)
        self.assertEqual(replay.size, 1)
        self.assertEqual(replay.done[0, 0], 1.0)

    def test_repetitions_replay_actions_and_share_gust_profile(self):
        config = replace(short_config(), episodes=2, repetitions=2)
        config = replace(config, control=replace(
            config.control, fan_gust_mode="random", random_fan_seed=4,
            random_fan_hold_s=(0.05, 0.1),
        ))
        clock = FakeClock()
        rig = FakeRig(clock, config.control.motor_step_angle)
        agent, results = FakeSACAgent(), SACResults()
        replay = run_experiment(
            rig, agent, lambda time_s: 50.0, config, results, clock=clock)
        self.assertEqual(replay.size, 8)
        self.assertEqual(agent.environment_steps, 4)
        self.assertEqual(len(agent.seen), 4)
        for runs in results.episodes:
            self.assertEqual(runs[0].actions, runs[1].actions)
            self.assertEqual(runs[0].fan_profile, runs[1].fan_profile)
        self.assertNotEqual(
            results.episodes[0][0].fan_profile,
            results.episodes[1][0].fan_profile,
        )

    def test_evaluation_schedule(self):
        config = short_config()
        self.assertFalse(is_evaluation_episode(0, replace(
            config, agent=replace(config.agent, train=True))))
        training = replace(config, agent=replace(
            config.agent, train=True, evaluation_every=5))
        self.assertTrue(is_evaluation_episode(5, training))
        self.assertFalse(is_evaluation_episode(6, training))
        self.assertTrue(is_evaluation_episode(0, config))

    def test_replay_rejects_discrete_or_wrong_size_actions(self):
        replay = SACReplayBuffer(4, 10)
        with self.assertRaises(ValueError):
            replay.add(np.zeros(4), [0, 1], 0, np.zeros(4), False)
        replay.add(np.zeros(4), 0.5, -1, np.ones(4), False)
        self.assertEqual(replay.action[0, 0], 0.5)

    def test_sac_results_include_continuous_commands(self):
        config = short_config()
        clock = FakeClock()
        rig = FakeRig(clock, config.control.motor_step_angle)
        agent, results = FakeSACAgent(), SACResults()
        results.new_episode()
        log = results.new_run()
        replay = SACReplayBuffer(config.observations.input_dim, 10)
        run_episode(rig, agent, replay, lambda time_s: 50.0, config,
                    deterministic=True, log=log, clock=clock)
        arrays = results.arrays(agent)
        self.assertIn("saccontrol", arrays)
        self.assertNotIn("dqncontrol", arrays)
        self.assertEqual(arrays["pulse_count"][0], [1, 0])
        with tempfile.TemporaryDirectory() as directory:
            results.save(replace(config, output_folder=directory), agent)
            self.assertTrue((Path(directory) / "pulse_count_SAC.npy").exists())


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class SACAgentTests(unittest.TestCase):
    def test_update_action_and_checkpoint(self):
        from gliding_rl.sac_agent import SACAgent

        config = short_config(batch_size=4)
        agent = SACAgent(config.observations, config.control, config.agent, device="cpu")
        replay = SACReplayBuffer(config.observations.input_dim, 10)
        for index in range(8):
            replay.add(
                np.full(config.observations.input_dim, 0.5), [index / 8], -0.1,
                np.full(config.observations.input_dim, 0.6), index % 2,
            )
        self.assertTrue(np.isfinite(agent.train_step(replay)))
        self.assertTrue(-1 <= agent.act(replay.obs[0]) <= 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sac.pt"
            agent.save(path)
            agent.load(path)


if __name__ == "__main__":
    unittest.main()
