"""Hardware-free tests for the real episode loop and stacked replay."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gliding_rl.config import AgentConfig, ControlConfig, ExperimentConfig, ObservationConfig, RigConfig
from gliding_rl.DQN_gliding import decode_action, prescribed_fan_duty, reward_costs, run_episode, run_experiment
from gliding_rl.hardware import LoadCellFilter, Measurement, Rig
from gliding_rl.gusts import make_episode_fan_profile
from gliding_rl.observations import ObservationHistory, make_observation
from gliding_rl.replay import ReplayBuffer, bellman_target
from gliding_rl.results import ExperimentResults, mean_common_prefix


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeRig:
    def __init__(self, clock, trajectories=None):
        self.clock = clock
        self.trajectories = trajectories or [[(10., 0.), (12., 0.), (14., 0.)]]
        self.run_index = -1
        self.commands = []
        self.fan_commands = []

    def prepare_episode(self, duty):
        self.run_index += 1
        self.sample_index = 0
        self.current_fan_duty = duty
        self.pitch = 0.0

    def set_fan(self, duty):
        self.current_fan_duty = duty
        self.fan_commands.append(duty)

    def measure(self):
        self.clock.sleep(0.01)
        trajectory = self.trajectories[min(self.run_index, len(self.trajectories) - 1)]
        lift, pitch_deg = trajectory[min(self.sample_index, len(trajectory) - 1)]
        self.sample_index += 1
        self.pitch = np.deg2rad(pitch_deg)
        return Measurement(lift, self.pitch, 0., self.clock.perf_counter())

    def read_pitch(self):
        return self.pitch

    def move_pitch(self, direction, count):
        self.commands.append((direction, count))


class FakeAgent:
    def __init__(self, action=4):
        self.action = action
        self.seen = []
        self.q_values, self.target_values, self.losses = [], [], []

    def act(self, observation):
        self.seen.append(observation.copy())
        return self.action

    def snapshot(self):
        return {"test_policy": self.action}


def short_config(history=3, mode=1, include_fan=False):
    return ExperimentConfig(
        observations=ObservationConfig(history_length=history, include_fan_duty=include_fan),
        control=ControlConfig(number_of_actions=mode),
        agent=AgentConfig(train=False, save_weights=False),
        duration_s=0.5, episodes=1, repetitions=1, plot_results=False,
    )


class ObservationTests(unittest.TestCase):
    def test_requested_features_and_dimensions(self):
        cfg = ObservationConfig()
        self.assertEqual(cfg.feature_names, ("lift_error", "reference_lift", "pitch", "pitch_rate"))
        self.assertEqual(cfg.input_dim, 32)
        frame = make_observation(12, 10, 0, 0, config=cfg)
        bounds = np.array(cfg.bounds)
        np.testing.assert_allclose(frame * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0],
                                   [2, 10, 0, 0], atol=1e-5)
        self.assertEqual(frame.dtype, np.float32)

    def test_fan_is_optional_and_never_adds_an_action_feature(self):
        cfg = ObservationConfig(include_fan_duty=True, history_length=3)
        self.assertEqual(cfg.input_dim, 15)
        self.assertEqual(cfg.feature_names[-1], "fan_duty")
        with self.assertRaises(ValueError):
            make_observation(12, 10, 0, 0, config=cfg)
        self.assertAlmostEqual(make_observation(12, 10, 0, 0, config=cfg, fan_duty=45)[-1], .5)

    def test_padding_order_and_eviction(self):
        for h in (1, 3, 8):
            with self.subTest(h=h):
                history = ObservationHistory(ObservationConfig(history_length=h))
                outputs = [history.append(np.full(4, i, dtype=np.float32)) for i in range(h + 2)]
                for i, output in enumerate(outputs):
                    expected = [max(0, i - j) for j in range(h)]
                    np.testing.assert_array_equal(output.reshape(h, 4)[:, 0], expected)
                    self.assertEqual(output.dtype, np.float32)

    def test_reset_and_copy_ownership(self):
        history = ObservationHistory(ObservationConfig(history_length=3))
        source = np.full(4, 1.)
        first = history.append(source)
        replay = ReplayBuffer(12, 4)
        replay.add(first, 0, 0, first, False)
        source[:] = 99
        first[:] = 55
        second = history.append(np.full(4, 2.))
        np.testing.assert_array_equal(second.reshape(3, 4)[:, 0], [2, 1, 1])
        np.testing.assert_array_equal(replay.obs[0], np.ones(12))
        history.reset()
        np.testing.assert_array_equal(history.append(np.full(4, 7.)), np.full(12, 7.))

    def test_invalid_history_and_replay_dimensions(self):
        for h in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                ObservationConfig(history_length=h)
        with self.assertRaises(ValueError):
            ObservationHistory().append(np.zeros(5))
        with self.assertRaises(ValueError):
            ReplayBuffer(32, 4).add(np.zeros(4), 0, 0, np.zeros(4), False)


class ControlTests(unittest.TestCase):
    def test_fan_control_remains_reversible(self):
        for mode, size in ((1, 7), (2, 35)):
            cfg = ControlConfig(number_of_actions=mode)
            self.assertEqual(len(cfg.action_table), size)
            duties = {decode_action(i, 45, cfg)[2] for i in range(size)}
            self.assertEqual(duties, {45} if mode == 1 else {40, 42, 44, 46, 48})
        with self.assertRaises(ValueError):
            ControlConfig(number_of_actions=3)

    def test_fan_profile_boundaries_reset_and_clipping(self):
        cfg = ControlConfig()
        self.assertEqual([prescribed_fan_duty(t, cfg) for t in (0, 2.99, 3, 6, 9, 12, 15, 0)],
                         [40, 40, 45, 40, 50, 40, 40, 40])
        cfg = replace(cfg, fan_profile=((0, -100), (1, 100)))
        self.assertEqual([prescribed_fan_duty(t, cfg) for t in (0, 1)], [40, 50])

    def test_reward_symmetry_and_external_fan_penalty(self):
        for mode in (1, 2):
            cfg = ControlConfig(number_of_actions=mode)
            positive = reward_costs(0, 0, 2, 10, cfg)
            self.assertEqual(positive, reward_costs(0, 0, -2, -10, cfg))
            self.assertEqual(positive[2], 0 if mode == 1 else cfg.weight_fan_change)
            self.assertEqual(reward_costs(0, 0, 0, 0, cfg), (0, 0, 0, 0))

    def test_terminal_target_does_not_bootstrap(self):
        target = bellman_target(np.array([-1., -1.]), np.array([1., 0.]), np.array([100., 100.]), .99)
        np.testing.assert_allclose(target, [-1, 98])


class GustTests(unittest.TestCase):
    def test_existing_profile_remains_the_default(self):
        cfg = ControlConfig()
        self.assertEqual(cfg.fan_gust_mode, "profile")
        self.assertEqual(make_episode_fan_profile(cfg, 15, 0), cfg.fan_profile)
        self.assertEqual(make_episode_fan_profile(cfg, 15, 1), cfg.fan_profile)

    def test_random_schedule_is_repeatable_by_seed_and_varies_by_episode(self):
        cfg = ControlConfig(fan_gust_mode="random", random_fan_seed=123)
        first = make_episode_fan_profile(cfg, 15, 0)
        second = make_episode_fan_profile(cfg, 15, 1)
        self.assertEqual(first, make_episode_fan_profile(cfg, 15, 0))
        self.assertNotEqual(first, second)
        self.assertEqual(first[0], (0., 0.))
        for (previous_time, _), (current_time, offset) in zip(first, first[1:]):
            self.assertGreaterEqual(current_time - previous_time, 1.0)
            self.assertLessEqual(current_time - previous_time, 3.0)
            self.assertLess(current_time, 15)
            self.assertTrue(0 <= offset <= 10)

    def test_gaussian_process_is_smooth_seeded_and_varies_by_episode(self):
        cfg = ControlConfig(
            fan_gust_mode="gaussian_process",
            gp_fan_seed=123,
            gp_fan_sample_period_s=0.25,
            gp_fan_length_scale_s=3.0,
        )
        first = make_episode_fan_profile(cfg, 15, 0)
        second = make_episode_fan_profile(cfg, 15, 1)
        self.assertEqual(first, make_episode_fan_profile(cfg, 15, 0))
        self.assertNotEqual(first, second)
        self.assertEqual(first[0], (0.0, 0.0))
        self.assertEqual(first[-1][0], 15.0)
        self.assertEqual(len(first), 61)
        self.assertTrue(all(
            0 < current[0] - previous[0] <= cfg.gp_fan_sample_period_s
            for previous, current in zip(first, first[1:])
        ))
        short_scale = make_episode_fan_profile(
            replace(cfg, gp_fan_length_scale_s=0.5), 15, 0)
        first_offsets = np.asarray([offset for _, offset in first])
        short_offsets = np.asarray([offset for _, offset in short_scale])
        self.assertLess(
            np.mean(np.diff(first_offsets) ** 2),
            np.mean(np.diff(short_offsets) ** 2),
        )

        # GP knots are interpolated, whereas the older modes remain stepwise.
        linear_profile = ((0.0, 0.0), (1.0, 10.0))
        self.assertEqual(prescribed_fan_duty(0.5, cfg, linear_profile), 45)

    def test_gaussian_process_commands_respect_fan_limits(self):
        cfg = ControlConfig(
            fan_gust_mode="gaussian_process",
            gp_fan_seed=8,
            gp_fan_std=20.0,
        )
        profile = make_episode_fan_profile(cfg, 15, 0)
        duties = [prescribed_fan_duty(t, cfg, profile)
                  for t in np.linspace(0, 15, 301)]
        self.assertTrue(all(isinstance(duty, int) for duty in duties))
        self.assertTrue(all(cfg.fan_min <= duty <= cfg.fan_max
                            for duty in duties))

    def test_seedless_stochastic_modes_and_policy_rng_are_independent(self):
        configs = (
            ControlConfig(fan_gust_mode="random", random_fan_seed=None),
            ControlConfig(fan_gust_mode="gaussian_process", gp_fan_seed=None),
        )
        for cfg in configs:
            state = np.random.get_state()
            make_episode_fan_profile(cfg, 15, 0)
            after = np.random.get_state()
            self.assertEqual(state[0], after[0])
            np.testing.assert_array_equal(state[1], after[1])
            self.assertEqual(state[2:], after[2:])

    def test_random_commands_are_clipped_and_last_value_is_held(self):
        cfg = ControlConfig(fan_gust_mode="random", random_fan_seed=5,
                            random_fan_offset_bounds=(-100., 100.))
        profile = make_episode_fan_profile(cfg, 15)
        for timestamp in np.linspace(0, 20, 100):
            duty = prescribed_fan_duty(timestamp, cfg, profile)
            self.assertIsInstance(duty, int)
            self.assertTrue(cfg.fan_min <= duty <= cfg.fan_max)
            self.assertEqual(duty, prescribed_fan_duty(timestamp, cfg, profile))
        self.assertEqual(prescribed_fan_duty(20, cfg, profile),
                         prescribed_fan_duty(profile[-1][0], cfg, profile))

    def test_bad_gust_configuration_fails_before_hardware(self):
        for kwargs in (
            {"fan_gust_mode": "typo"}, {"random_fan_hold_s": (0, 1)},
            {"random_fan_hold_s": (2, 1)}, {"random_fan_hold_s": (1, float("nan"))},
            {"random_fan_offset_bounds": (10, 0)}, {"random_fan_seed": -1},
            {"gp_fan_mean_offset": float("nan")}, {"gp_fan_std": 0},
            {"gp_fan_length_scale_s": 0}, {"gp_fan_sample_period_s": 0},
            {"gp_fan_seed": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ControlConfig(**kwargs)

    def test_joint_control_bypasses_generated_gusts(self):
        for mode in ("random", "gaussian_process"):
            cfg = ControlConfig(number_of_actions=2, fan_gust_mode=mode)
            self.assertEqual(make_episode_fan_profile(cfg, 15), ())

    def test_random_mode_drives_fan_and_optional_observation(self):
        cfg = short_config(include_fan=True)
        cfg = replace(cfg, control=replace(cfg.control, fan_gust_mode="random",
                      random_fan_hold_s=(.125, .125), random_fan_offset_bounds=(5., 5.)))
        clock = FakeClock()
        rig, agent = FakeRig(clock), FakeAgent()
        replay = ReplayBuffer(cfg.observations.input_dim, 10)
        log = run_episode(rig, agent, replay, lambda t: 10., cfg, clock=clock)
        np.testing.assert_allclose([obs[4] for obs in log.observations], [0, .5, .5])
        self.assertEqual(log.fan_gust_mode, "random")
        self.assertIn(45, rig.fan_commands)
        self.assertTrue(all(cost[2] == 0 for cost in log.costs))

    def test_repetitions_share_gusts_and_actual_schedules_are_saved(self):
        cfg = replace(short_config(), episodes=2, repetitions=2)
        cfg = replace(cfg, control=replace(cfg.control, fan_gust_mode="random",
                      random_fan_seed=123, random_fan_hold_s=(.05, .12)))
        clock, agent, results = FakeClock(), FakeAgent(), ExperimentResults()
        run_experiment(FakeRig(clock), agent, lambda t: 10., cfg, results, clock=clock)
        first, second = results.episodes
        self.assertEqual(first[0].fan_profile, first[1].fan_profile)
        self.assertEqual(second[0].fan_profile, second[1].fan_profile)
        self.assertNotEqual(first[0].fan_profile, second[0].fan_profile)
        with tempfile.TemporaryDirectory() as directory:
            results.save(replace(cfg, output_folder=directory), agent)
            metadata = json.loads((Path(directory) / "config_RL.json").read_text())
            stored = metadata["episode_fan_profiles"]
            self.assertEqual(len(stored), 2)
            self.assertEqual(stored[0]["mode"], "random")
            self.assertEqual(stored[0]["profile"], [list(entry) for entry in first[0].fan_profile])


class EpisodeTests(unittest.TestCase):
    def test_policy_and_replay_receive_aligned_stacks(self):
        for h in (1, 3, 8):
            for mode in (1, 2):
                with self.subTest(h=h, mode=mode):
                    cfg = short_config(h, mode, include_fan=mode == 2)
                    clock = FakeClock()
                    rig, agent = FakeRig(clock), FakeAgent(action=4 if mode == 1 else 20)
                    replay = ReplayBuffer(cfg.observations.input_dim, 20)
                    log = run_episode(rig, agent, replay, lambda t: 10., cfg, clock=clock)
                    self.assertEqual(len(log.actions), 2)
                    self.assertEqual(replay.size, 2)
                    for i in range(replay.size):
                        np.testing.assert_array_equal(replay.obs[i], agent.seen[i])
                        np.testing.assert_array_equal(replay.next_obs[i], log.observations[i + 1])
                    self.assertEqual(replay.obs.shape[1], h * cfg.observations.frame_dim)
                    # Last transition at the duration cutoff has a real final observation.
                    self.assertEqual(replay.done[1, 0], 0)
                    expected_pitch_cost = cfg.control.weight_pitch_change / 4
                    self.assertAlmostEqual(log.costs[1][1], expected_pitch_cost)
                    self.assertEqual(log.costs[2][1], 0)

    def test_every_episode_and_repetition_resets_history(self):
        cfg = replace(short_config(), episodes=2, repetitions=2)
        clock, agent, results = FakeClock(), FakeAgent(), ExperimentResults()
        trajectories = [[(base, 0.), (base + 1, 0.), (base + 2, 0.)] for base in (10, 30, 50, 70)]
        replay = run_experiment(FakeRig(clock, trajectories), agent, lambda t: 10., cfg, results, clock=clock)
        self.assertEqual(replay.size, 8)
        for episode in results.episodes:
            self.assertEqual(episode[0].actions, episode[1].actions)
            for run in episode:
                first = run.observations[0].reshape(3, 4)
                np.testing.assert_array_equal(first, np.repeat(first[:1], 3, axis=0))
        self.assertEqual(len(agent.seen), 4)  # Repetitions replay actions, not inference

    def test_current_pitch_stops_even_with_safe_frames_in_history(self):
        cfg, clock, agent = short_config(), FakeClock(), FakeAgent()
        rig = FakeRig(clock, [[(10, 0), (10, 16), (10, 0)]])
        replay = ReplayBuffer(cfg.observations.input_dim, 10)
        log = run_episode(rig, agent, replay, lambda t: 10., cfg, clock=clock)
        self.assertTrue(log.aborted)
        self.assertEqual(len(log.actions), 1)
        self.assertEqual(replay.size, 1)
        self.assertEqual(replay.done[0, 0], 1)
        latest, older = replay.next_obs[0].reshape(3, 4)[:2]
        self.assertGreater(latest[2], 1)
        self.assertLess(older[2], 1)

    def test_invalid_sample_does_not_pollute_history_or_link_a_transition(self):
        cfg, clock, agent = short_config(), FakeClock(), FakeAgent()
        rig = FakeRig(clock, [[(10, 0), (float("nan"), 0), (20, 0)]])
        replay = ReplayBuffer(cfg.observations.input_dim, 10)
        log = run_episode(rig, agent, replay, lambda t: 10., cfg, clock=clock)
        self.assertEqual(replay.size, 0)
        last = log.observations[-1].reshape(3, 4)
        np.testing.assert_array_equal(last, np.repeat(last[:1], 3, axis=0))

    def test_invalid_repetition_cannot_run_forever(self):
        cfg, clock, agent = short_config(), FakeClock(), FakeAgent()
        rig = FakeRig(clock, [[(float("nan"), 0)]])
        replay = ReplayBuffer(cfg.observations.input_dim, 10)
        log = run_episode(rig, agent, replay, lambda t: 10., cfg,
                          replay_actions=[4, 4, 4], clock=clock)
        self.assertTrue(log.aborted)
        self.assertLess(clock.now, 1.0)
        self.assertEqual(replay.size, 0)

    def test_prescribed_fan_is_applied_independently_of_policy(self):
        cfg = short_config(include_fan=True)
        cfg = replace(cfg, control=replace(cfg.control, fan_profile=((0., 0.), (.1, 5.), (.3, 10.))))
        clock, agent = FakeClock(), FakeAgent()
        rig = FakeRig(clock)
        replay = ReplayBuffer(cfg.observations.input_dim, 10)
        log = run_episode(rig, agent, replay, lambda t: 10., cfg, clock=clock)
        self.assertIn(45, rig.fan_commands)
        self.assertIn(50, rig.fan_commands)
        np.testing.assert_allclose([obs[4] for obs in log.observations], [0., .5, 1.])
        self.assertTrue(all(costs[2] == 0 for costs in log.costs))

    def test_results_save_partial_and_empty_runs(self):
        cfg, agent, results = short_config(), FakeAgent(), ExperimentResults()
        with tempfile.TemporaryDirectory() as directory:
            cfg = replace(cfg, output_folder=directory)
            results.save(cfg, agent)
            results.new_episode()
            run = results.new_run()
            run.times.append(.1)
            run.lift.append(10)
            results.save(cfg, agent)
            metadata = json.loads((Path(directory) / "config_RL.json").read_text())
            self.assertEqual(metadata["observations"]["history_length"], 3)
            self.assertEqual(metadata["observation_order"], "newest_first")
            self.assertTrue((Path(directory) / "observations_RL.npy").exists())

    def test_load_cell_filter_preserves_input_and_replaces_outlier(self):
        filtering = LoadCellFilter()
        normal = np.full((5, 8), 100.)
        filtering.apply(normal)
        sample = normal.copy()
        sample[0, 0] = 1e6
        sample[0, 3] = -100
        filtered = filtering.apply(sample)
        self.assertEqual(sample[0, 0], 1e6)
        self.assertEqual(filtered[0, 0], 100)
        self.assertEqual(filtered[0, 3], -100)

    def test_repeated_run_summaries_accept_different_lengths(self):
        np.testing.assert_allclose(mean_common_prefix([[1, 2, 3], [3, 4]]), [2, 3])


class HardwareAdapterTests(unittest.TestCase):
    def test_acquisition_keeps_channels_sign_and_no_flow_correction(self):
        rig = Rig(RigConfig())
        rig.encoder_serial = object()
        rig.encoder = SimpleNamespace(get_positionDegree=Mock(side_effect=[30., 31.]))
        rig.motor = SimpleNamespace(substract_zeroPitch=lambda angle, zero: angle - zero)
        rig.zero_pitch = 20.
        rig.cells = [SimpleNamespace(get_raw_data=Mock(return_value=np.full(5, i + 100.)))
                     for i in range(8)]
        rig.pool = SimpleNamespace(map=lambda function, cells: map(function, cells))
        rig.utils = SimpleNamespace(rawToForce=Mock(return_value=np.full((2, 5), 100.)))
        rig.ridge, rig.scaler = object(), object()
        rig.lift_no_flow = lambda angle: 20.
        with patch("gliding_rl.hardware.time.perf_counter", side_effect=[1., 2.]):
            first, second = rig.measure(), rig.measure()
        self.assertAlmostEqual(first.lift, 80.)
        self.assertAlmostEqual(first.pitch, np.deg2rad(10))
        self.assertAlmostEqual(second.pitch_rate, np.deg2rad(.3))
        converted = rig.utils.rawToForce.call_args.args[0]
        self.assertEqual(converted.shape, (8, 5))
        np.testing.assert_allclose(converted[:, 0], np.arange(100, 108))
        for cell in rig.cells:
            cell.get_raw_data.assert_called_with(times=5)

    def test_motor_sign_and_cleanup_after_fan_stop_error(self):
        rig = Rig(RigConfig())
        rig.encoder_serial, rig.fan_serial = Mock(), Mock()
        rig.motor = SimpleNamespace(moveOneStepWait_arduino=Mock())
        rig.move_pitch(1, 5)
        self.assertEqual(rig.motor.moveOneStepWait_arduino.call_count, 5)
        rig.motor.moveOneStepWait_arduino.assert_called_with(rig.encoder_serial, -1)
        rig.fans = SimpleNamespace(stop_smoothfan=Mock(side_effect=RuntimeError("test failure")), stop_fan=Mock())
        rig.pool = Mock()
        rig.balance = SimpleNamespace(GPIO=SimpleNamespace(cleanup=Mock()))
        with patch("builtins.print"):
            rig.close()
        rig.fans.stop_fan.assert_called_once_with(rig.fan_serial)
        rig.pool.shutdown.assert_called_once_with(wait=True)
        rig.encoder_serial.close.assert_called_once()
        rig.fan_serial.close.assert_called_once()
        rig.balance.GPIO.cleanup.assert_called_once()


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class AgentTests(unittest.TestCase):
    def test_network_training_and_checkpoint_metadata(self):
        from gliding_rl.agent import DQNAgent
        for h in (1, 8):
            obs_cfg = ObservationConfig(history_length=h)
            control = ControlConfig()
            cfg = AgentConfig(batch_size=4)
            agent = DQNAgent(obs_cfg, control.action_table, cfg, device="cpu")
            replay = ReplayBuffer(obs_cfg.input_dim, 8)
            for i in range(8):
                replay.add(np.full(obs_cfg.input_dim, .5), i % 7, -.1,
                           np.full(obs_cfg.input_dim, .6), i % 2)
            self.assertTrue(np.isfinite(agent.train_step(replay)))
            self.assertIn(agent.act(replay.obs[0]), range(7))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "agent.pt"
                agent.save(path)
                agent.load(path)
                incompatible = DQNAgent(replace(obs_cfg, history_length=h + 1), control.action_table, cfg, device="cpu")
                with self.assertRaisesRegex(ValueError, "history"):
                    incompatible.load(path)


if __name__ == "__main__":
    unittest.main()
