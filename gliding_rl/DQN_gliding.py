# -*- coding: utf-8 -*-
"""Pitch-only lift tracking with a configurable observation history.

Edit H and experiment settings in config.py. Run from the original rig project:
    python -m gliding_rl.DQN_gliding
No MPC is run. Importing this module does not initialize hardware or PyTorch.
Original experiment: poletti; split into reusable components for history input.
"""

from pathlib import Path
import sys
import time

import numpy as np

# Also support direct execution from the rig project root.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gliding_rl.config import ExperimentConfig
from gliding_rl.gusts import make_episode_fan_profile
from gliding_rl.observations import ObservationHistory, make_observation
from gliding_rl.replay import ReplayBuffer
from gliding_rl.results import ExperimentResults, RunLog


def prescribed_fan_duty(episode_time, config, profile=None):
    """Evaluate a prepared schedule using the existing rounding and fan bounds."""
    offset = 0.0
    for start, disturbance in (config.fan_profile if profile is None else profile):
        if episode_time < start:
            break
        offset = disturbance
    return int(np.clip(np.rint(config.fan_reference + offset), config.fan_min, config.fan_max))


def decode_action(action_index, current_fan_duty, config):
    action = config.action_table[action_index]
    return action if config.number_of_actions == 2 else (*action, current_fan_duty)


def reward_costs(error, pitch, delta_direction, delta_fan, config):
    """Costs of the preceding action and its measured response, in log order."""
    boundary = max(0.0, abs(pitch) - config.pitch_soft_limit) / (config.pitch_limit - config.pitch_soft_limit)
    return (
        config.weight_error * (error / config.error_scale) ** 2,
        config.weight_pitch_change * (delta_direction / 2.0) ** 2,
        config.weight_pitch * (pitch / config.pitch_limit) ** 2,
        config.weight_fan_change * (delta_fan / (config.fan_max - config.fan_min)) ** 2
        if config.number_of_actions == 2 else 0.0,
        config.weight_pitch_bound * boundary ** 2,
    )


def is_exploration_episode(index, config):
    every = (config.later_exploration_every if index >= config.reduce_exploration_after
             else config.exploration_every)
    return config.agent.train and (index < config.exploration_only_episodes or index % every == 0)


def run_episode(rig, agent, replay, reference_lift, config, *, episode_index=0,
                replay_actions=None, fan_profile=None, log=None, clock=time):
    """One physical trajectory; each repetition gets its own history and replay.

    The rig and clock are injectable for tests without serial ports. Only
    measured/reference frames go into the policy; action changes stay local to
    reward bookkeeping and are never observation features.
    """
    log = log if log is not None else RunLog()
    control = config.control
    if fan_profile is None:
        fan_profile = make_episode_fan_profile(control, config.duration_s, episode_index)
    log.fan_profile = tuple(fan_profile)
    log.fan_gust_mode = control.fan_gust_mode if control.number_of_actions == 1 else "policy"
    initial_duty = (prescribed_fan_duty(0, control, fan_profile) if control.number_of_actions == 1
                    else config.rig.initial_fan_duty)
    rig.prepare_episode(initial_duty)
    history = ObservationHistory(config.observations)  # Fresh for EVERY repetition
    previous_obs = previous_action = None
    previous_direction, previous_duty = 0, initial_duty
    delta_direction = delta_fan = 0.0
    next_measurement = 0.0
    direction = 0
    reference_lift(0.0)  # Warm the existing JAX reference before starting the clock
    start = clock.perf_counter()
    
    if is_exploration_episode(episode_index, config) == True:
       print('exploration')
    else:
       print('exploitation')
       

    while True:
        elapsed = clock.perf_counter() - start
        if control.number_of_actions == 1:
            rig.set_fan(prescribed_fan_duty(elapsed, control, fan_profile))

        if elapsed >= next_measurement:
            next_measurement += config.decision_period
            measured = rig.measure()
            elapsed = measured.timestamp - start
            reference = float(reference_lift(elapsed))
            outside_pitch = abs(measured.pitch) > control.pitch_limit and control.abort_if_out_of_bounds
            hard_stop = abs(measured.pitch) > control.hard_pitch_limit
            finished = (elapsed >= config.duration_s if replay_actions is None
                        else len(log.actions) >= len(replay_actions))
            valid = (np.all(np.isfinite([measured.lift, measured.pitch, measured.pitch_rate, reference]))
                     and control.lift_bounds[0] < measured.lift < control.lift_bounds[1])
            if not valid:
                # Do not retain corrupted frames or bridge transitions across a gap.
                history.reset()
                previous_obs = None
                if outside_pitch or hard_stop or finished or elapsed >= config.duration_s:
                    # Also bound repetitions that cannot execute their remaining
                    # recorded actions because acquisition keeps returning bad data.
                    log.aborted = True
                    break
                continue

            frame = make_observation(
                measured.lift, reference, measured.pitch, measured.pitch_rate,
                config=config.observations, fan_duty=rig.current_fan_duty,
            )
            observation = history.append(frame)
            costs = reward_costs(measured.lift - reference, measured.pitch,
                                 delta_direction, delta_fan, control)
            reward = -sum(costs)
            log.times.append(elapsed)
            log.lift.append(measured.lift)
            log.pitch.append(float(np.rad2deg(measured.pitch)))
            log.observations.append(observation.copy())
            log.costs.append(costs)
            log.cumulative_reward += reward
            if previous_obs is not None:
                # A time limit truncates a continuing tracking task: bootstrap it.
                # A physical pitch-limit stop is terminal: no bootstrapping.
                replay.add(previous_obs, previous_action, reward, observation,
                           outside_pitch or hard_stop)
            if outside_pitch or hard_stop:
                log.aborted = True
                break
            if finished:
                break  # Final measurement closes the last action's transition

            if replay_actions is not None:
                action_index = replay_actions[len(log.actions)]
            elif is_exploration_episode(episode_index, config):
                action_index = int(np.random.randint(len(control.action_table)))
            else:
                action_index = agent.act(observation)
            direction, pulse_count, duty = decode_action(action_index, rig.current_fan_duty, control)
            rig.set_fan(duty)
            rig.move_pitch(direction, pulse_count)
            log.actions.append(action_index)
            delta_direction = direction - previous_direction
            delta_fan = duty - previous_duty if control.number_of_actions == 2 else 0.0
            previous_direction, previous_duty = direction, duty
            previous_obs, previous_action = observation, action_index

        # Keep encoder monitoring and fan forcing active between load-cell reads.
        pitch = rig.read_pitch()
        elapsed = clock.perf_counter() - start
        log.control_times.append(elapsed)
        log.control_pitch.append(float(np.rad2deg(pitch)))
        log.controls.append([direction, rig.current_fan_duty])
        if abs(pitch) > control.hard_pitch_limit or rig.current_fan_duty > control.fan_max:
            log.aborted = True
            break
        # Avoid a busy loop; retain the nominal start-to-start sampling deadlines.
        if elapsed < next_measurement:
            clock.sleep(min(0.002, next_measurement - elapsed))
    return log


def run_experiment(rig, agent, reference_lift, config, results, *, clock=time):
    replay = ReplayBuffer(config.observations.input_dim, config.agent.buffer_size)
    best_reward = -np.inf
    for episode in range(config.episodes):
        results.new_episode()
        fan_profile = make_episode_fan_profile(config.control, config.duration_s, episode)
        first_actions = None
        for repetition in range(config.repetitions):
            print(f"Episode {episode + 1}/{config.episodes}, repetition {repetition + 1}")
            log = results.new_run()  # Registered first so interruption preserves partial logs
            run_episode(rig, agent, replay, reference_lift, config, episode_index=episode,
                        replay_actions=first_actions, fan_profile=fan_profile, log=log, clock=clock)
            if first_actions is None:
                first_actions = log.actions.copy()
        runs = results.episodes[-1]
        score = float(np.mean([run.cumulative_reward for run in runs]))
        print(f"Cumulative reward: {score}")
        # Save the policy that actually produced these trajectories, before training.
        if config.agent.save_weights and score > best_reward and not any(run.aborted for run in runs):
            best_reward = score
            agent.save(config.agent.checkpoint_path)
        if (config.agent.train and episode > config.agent.start_training_after
                and replay.size >= config.agent.batch_size):
            for _ in range(config.agent.updates_per_episode):
                agent.train_step(replay)
        results.agent_snapshots.append(agent.snapshot())
    return replay


def main():
    # Heavy dependencies and original rig imports are needed only for a real run.
    from gliding_rl.agent import DQNAgent
    from gliding_rl.hardware import Rig
    from gliding_rl.reference_lift import L_ref_jax, L_ref_np

    config = ExperimentConfig()
    agent = DQNAgent(config.observations, config.control.action_table, config.agent)
    if config.agent.load_weights:
        agent.load(config.agent.checkpoint_path)
    rig = Rig(config.rig)
    results = ExperimentResults()
    print(f"H={config.observations.history_length}, features={config.observations.feature_names}, "
          f"network inputs={config.observations.input_dim}")
    try:
        rig.start()
        run_experiment(rig, agent, L_ref_jax, config, results)
    except KeyboardInterrupt:
        print("Interrupted; saving acquired data.")
    finally:
        rig.close()
        results.save(config, agent)
    if config.plot_results:
        results.plot(agent, rig, L_ref_np)


if __name__ == "__main__":
    main()
