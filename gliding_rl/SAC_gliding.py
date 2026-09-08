# -*- coding: utf-8 -*-
"""SAC lift tracking with an absolute pitch target and sequential motor pulses."""

from pathlib import Path
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gliding_rl.gusts import make_episode_fan_profile
from gliding_rl.observations import ObservationHistory, make_observation
from gliding_rl.sac_config import SACExperimentConfig
from gliding_rl.sac_replay import SACReplayBuffer
from gliding_rl.sac_results import SACResults, SACRunLog


def prescribed_fan_duty(episode_time, config, profile):
    offset = 0.0
    for start, disturbance in profile:
        if episode_time < start:
            break
        offset = disturbance
    return int(np.clip(np.rint(config.fan_reference + offset),
                       config.fan_min, config.fan_max))


def continuous_pitch_command(action, measured_pitch, pulse_remainder, config):
    """Map normalized absolute pitch target to bounded sequential pulses.

    Fractional requests carry into the next decision. When saturated, excess
    pulses are discarded rather than accumulated into an unsafe backlog.
    """
    values = np.asarray(action, dtype=float).reshape(-1)
    if values.size != 1 or not np.isfinite(values[0]):
        raise ValueError("SAC pitch action must contain one finite value")
    normalized_action = float(np.clip(values[0], -1.0, 1.0))
    desired_pitch = normalized_action * config.desired_pitch_limit
    requested = ((desired_pitch - measured_pitch) / config.motor_step_angle
                 + pulse_remainder)
    candidate = int(np.trunc(requested))
    signed_pulses = int(np.clip(
        candidate,
        -config.maximum_pulses_per_decision,
        config.maximum_pulses_per_decision,
    ))
    remainder = 0.0 if signed_pulses != candidate else requested - candidate
    direction = int(np.sign(signed_pulses))
    return desired_pitch, signed_pulses, direction, abs(signed_pulses), remainder


def sac_reward_costs(error, pitch, action_change, config):
    boundary = max(0.0, abs(pitch) - config.pitch_soft_limit) / (
        config.pitch_limit - config.pitch_soft_limit)
    return (
        config.weight_error * (error / config.error_scale) ** 2,
        config.weight_action_change * (action_change / 2.0) ** 2,
        0.0,  # Fan duty is an external disturbance in this SAC experiment.
        config.weight_pitch_bound * boundary ** 2,
    )


def run_episode(rig, agent, replay, reference_lift, config, *, episode_index=0,
                replay_actions=None, fan_profile=None, deterministic=False,
                log=None, clock=time):
    """Run one trajectory; repetitions can replay its continuous actions."""
    log = log if log is not None else SACRunLog()
    control = config.control
    if fan_profile is None:
        fan_profile = make_episode_fan_profile(control, config.duration_s, episode_index)
    log.fan_profile = tuple(fan_profile)
    log.fan_gust_mode = control.fan_gust_mode
    initial_duty = prescribed_fan_duty(0.0, control, fan_profile)
    rig.prepare_episode(initial_duty)
    history = ObservationHistory(config.observations)
    previous_obs = previous_action = None
    previous_continuous_action = 0.0
    action_change = 0.0
    pulse_remainder = 0.0
    direction = 0
    next_measurement = 0.0
    reference_lift(0.0)
    start = clock.perf_counter()

    while True:
        elapsed = clock.perf_counter() - start
        rig.set_fan(prescribed_fan_duty(elapsed, control, fan_profile))
        if elapsed >= next_measurement:
            next_measurement += config.decision_period
            measured = rig.measure()
            elapsed = measured.timestamp - start
            reference = float(reference_lift(elapsed))
            outside_pitch = (abs(measured.pitch) > control.pitch_limit
                             and control.abort_if_out_of_bounds)
            hard_stop = abs(measured.pitch) > control.hard_pitch_limit
            finished = (elapsed >= config.duration_s if replay_actions is None
                        else len(log.actions) >= len(replay_actions))
            valid = (np.all(np.isfinite([
                measured.lift, measured.pitch, measured.pitch_rate, reference,
            ])) and control.lift_bounds[0] < measured.lift < control.lift_bounds[1])
            if not valid:
                history.reset()
                previous_obs = None
                if outside_pitch or hard_stop or finished or elapsed >= config.duration_s:
                    log.aborted = True
                    break
                continue

            frame = make_observation(
                measured.lift, reference, measured.pitch, measured.pitch_rate,
                config=config.observations, fan_duty=rig.current_fan_duty,
            )
            observation = history.append(frame)
            costs = sac_reward_costs(
                measured.lift - reference, measured.pitch, action_change, control)
            reward = -sum(costs)
            log.times.append(elapsed)
            log.lift.append(measured.lift)
            log.pitch.append(float(np.rad2deg(measured.pitch)))
            log.observations.append(observation.copy())
            log.costs.append(costs)
            log.cumulative_reward += reward
            if previous_obs is not None:
                replay.add(previous_obs, [previous_action], reward, observation,
                           outside_pitch or hard_stop)
            if outside_pitch or hard_stop:
                log.aborted = True
                break
            if finished:
                break

            if replay_actions is not None:
                action = float(replay_actions[len(log.actions)])
            elif (config.agent.train
                  and agent.environment_steps < config.agent.random_start_steps
                  and not deterministic):
                action = float(np.random.uniform(-1.0, 1.0))
            else:
                action = agent.act(observation, deterministic=deterministic)
            action = float(np.clip(action, -1.0, 1.0))
            if replay_actions is None:
                agent.environment_steps += 1
            (desired_pitch, signed_pulses, direction, pulse_count,
             pulse_remainder) = continuous_pitch_command(
                action, measured.pitch, pulse_remainder, control)
            # Rig.move_pitch loops over pulse_count. Each driver call completes
            # one high/low step pulse and waits for the Arduino acknowledgement.
            rig.move_pitch(direction, pulse_count)
            log.actions.append(action)
            log.desired_pitch.append(float(np.rad2deg(desired_pitch)))
            log.pulse_counts.append(signed_pulses)
            action_change = float(action - previous_continuous_action)
            previous_continuous_action = float(action)
            previous_obs, previous_action = observation, float(action)

        pitch = rig.read_pitch()
        elapsed = clock.perf_counter() - start
        log.control_times.append(elapsed)
        log.control_pitch.append(float(np.rad2deg(pitch)))
        log.controls.append([direction, rig.current_fan_duty])
        if abs(pitch) > control.hard_pitch_limit or rig.current_fan_duty > control.fan_max:
            log.aborted = True
            break
        if elapsed < next_measurement:
            clock.sleep(min(0.002, next_measurement - elapsed))
    return log


def is_evaluation_episode(episode_index, config):
    return (not config.agent.train or
            (episode_index > 0 and episode_index % config.agent.evaluation_every == 0))


def run_experiment(rig, agent, reference_lift, config, results, *, clock=time):
    replay = SACReplayBuffer(
        config.observations.input_dim, config.agent.buffer_size)
    best_reward = -np.inf
    for episode in range(config.episodes):
        evaluation = is_evaluation_episode(episode, config)
        print(f"Episode {episode + 1}/{config.episodes}: "
              f"{'deterministic evaluation' if evaluation else 'SAC exploration'}")
        results.new_episode()
        fan_profile = make_episode_fan_profile(
            config.control, config.duration_s, episode)
        first_actions = None
        for repetition in range(config.repetitions):
            log = results.new_run()
            run_episode(
                rig, agent, replay, reference_lift, config,
                episode_index=episode, replay_actions=first_actions,
                fan_profile=fan_profile, deterministic=evaluation,
                log=log, clock=clock,
            )
            if first_actions is None:
                first_actions = log.actions.copy()
        runs = results.episodes[-1]
        score = float(np.mean([run.cumulative_reward for run in runs]))
        print(f"Cumulative reward: {score}")
        if (config.agent.save_weights and score > best_reward
                and not any(run.aborted for run in runs)):
            best_reward = score
            agent.save(config.agent.checkpoint_path)
        if config.agent.train and replay.size >= config.agent.batch_size:
            for _ in range(config.agent.updates_per_episode):
                agent.train_step(replay)
        results.agent_snapshots.append(agent.snapshot())
    return replay


def main():
    from gliding_rl.hardware import Rig
    from gliding_rl.reference_lift import L_ref_jax, L_ref_np
    from gliding_rl.sac_agent import SACAgent

    config = SACExperimentConfig()
    agent = SACAgent(config.observations, config.control, config.agent)
    if config.agent.load_weights:
        agent.load(config.agent.checkpoint_path)
    rig = Rig(config.rig)
    results = SACResults()

    print(
        f"SAC: H={config.observations.history_length}, "
        f"features={config.observations.feature_names}, "
        f"pitch target=±{np.rad2deg(config.control.desired_pitch_limit):g} deg, "
        f"max pulses/decision={config.control.maximum_pulses_per_decision}"
    )
    try:
        rig.start()
        run_experiment(rig, agent, L_ref_jax, config, results)
    except KeyboardInterrupt:
        print("Interrupted; saving acquired SAC data.")
    finally:
        rig.close()
        results.save(config, agent)
    if config.plot_results:
        results.plot(agent, rig, L_ref_np)


if __name__ == "__main__":
    main()
