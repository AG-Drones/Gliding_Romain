"""Physical testbench loop for fan-gust rejection with LQI pitch control."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np

# ``python -m gliding_lqr`` establishes the package automatically. Also support
# ``python gliding_lqr/runner.py`` and IDE/Jupyter direct-file execution.
if __package__ in (None, ""):
    repository_package_root = str(Path(__file__).resolve().parents[1])
    if repository_package_root not in sys.path:
        sys.path.insert(0, repository_package_root)

from gliding_lqr.config import LQRExperimentConfig
from gliding_lqr.factory import (
    add_testbench_import_paths,
    build_lqr,
    resolve_rig_config,
)
from gliding_lqr.gusts import make_episode_fan_profile, prescribed_fan_duty
from gliding_lqr.hardware import Rig
from gliding_lqr.reference import default_lift_reference
from gliding_lqr.results import LQRRunLog, plot_results, save_results


def run_episode(rig, controller, fan_estimator, reference_lift, config, *,
                episode_index=0, repetition_index=0, fan_profile=None,
                log=None, clock=time):
    """Run one safe physical trajectory with a prescribed fan disturbance."""
    log = log if log is not None else LQRRunLog(
        episode_index=episode_index, repetition_index=repetition_index
    )
    control = config.control
    if fan_profile is None:
        fan_profile = make_episode_fan_profile(
            control, config.duration_s, episode_index
        )
    log.fan_profile = tuple(fan_profile)
    initial_fan = prescribed_fan_duty(0.0, control, fan_profile)
    preparation_start = clock.perf_counter()
    previous_fan = getattr(rig, "current_fan_duty", initial_fan)
    fan_estimator.reset(previous_fan, start_time_s=preparation_start)
    fan_estimator.set_command(initial_fan, preparation_start)
    rig.prepare_episode(initial_fan)
    fan_estimator.advance_to(clock.perf_counter())
    initial_pitch = rig.read_pitch()
    controller.reset(motor_angle_rad=initial_pitch)
    current_fan_command = initial_fan
    next_measurement = 0.0
    start = clock.perf_counter()

    while True:
        elapsed = clock.perf_counter() - start
        requested_fan = prescribed_fan_duty(elapsed, control, fan_profile)
        if requested_fan != current_fan_command:
            fan_estimator.set_command(requested_fan, clock.perf_counter())
            rig.set_fan(requested_fan)
            current_fan_command = requested_fan

        if elapsed >= next_measurement:
            measured = rig.measure()
            elapsed = measured.timestamp - start
            while next_measurement <= elapsed:
                next_measurement += config.decision_period
            effective_fan = fan_estimator.advance_to(measured.timestamp)
            reference = float(reference_lift(elapsed))
            log.measurement(
                elapsed, measured, reference,
                current_fan_command, effective_fan,
            )

            values = np.asarray([
                measured.lift, measured.pitch, measured.pitch_rate, reference,
                effective_fan,
            ])
            if (not np.all(np.isfinite(values))
                    or not control.lift_bounds[0] < measured.lift < control.lift_bounds[1]):
                log.aborted = True
                log.stop_reason = "invalid_measurement"
                break
            if abs(measured.pitch) > control.hard_pitch_limit:
                log.aborted = True
                log.stop_reason = "hard_pitch_limit"
                break
            if abs(measured.pitch) > control.pitch_limit and control.abort_if_out_of_bounds:
                log.aborted = True
                log.stop_reason = "pitch_limit"
                break
            if elapsed >= config.duration_s:
                log.stop_reason = "duration_complete"
                break

            try:
                command = controller.command(measured, reference, effective_fan)
            except ValueError as error:
                log.aborted = True
                log.stop_reason = f"infeasible_trim: {error}"
                break
            rig.move_pitch(command.direction, command.pulse_count)
            controller.commit(command.signed_pulses)
            log.control(elapsed, command, controller.motor_angle_estimate_rad)

            post_control_pitch = rig.read_pitch()
            if abs(post_control_pitch) > control.hard_pitch_limit:
                log.aborted = True
                log.stop_reason = "hard_pitch_limit_after_control"
                break

        elapsed = clock.perf_counter() - start
        if elapsed < next_measurement:
            clock.sleep(min(0.002, next_measurement - elapsed))
    return log


def run_experiment(rig, controller, fan_estimator, reference_lift, config,
                   *, logs=None, clock=time):
    logs = [] if logs is None else logs
    for episode in range(config.episodes):
        fan_profile = make_episode_fan_profile(
            config.control, config.duration_s, episode
        )
        for repetition in range(config.repetitions):
            print(
                f"LQR episode {episode + 1}/{config.episodes}, "
                f"repetition {repetition + 1}/{config.repetitions}"
            )
            log = LQRRunLog(
                episode_index=episode,
                repetition_index=repetition,
            )
            logs.append(log)
            run_episode(
                rig,
                controller,
                fan_estimator,
                reference_lift,
                config,
                episode_index=episode,
                repetition_index=repetition,
                fan_profile=fan_profile,
                log=log,
                clock=clock,
            )
            print(
                f"  {log.stop_reason}; {len(log.measurement_times)} samples, "
                f"{len(log.control_times)} actions"
            )
            if log.aborted:
                print("  Safety abort: remaining repetitions were not started.")
                return logs
    return logs


def _print_design(design):
    print("LQI gain [wing angle, wing rate, motor angle, integral]:")
    print(np.array2string(design.gain, precision=6, suppress_small=True))
    print(
        "Design trim: "
        f"{np.rad2deg(design.design_trim.alpha_rad):.3f} deg at "
        f"{design.design_trim.fan_duty_percent:.1f}% fan"
    )
    print(
        "Closed-loop pole magnitudes: "
        + np.array2string(
            np.abs(design.closed_loop_eigenvalues), precision=6
        )
    )


def parse_arguments(arguments=None):
    parser = argparse.ArgumentParser(
        description="Pitch-only LQI lift tracking under prescribed fan gusts"
    )
    parser.add_argument("--repository", type=Path, default=Path("."))
    parser.add_argument("--synthetic-polar", action="store_true")
    parser.add_argument(
        "--design-only", action="store_true",
        help="Load and linearize the models, print the gain, and do not open hardware",
    )
    parser.add_argument("--duration", type=float)
    parser.add_argument("--frequency", type=float)
    parser.add_argument("--reference-lift-g", type=float)
    parser.add_argument("--fan-mode", choices=("profile", "random"))
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--encoder-port")
    parser.add_argument("--fan-port")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args(arguments)


def main(arguments=None):
    args = parse_arguments(arguments)
    root = add_testbench_import_paths(args.repository)
    config = LQRExperimentConfig()
    control = config.control
    model = config.model
    rig_config = resolve_rig_config(config.rig, root)
    if args.duration is not None:
        config = replace(config, duration_s=args.duration)
    if args.frequency is not None:
        config = replace(config, decision_frequency_hz=args.frequency)
    if args.reference_lift_g is not None:
        model = replace(model, design_lift_g=args.reference_lift_g)
    if args.fan_mode is not None:
        control = replace(control, fan_gust_mode=args.fan_mode)
    if args.random_seed is not None:
        control = replace(control, random_fan_seed=args.random_seed)
    if args.encoder_port is not None:
        rig_config = replace(rig_config, encoder_port=args.encoder_port)
    if args.fan_port is not None:
        rig_config = replace(rig_config, fan_port=args.fan_port)
    config = replace(
        config,
        control=control,
        model=model,
        rig=rig_config,
        output_folder=str(args.output) if args.output is not None else config.output_folder,
        plot_results=config.plot_results and not args.no_plot,
    )

    controller, fan_estimator, _, _, _ = build_lqr(
        root, config, synthetic_polar=args.synthetic_polar
    )
    _print_design(controller.design)
    if args.design_only:
        return 0

    if args.reference_lift_g is None:
        reference_lift = default_lift_reference
    else:
        reference_value = float(args.reference_lift_g)
        reference_lift = lambda _time_s: reference_value

    rig = Rig(config.rig)
    logs = []
    failure = None
    try:
        rig.start()
        run_experiment(
            rig, controller, fan_estimator, reference_lift, config, logs=logs
        )
    except KeyboardInterrupt:
        if logs and not logs[-1].stop_reason:
            logs[-1].aborted = True
            logs[-1].stop_reason = "keyboard_interrupt"
        print("Interrupted; stopping the rig and saving acquired LQR data.")
    except Exception as error:
        if logs and not logs[-1].stop_reason:
            logs[-1].aborted = True
            logs[-1].stop_reason = f"exception: {type(error).__name__}"
        failure = error
        print(f"LQR experiment failed: {error}")
    finally:
        rig.close()
        if logs:
            folder = save_results(logs, config, controller.design)
            print(f"Saved LQR results to {folder}")
    if config.plot_results and logs and any(log.measurement_times for log in logs):
        plot_results(logs)
    if failure is not None:
        raise failure
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
