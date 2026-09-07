"""Run the testbench LQI controller against the nonlinear simulated plant."""

import argparse
from dataclasses import replace
from pathlib import Path

from gliding_lqr.config import LQRExperimentConfig
from gliding_lqr.factory import add_testbench_import_paths, build_lqr
from gliding_lqr.reference import default_lift_reference
from gliding_lqr.simulation import plot_simulation, run_simulation, save_simulation


def _print_design(design):
    """Report the design without importing any hardware-facing modules."""
    import numpy as np

    print("LQI gain [wing angle, wing rate, motor angle, integral]:")
    print(np.array2string(design.gain, precision=6, suppress_small=True))
    print(
        "Design trim: "
        f"{np.rad2deg(design.design_trim.alpha_rad):.3f} deg at "
        f"{design.design_trim.fan_duty_percent:.1f}% fan"
    )
    print(
        "Closed-loop pole magnitudes: "
        + np.array2string(np.abs(design.closed_loop_eigenvalues), precision=6)
    )


def parse_arguments(arguments=None):
    parser = argparse.ArgumentParser(
        description="Hardware-free nonlinear LQI lift-tracking simulation"
    )
    parser.add_argument("--repository", type=Path, default=Path("."))
    parser.add_argument("--synthetic-polar", action="store_true")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--frequency", type=float)
    parser.add_argument("--reference-lift-g", type=float)
    parser.add_argument("--fan-mode", choices=("profile", "random"))
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--initial-pitch-deg", type=float, default=0.0)
    parser.add_argument("--output", type=Path, help="Optional .npz result path")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args(arguments)


def main(arguments=None):
    args = parse_arguments(arguments)
    root = add_testbench_import_paths(args.repository)
    config = LQRExperimentConfig(plot_results=False)
    control = config.control
    model = config.model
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
    config = replace(config, control=control, model=model)

    controller, _, wing, fan, aerodynamics = build_lqr(
        root, config, synthetic_polar=args.synthetic_polar
    )
    _print_design(controller.design)
    if args.reference_lift_g is None:
        reference_lift = default_lift_reference
    else:
        reference_value = float(args.reference_lift_g)
        reference_lift = lambda _time_s: reference_value

    result = run_simulation(
        controller,
        wing,
        fan,
        aerodynamics,
        reference_lift,
        config,
        initial_pitch_rad=args.initial_pitch_deg * 3.141592653589793 / 180.0,
    )
    print(
        f"Simulated {len(result.time_s)} fine steps and "
        f"{len(result.control_times_s)} LQI decisions. "
        f"Outcome: {result.outcome}; tracking RMSE: {result.tracking_rmse_g:.3f} g."
    )
    if args.output is not None:
        path = save_simulation(result, args.output)
        print(f"Saved LQI simulation to {path}")
    if not args.no_plot and result.time_s:
        plot_simulation(result)
    return 0 if result.outcome == "duration_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
