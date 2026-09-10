"""Example closed-loop simulation using the refactored gliding MPC."""

import argparse
from dataclasses import replace
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from gliding_mpc_lib import (
    AerodynamicModel,
    DroneDynamics,
    DroneParameters,
    FanArrayDynamics,
    FanParameters,
    GlidingMPC,
    MPCParameters,
    MPCWeights,
    ObstacleCourse,
    SimulationParameters,
    TargetState,
    WingActuatorDynamics,
    WingParameters,
)


jax.config.update("jax_enable_x64", False)
#jax.config.update("jax_disable_jit", True)


DEFAULT_REPOSITORY = Path(
    r"./"
)


def wind_field(drone_state, current_time):
    """Wind known by the simulator but deliberately hidden from the MPC."""
    x_m, height_m = drone_state[0], drone_state[1]
    horizontal = 0.8 * jnp.sin(0.35 * current_time + 0.04 * x_m)
    vertical = 0.35 * jnp.sin(0.55 * current_time - 0.08 * height_m)
    return jnp.asarray([horizontal, vertical])


def course_wind_field(drone_state, current_time, initial_height_m):
    """Small disturbances; only the current sample is supplied to the course MPC."""
    x_m, height_m = drone_state[:2]
    return jnp.asarray([
        0.15 * jnp.sin(0.6 * current_time + 0.1 * x_m),
        0.08 * jnp.sin(0.8 * current_time - 0.15 * (height_m - initial_height_m)),
    ])


def build_models(repository, use_synthetic_polar=False, *, scenario="landing",
                 course=None, fixed_fan_duty_percent=None):
    if scenario not in ("landing", "obstacles"):
        raise ValueError("scenario must be 'landing' or 'obstacles'")
    if scenario == "landing" and course is not None:
        raise ValueError("A course can only be supplied for the obstacle scenario")
    if scenario == "obstacles":
        course = course or ObstacleCourse()
        if fixed_fan_duty_percent is None:
            fixed_fan_duty_percent = course.fixed_fan_duty_percent
    simulation = SimulationParameters()
    drone = DroneDynamics(DroneParameters(), simulation)
    wing = WingActuatorDynamics(WingParameters(), simulation)
    fan = FanArrayDynamics(FanParameters(), simulation)
    aerodynamics = (
        AerodynamicModel.synthetic()
        if use_synthetic_polar
        else AerodynamicModel.from_repository(repository)
    )
    controller = GlidingMPC(
        drone=drone,
        wing=wing,
        fan=fan,
        aerodynamics=aerodynamics,
        simulation=simulation,
        parameters=MPCParameters(),
        weights=MPCWeights(),
        course=course,
        fixed_fan_duty_percent=fixed_fan_duty_percent,
    )
    return simulation, drone, wing, fan, aerodynamics, controller


def trimmed_wing_state(aerodynamics, fan_duty, wing, drone):
    """Start near level-flight lift instead of a large initial 15-degree transient."""
    limit = wing.parameters.maximum_alpha_rad
    angles = jnp.linspace(max(float(aerodynamics.alpha_grid_rad[0]), -limit),
                          min(float(aerodynamics.alpha_grid_rad[-1]), limit), 601)
    lifts, _ = jax.vmap(lambda alpha: aerodynamics.forces(fan_duty, alpha))(angles)
    error = np.asarray(lifts) - drone.parameters.mass_kg * drone.parameters.gravity_m_s2
    angles = np.asarray(angles)
    roots = []
    for index in range(len(angles) - 1):
        if error[index] == 0:
            roots.append(float(angles[index]))
        elif error[index] * error[index + 1] < 0:
            roots.append(float(angles[index] - error[index] * (angles[index + 1] - angles[index])
                               / (error[index + 1] - error[index])))
    if error[-1] == 0:
        roots.append(float(angles[-1]))
    if not roots:
        weight = drone.parameters.mass_kg * drone.parameters.gravity_m_s2
        raise ValueError(
            f"Cannot trim this course: weight {weight:.3f} N is outside the lift range "
            f"[{float(lifts.min()):.3f}, {float(lifts.max()):.3f}] N at "
            f"{float(fan_duty):.1f}% fan duty. Adjust the independent fan duty or virtual mass."
        )
    alpha = min(roots, key=abs)
    return jnp.asarray([alpha, 0.0, alpha], dtype=jnp.float32)


def run_simulation(repository, use_synthetic_polar=False, *, scenario="landing",
                   course=None, fixed_fan_duty_percent=None, verbose=False):
    simulation, drone, wing, fan, aerodynamics, controller = build_models(
        repository, use_synthetic_polar, scenario=scenario, course=course,
        fixed_fan_duty_percent=fixed_fan_duty_percent,
    )
    course = controller.course
    fixed_fan_duty_percent = controller.fixed_fan_duty_percent
    # Preserve the previous script's landing target and initial conditions.
    target = (TargetState(height_m=7, x_m=15.0) if course is None else TargetState(
        x_m=course.finish_x_m,
        height_m=course.initial_height_m + course.reference_points[-1][1],
        horizontal_speed_m_s=course.initial_speed_m_s, vertical_speed_m_s=0.0,
    ))
    target_state = jnp.asarray(target.as_tuple(), dtype=jnp.float32)
    drone_state = drone.initial_state(
        x_m=0.0 if course is None else course.reference_points[0][0],
        height_m=10.0 if course is None else course.initial_height_m,
        vx_m_s=8.0 if course is None else course.initial_speed_m_s,
        vertical_velocity_m_s=0,
    )
    environment = jax.jit(wind_field if course is None else
                         lambda state, t: course_wind_field(state, t, course.initial_height_m))
    initial_speed, _, _ = drone.relative_flow(
        drone_state, environment(drone_state, 0.0)
    )
    fan_duty = (fan.duty_from_airspeed(initial_speed) if fixed_fan_duty_percent is None
                else jnp.asarray(fixed_fan_duty_percent, dtype=jnp.float32))
    wing_state = (jnp.asarray([jnp.deg2rad(15), 0.0, jnp.deg2rad(15)], dtype=jnp.float32)
                  if course is None else trimmed_wing_state(aerodynamics, fan_duty, wing, drone))
    fan_history = fan.initial_history(fan_duty)
    pulse_guess = controller.initial_guess()
    pending_pulses = 0
    wind_estimate = jnp.zeros(2, dtype=jnp.float32)

    history = {
        "time": [],
        "state": [],
        "alpha": [],
        "fan_duty": [],
        "lift": [],
        "drag": [],
        "wind": [],
        "pulse": [],
        "mpc_cost": [],
        "gamma": [],  # degrees, retained for compatibility with the earlier script
        "implied_pitch": [],  # alpha + air-relative gamma, degrees
        "reference_height": [],
        "mpc_solve_time_s": [],
        "scenario": scenario,
        "course": course,
        "outcome": "time_limit",
    }
    advance_model = jax.jit(controller.advance_model)
    number_of_steps = int(round(simulation.final_time_s / simulation.model_dt_s))
    start = time.time()
    for model_step in range(number_of_steps):
        current_time = model_step * simulation.model_dt_s
        actual_wind = environment(drone_state, current_time)
        if model_step % simulation.control_stride == 0:
            if course is not None:
                # Ideal current wind measurement + persistence prediction, not
                # access to the future disturbance field inside the horizon.
                wind_estimate = actual_wind
            start_time_mpc = time.time()
            solution = controller.solve(
                initial_guess=pulse_guess,
                drone_state=drone_state,
                wing_state=wing_state,
                fan_duty=fan_duty,
                fan_history=fan_history,
                current_time=jnp.asarray(current_time),
                target_state=target_state,
                wind_estimate=wind_estimate,
            )
            solution.pulse_counts.block_until_ready()
            solve_time = time.time() - start_time_mpc
            history["mpc_solve_time_s"].append(solve_time)
            if verbose:
                print(f"t={current_time:.2f} s: MPC {solve_time:.3f} s")
            if not np.isfinite(np.asarray(solution.pulse_counts)).all():
                history["outcome"] = "solver_failure"
                break
            pending_pulses = int(
                np.clip(
                    np.round(float(solution.pulse_counts[0])),
                    controller.parameters.minimum_pulse_count,
                    controller.parameters.maximum_pulse_count,
                )
            )
            pulse_guess = controller.shift_warm_start(solution.pulse_counts)
            history["mpc_cost"].append(float(solution.cost))

        applied_pulse = int(np.clip(pending_pulses, -1, 1))
        pending_pulses -= applied_pulse
        previous_state = drone_state
        (drone_state, wing_state, fan_duty, fan_history, lift_n, drag_n) = advance_model(
            drone_state, wing_state, fan_duty, fan_history, jnp.asarray(applied_pulse), actual_wind
        )
        relative_speed, tangent, _ = drone.relative_flow(drone_state, actual_wind)
        gamma = float(jnp.arctan2(tangent[1], tangent[0]))
        alpha = float(wing_state[0])
        history["time"].append(current_time + simulation.model_dt_s)
        history["state"].append(np.asarray(drone_state))
        history["alpha"].append(float(wing_state[0]))
        history["fan_duty"].append(float(fan_duty))
        history["lift"].append(float(lift_n))
        history["drag"].append(float(drag_n))
        history["wind"].append(np.asarray(actual_wind))
        history["pulse"].append(applied_pulse)
        history["gamma"].append(np.rad2deg(gamma))
        history["implied_pitch"].append(np.rad2deg(alpha + gamma))
        history["reference_height"].append(
            target.height_m if course is None else float(course.reference(drone_state[0], drone_state[2])[0])
        )
        if not np.isfinite(np.asarray(drone_state)).all():
            history["outcome"] = "nonfinite_state"
            break
        if course is None:
            if float(drone_state[1]) <= target.height_m:
                history["outcome"] = "target_height_reached"
                break
        else:
            outcome = course.segment_outcome(previous_state, drone_state)
            # Actual limit violations are reported; soft costs are not guarantees.
            if (abs(alpha) > wing.parameters.maximum_alpha_rad + 1e-4
                    or abs(gamma) > course.maximum_flow_angle_rad + 1e-4
                    or abs(alpha + gamma) > course.maximum_pitch_rad + 1e-4):
                outcome = outcome if outcome in ("collision", "corridor_exit") else "angle_limit"
            elif abs(float(drone_state[3])) > course.maximum_vertical_speed_m_s + 1e-4:
                outcome = outcome if outcome in ("collision", "corridor_exit") else "vertical_speed_limit"
            if outcome is not None:
                history["outcome"] = outcome
                break

    elapsed = time.time() - start
    final_state = np.asarray(drone_state)
    print(
        f"Completed {len(history['time'])} model steps in {elapsed:.2f} s. "
        f"Final position: x={final_state[0]:.2f} m, h={final_state[1]:.2f} m; "
        f"target x={target.x_m:.2f} m. Outcome: {history['outcome']}."
    )
    return history, target


def plot_history(history, target, show=True):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    if not history["state"]:
        raise ValueError("No trajectory was recorded")
    states = np.asarray(history["state"])
    time_values = np.asarray(history["time"])
    course = history.get("course")
    fig, axes = plt.subplots(4, 1, figsize=(10, 11))
    axes[0].plot(states[:, 0], states[:, 1], label="glider")
    axes[0].scatter([target.x_m], [target.height_m], label="target")
    if course is not None:
        x_reference = jnp.linspace(course.reference_points[0][0], course.finish_x_m, 600)
        heights, _ = jax.vmap(course.reference)(x_reference, jnp.zeros_like(x_reference))
        axes[0].plot(x_reference, heights, "--", label="local reference")
        axes[0].axhspan(course.minimum_height_m, course.maximum_height_m, color="skyblue", alpha=0.15)
        axes[0].axhline(course.minimum_height_m, color="gray", linestyle=":")
        axes[0].axhline(course.maximum_height_m, color="gray", linestyle=":")
        for i, obstacle in enumerate(course.obstacles):
            centre = (obstacle.x_m, course.initial_height_m + obstacle.height_offset_m)
            axes[0].add_patch(Circle(centre, obstacle.radius_m, color="tomato",
                                    label="obstacle" if i == 0 else None))
            axes[0].add_patch(Circle(centre, obstacle.radius_m + course.vehicle_radius_m
                                    + course.safety_margin_m, fill=False, color="tomato", linestyle=":"))
        axes[0].axvline(course.finish_x_m, color="green", linestyle=":")
        axes[0].set_ylim(course.minimum_height_m - 0.3, course.maximum_height_m + 0.3)
    axes[0].set_title(f"{history.get('scenario', 'landing')}: {history.get('outcome', '')}")
    axes[0].set(xlabel="x (m)", ylabel="height (m)")
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(time_values, np.rad2deg(history["alpha"]), label="AoA (rig)")
    axes[1].plot(time_values, history["gamma"], label="air-relative gamma")
    axes[1].plot(time_values, history["implied_pitch"], label="implied virtual pitch")
    axes[1].axhline(15, color="gray", linestyle=":")
    axes[1].axhline(-15, color="gray", linestyle=":")
    axes[1].set(ylabel="angle (deg)")
    axes[1].legend()
    axes[1].grid(True)
    axes[2].plot(time_values, states[:, 2], label="horizontal speed")
    axes[2].plot(time_values, states[:, 3], label="vertical speed")
    axes[2].set(ylabel="speed (m/s)")
    axes[2].legend()
    axes[2].grid(True)
    axes[3].plot(time_values, history["fan_duty"])
    axes[3].set(xlabel="time (s)", ylabel="fan duty (%)")
    axes[3].grid(True)
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=DEFAULT_REPOSITORY)
    parser.add_argument(
        "--synthetic-polar",
        action="store_true",
        help="Use an analytic polar instead of the experimental calibration.",
    )
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--scenario", choices=("landing", "obstacles"), default="landing")
    parser.add_argument("--initial-speed", type=float, help="Override the obstacle course initial speed (m/s)")
    parser.add_argument("--fixed-fan-duty", type=float, help="Optional fixed fan command in percent; disables speed-to-duty feedback")
    parser.add_argument("--relative-fan", action="store_true", help="Use the original speed-linked fan in obstacle mode too")
    parser.add_argument("--verbose", action="store_true", help="Print timings at MPC updates")
    arguments = parser.parse_args()
    if arguments.initial_speed is not None and arguments.scenario != "obstacles":
        parser.error("--initial-speed is currently an obstacle-course option")
    if arguments.relative_fan and arguments.fixed_fan_duty is not None:
        parser.error("Choose either --relative-fan or --fixed-fan-duty")
    return arguments


if __name__ == "__main__":
    # arguments = parse_arguments()
    # course = ObstacleCourse() if arguments.scenario == "obstacles" else None
    
    
    arguments = parse_arguments()
    arguments.scenario= "obstacles"
    course = ObstacleCourse() 
    if arguments.initial_speed is not None:
        course = replace(course, initial_speed_m_s=arguments.initial_speed)
    if arguments.relative_fan and course is not None:
        course = replace(course, fixed_fan_duty_percent=None)
    simulation_history, simulation_target = run_simulation(
        arguments.repository, arguments.synthetic_polar, scenario=arguments.scenario,
        course=course, fixed_fan_duty_percent=arguments.fixed_fan_duty, verbose=arguments.verbose,
    )
    if not arguments.no_plot:
        plot_history(simulation_history, simulation_target)
