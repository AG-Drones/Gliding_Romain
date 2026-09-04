"""Example closed-loop simulation using the refactored gliding MPC."""

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from gliding_mpc import (
    AerodynamicModel,
    DroneDynamics,
    DroneParameters,
    FanArrayDynamics,
    FanParameters,
    GlidingMPC,
    MPCParameters,
    MPCWeights,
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


def build_models(repository, use_synthetic_polar=False):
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
    )
    return simulation, drone, wing, fan, aerodynamics, controller


def run_simulation(repository, use_synthetic_polar=False):
    simulation, drone, wing, fan, aerodynamics, controller = build_models(
        repository, use_synthetic_polar
    )
    target = TargetState(height_m=7, x_m=15.0)
    target_state = jnp.asarray(target.as_tuple(), dtype=jnp.float32)
    drone_state = drone.initial_state(
        x_m=0.0, height_m=10.0, vx_m_s=8.0, vertical_velocity_m_s=0
    )
    
    wing_state = jnp.zeros(3, dtype=jnp.float32)
    wing_state = wing_state.at[0].set(jnp.deg2rad(15))
    wing_state = wing_state.at[-1].set(jnp.deg2rad(15))
    #wing_state = wing.initial_state()

    initial_speed, _, _ = drone.relative_flow(
        drone_state, wind_field(drone_state, 0.0)
    )
    fan_duty = fan.duty_from_airspeed(initial_speed)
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
        "gamma": []
    }

    number_of_steps = int(round(simulation.final_time_s / simulation.model_dt_s))
    start = time.time()
    for model_step in range(number_of_steps):
        print(model_step,'/',number_of_steps)
        current_time = model_step * simulation.model_dt_s
        if model_step % simulation.control_stride == 0:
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
            print('MPC dt',time.time() - start_time_mpc)
            pending_pulses = int(
                np.clip(
                    np.round(float(solution.pulse_counts[0])),
                    controller.parameters.minimum_pulse_count,
                    controller.parameters.maximum_pulse_count,
                )
            )
            pulse_guess = controller.shift_warm_start(solution.pulse_counts)
            history["mpc_cost"].append(float(solution.cost))

        applied_pulse = int(np.clip(pending_pulses, -1, 1)) #
        pending_pulses -= applied_pulse
        wing_state = wing.step(wing_state, applied_pulse)
        actual_wind = wind_field(drone_state, current_time)
        relative_speed, tangent, _ = drone.relative_flow(drone_state, actual_wind)
        fan_command = fan.duty_from_airspeed(relative_speed)
        fan_duty, fan_history = fan.step(fan_command, fan_duty, fan_history)
        lift_n, drag_n = aerodynamics.forces(fan_duty, wing_state[0])
        drone_state = drone.step(drone_state, lift_n, drag_n, actual_wind)

        history["time"].append(current_time)
        history["state"].append(np.asarray(drone_state))
        history["alpha"].append(float(wing_state[0]))
        history["fan_duty"].append(float(fan_duty))
        history["lift"].append(float(lift_n))
        history["drag"].append(float(drag_n))
        history["wind"].append(np.asarray(actual_wind))
        history["pulse"].append(applied_pulse)
        history["gamma"].append(np.rad2deg(np.arctan2(tangent[1], tangent[0])))
        
        if float(drone_state[1]) <= target.height_m:
            break

    elapsed = time.time() - start
    final_state = np.asarray(drone_state)
    print(
        f"Completed {len(history['time'])} model steps in {elapsed:.2f} s. "
        f"Final position: x={final_state[0]:.2f} m, h={final_state[1]:.2f} m; "
        f"target x={target.x_m:.2f} m."
    )
    return history, target


def plot_history(history, target):
    

    states = np.asarray(history["state"])
    time_values = np.asarray(history["time"])
    fig, axes = plt.subplots(3, 1, figsize=(9, 8))
    axes[0].plot(states[:, 0], states[:, 1], label="glider")
    axes[0].scatter([target.x_m], [target.height_m], label="target")
    axes[0].set(xlabel="x (m)", ylabel="height (m)")
    axes[0].legend()
    axes[0].grid(True)
    axes[1].plot(time_values, np.rad2deg(history["alpha"]))
    axes[1].set(ylabel="angle of attack (deg)")
    axes[1].grid(True)
    axes[2].plot(time_values, history["fan_duty"])
    axes[2].set(xlabel="time (s)", ylabel="fan duty (%)")
    axes[2].grid(True)
    fig.tight_layout()
    plt.show()


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, default=DEFAULT_REPOSITORY)
    parser.add_argument(
        "--synthetic-polar",
        action="store_true",
        help="Use an analytic polar instead of the experimental calibration.",
    )
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()
    simulation_history, simulation_target = run_simulation(
        arguments.repository, arguments.synthetic_polar
    )
    if not arguments.no_plot:
        plot_history(simulation_history, simulation_target)
