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
    SimulationParameters,
    WingActuatorDynamics,
    WingParameters,
)


def test_drone_free_fall_keeps_horizontal_speed():
    simulation = SimulationParameters(model_dt_s=0.01)
    drone = DroneDynamics(DroneParameters(mass_kg=1.0), simulation)
    state = drone.initial_state(0.0, 10.0, 8.0, 0.0)
    state_next = drone.step(
        state,
        lift_n=jnp.asarray(0.0),
        drag_n=jnp.asarray(0.0),
        wind_velocity=jnp.zeros(2),
        fan_speed_m_s=jnp.asarray(8.0),
    )
    np.testing.assert_allclose(float(state_next[2]), 8.0, atol=1.0e-6)
    np.testing.assert_allclose(
        float(state_next[3]), -0.01 * 9.80665, rtol=1.0e-6
    )


def test_lift_equal_to_weight_holds_altitude_in_horizontal_flight():
    simulation = SimulationParameters(model_dt_s=0.01)
    parameters = DroneParameters(mass_kg=1.0)
    drone = DroneDynamics(parameters, simulation)
    state = drone.initial_state(0.0, 10.0, 8.0, 0.0)
    state_next = drone.step(
        state,
        lift_n=jnp.asarray(parameters.gravity_m_s2),
        drag_n=jnp.asarray(0.0),
        wind_velocity=jnp.zeros(2),
        fan_speed_m_s=jnp.asarray(8.0),
    )
    np.testing.assert_allclose(float(state_next[1]), 10.0, atol=1.0e-6)
    np.testing.assert_allclose(float(state_next[3]), 0.0, atol=1.0e-6)


def test_facility_speed_and_fan_calibration_are_consistent():
    simulation = SimulationParameters(model_dt_s=0.01)
    drone = DroneDynamics(DroneParameters(), simulation)
    fan = FanArrayDynamics(FanParameters(), simulation)
    speed, _, _ = drone.relative_flow(jnp.asarray(10.0), jnp.zeros(2))
    np.testing.assert_allclose(float(speed), 10.0, atol=1.0e-6)
    np.testing.assert_allclose(float(fan.duty_from_airspeed(speed)), 40.0)
    np.testing.assert_allclose(float(fan.airspeed_from_duty(40.0)), speed)


def test_mpc_solves_a_short_synthetic_rollout():
    simulation = SimulationParameters(
        final_time_s=0.2,
        model_dt_s=0.005,
        control_interval_s=0.1,
        horizon_s=0.2,
    )
    drone = DroneDynamics(DroneParameters(), simulation)
    wing = WingActuatorDynamics(WingParameters(), simulation)
    fan = FanArrayDynamics(FanParameters(), simulation)
    controller = GlidingMPC(
        drone=drone,
        wing=wing,
        fan=fan,
        aerodynamics=AerodynamicModel.synthetic(),
        simulation=simulation,
        parameters=MPCParameters(maximum_iterations=2),
        weights=MPCWeights(),
    )
    drone_state = drone.initial_state(0.0, 10.0, 8.0, -0.3)
    fan_duty = fan.duty_from_airspeed(jnp.asarray(8.0))
    solution = controller.solve(
        initial_guess=controller.initial_guess(),
        drone_state=drone_state,
        wing_state=wing.initial_state(),
        fan_duty=fan_duty,
        fan_history=fan.initial_history(fan_duty),
        current_time=jnp.asarray(0.0),
        target_state=jnp.asarray([20.0, 0.0, 7.0, -0.5]),
        wind_estimate=jnp.zeros(2),
    )
    assert solution.pulse_counts.shape == (simulation.horizon_actions,)
    assert np.all(np.isfinite(np.asarray(solution.pulse_counts)))
    assert np.isfinite(float(solution.cost))
