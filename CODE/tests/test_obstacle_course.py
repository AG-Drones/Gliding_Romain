from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gliding_mpc_lib import (
    AerodynamicModel, DroneDynamics, DroneParameters, FanArrayDynamics,
    FanParameters, GlidingMPC, MPCParameters, MPCWeights, Obstacle,
    ObstacleCourse, SimulationParameters, WingActuatorDynamics, WingParameters,
)
from gliding_mpc_simulation import build_models, run_simulation, trimmed_wing_state


def make_controller(course=None, fixed_duty=None):
    simulation = SimulationParameters(model_dt_s=0.005, control_interval_s=0.05, horizon_s=0.1)
    drone = DroneDynamics(DroneParameters(), simulation)
    wing = WingActuatorDynamics(WingParameters(), simulation)
    fan = FanArrayDynamics(FanParameters(), simulation)
    return GlidingMPC(drone, wing, fan, AerodynamicModel.synthetic(), simulation,
                      MPCParameters(maximum_iterations=2), MPCWeights(),
                      course=course, fixed_fan_duty_percent=fixed_duty)


def test_reference_fits_corridor_and_clears_all_obstacles():
    course = ObstacleCourse()
    xs = jnp.linspace(0, course.finish_x_m, 2001)
    heights, rates = jax.vmap(course.reference)(xs, jnp.full_like(xs, course.initial_speed_m_s))
    assert np.isfinite(rates).all()
    assert float(heights.min()) > course.minimum_height_m + course.vehicle_radius_m
    assert float(heights.max()) < course.maximum_height_m - course.vehicle_radius_m
    for obstacle in course.obstacles:
        distances = np.hypot(np.asarray(xs) - obstacle.x_m,
                             np.asarray(heights) - course.initial_height_m - obstacle.height_offset_m)
        assert distances.min() > obstacle.radius_m + course.vehicle_radius_m + course.safety_margin_m
    for x, offset in course.reference_points:
        height, rate = course.reference(jnp.asarray(x), jnp.asarray(3.0))
        np.testing.assert_allclose(height, course.initial_height_m + offset)
        np.testing.assert_allclose(rate, 0, atol=1e-6)


def test_corridor_is_relative_to_start_and_reference_is_spatial():
    course = ObstacleCourse(initial_height_m=20)
    assert course.minimum_height_m == 18
    assert course.maximum_height_m == 22
    height1, rate1 = course.reference(4.0, 2.0)
    height2, rate2 = course.reference(4.0, 4.0)
    np.testing.assert_allclose(height1, height2)
    np.testing.assert_allclose(rate2, 2 * rate1)


def test_collision_detection_includes_vehicle_size_and_swept_segment():
    course = ObstacleCourse()
    o = course.obstacles[0]
    h = course.initial_height_m + o.height_offset_m
    assert course.segment_outcome([o.x_m - 1, h, 6, 0], [o.x_m + 1, h, 6, 0]) == "collision"
    assert course.segment_outcome([o.x_m - 1, h + 0.5, 6, 0], [o.x_m + 1, h + 0.5, 6, 0]) is None
    assert course.segment_outcome([14, 9, 4, 0], [15.1, 9, 4, 0]) == "finished"
    assert course.segment_outcome([0, 10, 6, 0], [1, 7.9, 6, 0]) == "corridor_exit"
    # Crossing the old landing height is not a landing event in this mode.
    assert course.segment_outcome([0, 9, 6, 0], [1, 8.6, 6, 0]) is None


def test_course_cost_penalizes_obstacles_and_angles_not_only_height():
    course = ObstacleCourse()
    limit = WingParameters().maximum_alpha_rad
    o = course.obstacles[0]
    h, _ = course.reference(o.x_m, 6.0)
    safe = jnp.asarray([o.x_m, h, 6, 0])
    inside = safe.at[1].set(course.initial_height_m + o.height_offset_m)
    baseline = course.safety_cost(safe, 0.05, 0.0, limit)
    assert float(course.safety_cost(inside, 0.05, 0.0, limit)) > float(baseline)
    assert float(course.safety_cost(safe, 0.5, 0.0, limit)) > float(baseline)
    assert float(course.safety_cost(safe, 0.05, 0.4, limit)) > float(baseline)
    assert float(course.safety_cost(safe.at[3].set(-3), 0.05, 0.0, limit)) > float(baseline)


def test_course_cost_is_jittable_differentiable_and_not_a_fixed_target_cost():
    controller = make_controller(ObstacleCourse())
    state = jnp.asarray([1.0, 9.9, 6.0, -0.1])
    duty = jnp.asarray(32.0)
    wing_state = trimmed_wing_state(controller.aerodynamics, duty, controller.wing, controller.drone)
    args = (state, wing_state, duty, controller.fan.initial_history(duty), jnp.asarray(0.),
            jnp.asarray([15, 8.7, 6, 0]), jnp.zeros(2))
    cost, gradient = jax.jit(jax.value_and_grad(controller.cost))(controller.initial_guess(), *args)
    assert np.isfinite(cost)
    assert np.isfinite(gradient).all()
    near = controller._terminal_cost(state, jnp.asarray([15, 8.7, 6, 0]))
    far = controller._terminal_cost(state, jnp.asarray([100, 0, 0, 0]))
    np.testing.assert_allclose(near, far)


def test_fan_never_follows_drone_speed():
    for fixed in (None, 35.0):
        controller = make_controller(fixed_duty=fixed)
        duty = jnp.asarray(35.0)
        values = []
        for speed in (6.0, 12.0):
            result = controller.advance_model(jnp.asarray([0, 10, speed, 0]),
                                              controller.wing.initial_state(), duty,
                                              controller.fan.initial_history(duty), 0.0, jnp.zeros(2))
            values.append(float(result[2]))
        np.testing.assert_allclose(values, 35.0)


def test_default_builder_and_unreachable_trim_fallback():
    *_, controller = build_models(".", use_synthetic_polar=True)
    assert controller.course is None
    assert controller.fixed_fan_duty_percent == 35.0
    state = jnp.asarray([0, 10, 6, 0])
    assert float(controller._terminal_cost(state, state)) == 0
    assert float(controller._terminal_cost(state, state.at[0].set(10))) > 0
    heavy_drone = replace(controller.drone, parameters=DroneParameters(mass_kg=100))
    fallback = trimmed_wing_state(controller.aerodynamics, 32.0, controller.wing, heavy_drone)
    np.testing.assert_allclose(fallback[0], controller.wing.parameters.maximum_alpha_rad)


def test_course_builder_defaults_to_independent_fan():
    *_, fixed = build_models(".", True, scenario="obstacles")
    *_, relative = build_models(".", True, scenario="obstacles",
                                course=ObstacleCourse(fixed_fan_duty_percent=None))
    assert fixed.fixed_fan_duty_percent == 35.0
    assert relative.fixed_fan_duty_percent == 35.0


def test_plant_uses_lagged_fan_speed_for_wind_loads_and_direction():
    controller = make_controller()
    state = jnp.asarray([0., 10., 8., -0.3])
    wing = jnp.asarray([0.1, 0.0, 0.1])
    duty = jnp.asarray(35.)
    history = controller.fan.initial_history(duty)
    wind = jnp.asarray([0.3, -0.1])
    wing_next = controller.wing.step(wing, 1.0)
    duty_next, history_next = controller.fan.step(jnp.asarray(35.), duty, history)
    fan_speed = controller.fan.airspeed_from_duty(duty_next)
    speed, _, _ = controller.drone.relative_flow(fan_speed, wind)
    lift, drag = controller.aerodynamics.forces_in_wind(duty_next, wing_next[0], fan_speed, speed)
    state_next = controller.drone.step(state, lift, drag, wind, fan_speed)
    result = controller.advance_model(state, wing, duty, history, 1.0, wind)
    for expected, actual in zip((state_next, wing_next, duty_next, history_next, lift, drag), result):
        np.testing.assert_allclose(actual, expected, atol=1e-7)


@pytest.mark.parametrize("kwargs", [
    {"initial_speed_m_s": 0}, {"height_half_range_m": 0},
    {"reference_points": ((0, 0), (0, 1))},
    {"obstacles": (Obstacle(3, 0, -1),)},
    {"reference_points": ((0, 0), (3, 4))},
])
def test_invalid_course_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ObstacleCourse(**kwargs)


def test_synthetic_course_stops_on_forward_speed_loss_without_solver_failure():
    history, _ = run_simulation(".", use_synthetic_polar=True, scenario="obstacles")
    # With facility-fixed force axes, descent cannot replenish forward speed.
    assert history["outcome"] == "no_forward_motion"
    assert np.isfinite(history["mpc_cost"]).all()
    assert history["state"][-1][0] < history["course"].finish_x_m
    assert history["state"][-1][2] <= 0.0
    states = np.asarray(history["state"])
    assert np.isfinite(states).all()
    assert states[:, 1].min() > history["course"].minimum_height_m
    assert states[:, 1].max() < history["course"].maximum_height_m
    assert np.max(np.abs(states[:, 3])) <= history["course"].maximum_vertical_speed_m_s + 1e-4
    assert np.max(np.abs(history["alpha"])) <= WingParameters().maximum_alpha_rad + 1e-4
    assert np.max(np.abs(history["gamma"])) <= 15.01
    assert np.max(np.abs(history["implied_pitch"])) <= 15.01
    np.testing.assert_allclose(history["fan_duty"], 35.0)
