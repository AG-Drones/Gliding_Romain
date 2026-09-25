"""Lift-input MPC contracts, independent of the pulse controller."""
from pathlib import Path
import ast
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gliding_mpc_lib import (AerodynamicModel, DroneDynamics, DroneParameters,
    FanArrayDynamics, FanParameters, SimulationParameters, ObstacleCourse)
from gliding_mpc_lib.mpc_lift import GlidingLiftMPC, LiftMPCParameters
from gliding_mpc_lift_simulation import run_simulation, plot_lift_history


def make_controller(polar=None, course=None):
    simulation = SimulationParameters(final_time_s=.2, horizon_s=.2, control_interval_s=.1)
    return GlidingLiftMPC(DroneDynamics(DroneParameters(), simulation),
        FanArrayDynamics(FanParameters(), simulation), polar or AerodynamicModel.synthetic(),
        simulation, course=course)


def test_lift_is_the_applied_force_and_drag_stays_on_the_polar():
    c = make_controller()
    state = jnp.asarray([0., 10., 6., 0.])
    wind = jnp.array([.5, -.2])
    lo, hi = c.lift_bounds(wind)
    for reference in np.linspace(float(lo), float(hi), 13):
        next_state, lift, drag, alpha = c.advance_model(state, reference, wind)
        speed, tangent, normal = c.relative_flow(wind)
        expected = c.aerodynamics.forces_in_wind(35., alpha, c.fan_speed, speed)
        np.testing.assert_allclose(lift, reference, atol=1e-6)
        np.testing.assert_allclose([lift, drag], expected, atol=1e-6)
        acceleration = (-drag*tangent+lift*normal)/c.drone.parameters.mass_kg+jnp.array([0., -9.80665])
        np.testing.assert_allclose(next_state[2:], state[2:]+c.simulation.model_dt_s*acceleration, atol=1e-6)


def test_force_saturation_and_warm_start_are_in_newtons():
    c = make_controller()
    wind = jnp.zeros(2)
    lo, hi = c.lift_bounds(wind)
    assert float(c.forces_from_lift(100., wind)[0]) == float(hi)
    assert float(c.forces_from_lift(-100., wind)[0]) == float(lo)
    np.testing.assert_allclose(c.initial_guess(wind), c.weight_n)
    np.testing.assert_allclose(c.shift_warm_start(jnp.array([.1,.2,.3])), [.15,.25,.3])


def test_nonmonotonic_polar_selects_connected_branch_without_sorting():
    angles = jnp.array([-.2,-.1,0.,.1,.2])
    lift = jnp.array([-.2,0.,.5,.3,.1])
    polar = AerodynamicModel(jnp.array([30.,50.]), angles,
                            jnp.stack([lift,lift]), jnp.ones((2,5))*.02)
    c = make_controller(polar)
    np.testing.assert_allclose(c.alpha_branch, [-.2,-.1,0.])
    assert float(c.forces_from_lift(.3,jnp.zeros(2))[2]) < 0.


@pytest.mark.parametrize('course', [None, ObstacleCourse()])
def test_solve_reduces_cost_and_returns_bounded_lift_and_compatible_drag(course):
    c = make_controller(course=course)
    wind = jnp.zeros(2)
    state = jnp.array([0., 10., 6., -.2])
    target = jnp.array([2., 9.8, 6., 0.])
    guess = c.initial_guess(wind)
    initial_cost = c.cost(guess, state, target, wind, c.weight_n)
    value, gradient = jax.jit(jax.value_and_grad(c.cost))(guess,state,target,wind,c.weight_n)
    assert np.isfinite(value) and np.isfinite(gradient).all()
    solution = c.solve(guess,state,target,wind,c.weight_n)
    lo, hi = c.lift_bounds(wind)
    assert solution.lift_references_n.shape == (c.number_actions,)
    assert np.isfinite(solution.cost) and np.isfinite(solution.error)
    assert float(solution.cost) < float(initial_cost)
    assert np.all(solution.lift_references_n >= lo) and np.all(solution.lift_references_n <= hi)
    for lift, drag in zip(solution.lift_references_n, solution.drag_references_n):
        np.testing.assert_allclose(drag,c.forces_from_lift(lift,wind)[1])


def test_short_closed_loop_and_plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h, target, _ = run_simulation('.', True, simulation=SimulationParameters(final_time_s=.2,horizon_s=.2,control_interval_s=.1))
    assert len(h['time']) == 40 and h['outcome'] == 'time_limit'
    assert h['force_units'] == 'N'
    assert np.isfinite(h['state']).all()
    assert len(h['lift_plan_n']) == 2
    np.testing.assert_allclose(h['lift'],h['lift_reference_n'],atol=1e-6)
    figures = plot_lift_history(h,target,show=False)
    for fig in figures:
        fig.canvas.draw()
        plt.close(fig)


def test_launchers_have_editable_settings_and_no_argument_parser_or_main_guard():
    folder = Path(__file__).resolve().parents[1]/'SIMULATION'
    for filename in ['run_gliding_mpc.py','run_gliding_mpc_lift.py']:
        source = (folder/filename).read_text()
        ast.parse(source)
        assert 'parse_arguments' not in source and '__main__' not in source
        assert 'SHOW_PLOTS = True' in source


def test_constrained_plan_respects_limits_without_changing_global_precision():
    c = make_controller(course=ObstacleCourse(maximum_vertical_speed_m_s=1.2))
    state = jnp.array([0.,10.,6.,-.7])
    wind = jnp.array([.4,.3])
    target = jnp.array([15.,8.7,6.,0.])
    precision_before = jax.config.x64_enabled
    solution = c.solve(c.initial_guess(wind),state,target,wind,c.weight_n)
    assert solution.converged
    assert solution.constraint_violation <= c.parameters.constraint_tolerance
    assert jax.config.x64_enabled == precision_before
    states, alphas = c.predict(solution.lift_references_n,state,jnp.zeros_like(wind))
    assert np.max(np.abs(states[:,3])) <= 1.0+1e-5
    _, tangent, _ = c.relative_flow(jnp.zeros_like(wind))
    gamma = jnp.arctan2(tangent[1],tangent[0])
    assert np.max(np.abs(alphas+gamma)) <= c.course.maximum_pitch_rad-c.parameters.angle_margin_rad+1e-5


def test_collision_constraint_checks_segments_between_model_samples():
    from gliding_mpc_lib import Obstacle
    c = make_controller(course=ObstacleCourse(obstacles=(Obstacle(.25,0.,.001),)))
    state = jnp.array([0.,10.,100.,0.])
    # Deliberately large speed: both sample endpoints clear the inflated circle,
    # but the first 0.005 s segment crosses its centre.
    lifts = c.initial_guess(jnp.zeros(2))
    states, _ = c.predict(lifts,state,jnp.zeros(2))
    centre = np.array([.25,10.])
    radius = .001+c.course.vehicle_radius_m+c.course.safety_margin_m
    assert np.linalg.norm(np.asarray(state[:2])-centre) > radius
    assert np.linalg.norm(np.asarray(states[0,:2])-centre) > radius
    residuals = c.constraint_residuals(lifts,state,jnp.zeros(2))
    assert float(jnp.min(residuals)) < 0.


def test_fast_replanning_does_not_expand_the_control_vector():
    sim = SimulationParameters(control_interval_s=.01)
    c = GlidingLiftMPC(DroneDynamics(DroneParameters(),sim),
        FanArrayDynamics(FanParameters(),sim),AerodynamicModel.synthetic(),sim)
    assert sim.horizon_actions == 150
    assert c.number_actions == 8
    assert c.initial_guess(jnp.zeros(2)).shape == (8,)
    np.testing.assert_allclose(c.shift_warm_start(jnp.array([.1,.2,.3])),[.105,.205,.3])


def test_solve_ignores_wind_but_plant_force_mapping_responds():
    c = make_controller(course=ObstacleCourse(maximum_vertical_speed_m_s=1.2))
    state = jnp.array([0.,10.,6.,0.])
    target = jnp.array([15.,8.7,6.,0.])
    guess = c.initial_guess(jnp.zeros(2))
    calm = c.solve(guess,state,target,jnp.zeros(2),c.weight_n)
    gust = c.solve(guess,state,target,jnp.array([1.,.5]),c.weight_n)
    np.testing.assert_array_equal(calm.lift_references_n,gust.lift_references_n)
    np.testing.assert_array_equal(calm.drag_references_n,gust.drag_references_n)
    assert calm.cost == gust.cost
