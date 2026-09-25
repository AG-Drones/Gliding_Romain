"""Checks for the reused force controller and actual-force MPC integration."""
import jax.numpy as jnp
import numpy as np
from gliding_mpc_lib import (AerodynamicModel,DroneDynamics,DroneParameters,
    FanArrayDynamics,FanParameters,SimulationParameters,ObstacleCourse)
from gliding_mpc_lib.mpc_lift import GlidingLiftMPC
from lift_lqr import LQRForceTracker,MOTOR_ANGLE_LIMIT_RAD
from run_gust_rejection import CascadedForceController,CONTROL_INTERVAL,MAX_PULSES_PER_DECISION
from gliding_mpc_lift_simulation import run_simulation,plot_lift_history


def make_tracker():
    sim = SimulationParameters()
    c = GlidingLiftMPC(DroneDynamics(DroneParameters(),sim),FanArrayDynamics(FanParameters(),sim),
        AerodynamicModel.synthetic(),sim,maximum_alpha_rad=MOTOR_ANGLE_LIMIT_RAD)
    return c,LQRForceTracker(c,c.weight_n)


def test_tracker_reuses_controller_and_converts_newtons_to_gram_force():
    c,tracker = make_tracker()
    assert isinstance(tracker.controller,CascadedForceController)
    assert tracker.controller.control_interval_s == c.simulation.model_dt_s
    assert np.max(np.abs(tracker.poles)) < 1.
    lift,_ = tracker._forces(tracker.wing_state[0],jnp.zeros(2))
    np.testing.assert_allclose(lift,c.weight_n,rtol=1e-5)


def test_reference_step_has_tracking_dynamics_and_uses_achieved_force():
    c,tracker = make_tracker()
    state = jnp.array([0.,10.,6.,0.])
    reference = c.weight_n+.05
    next_state,lift,drag,alpha,diagnostics = tracker.step(state,reference,jnp.zeros(2))
    assert abs(float(lift)-reference) > .01  # Not assigned instantaneously.
    expected = c.drone.step(state,lift,drag,jnp.zeros(2),c.fan_speed)
    np.testing.assert_allclose(next_state,expected)
    assert diagnostics['pulse'] in (-1,0,1)
    errors = []
    for _ in range(200):
        state,lift,drag,alpha,diagnostics = tracker.step(state,reference,jnp.zeros(2))
        errors.append(float(lift)-reference)
        assert diagnostics['pulse'] in (-1,0,1)
        np.testing.assert_allclose(tracker.controller.motor_angle_estimate,tracker.wing_state[2],atol=1e-10)
    # A single 0.225-degree step changes lift appreciably on this steep polar.
    # Assess settled bias and ripple relative to that physical force quantum.
    from run_gust_rejection import MOTOR_STEP_RAD
    alpha_ref = c.forces_from_lift(reference,jnp.zeros(2))[2]
    quantum = float(c.aerodynamics.forces(35.,alpha_ref+MOTOR_STEP_RAD)[0]
                    -c.aerodynamics.forces(35.,alpha_ref)[0])
    assert abs(np.mean(errors[-50:])) < .25*quantum
    assert np.sqrt(np.mean(np.square(errors[-50:]))) < quantum


def test_original_force_controller_defaults_are_unchanged():
    _,tracker = make_tracker()
    old = tracker.controller
    default = CascadedForceController(old.gain,old.scales,old.duty_grid,old.alpha_grid,
        old.lift_table,old.previous_nominal_trim)
    assert default.control_interval_s == CONTROL_INTERVAL
    assert default.max_pulses_per_decision == MAX_PULSES_PER_DECISION


def test_short_lqr_simulation_logs_actual_wing_and_force_tracking():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h,t,c = run_simulation('.',True,inner_loop='lqr',
        course=ObstacleCourse(maximum_vertical_speed_m_s=1.2),
        simulation=SimulationParameters(final_time_s=.2,control_interval_s=.05,horizon_s=.2))
    assert h['outcome'] == 'time_limit'
    assert len(h['pulse']) == len(h['time']) == 40
    assert np.isfinite(h['state']).all()
    assert np.isfinite(h['lift_tracking_rmse_n'])
    assert h['lift_tracking_rmse_n'] > 0
    assert set(h['pulse']).issubset({-1,0,1})
    for fig in plot_lift_history(h,t,show=False):
        fig.canvas.draw()
        plt.close(fig)


def test_wind_changes_force_measurement_at_fixed_wing_angle():
    c,tracker = make_tracker()
    angle = tracker.wing_state[0]
    calm = tracker._forces(angle,jnp.zeros(2))
    gust = tracker._forces(angle,jnp.array([1.,0.]))
    expected = c.aerodynamics.forces(33.,angle)
    np.testing.assert_allclose(gust,expected,rtol=1e-6)
    assert float(gust[0]) < float(calm[0])
    assert float(gust[1]) < float(calm[1])
    assert c.fixed_fan_duty_percent == 35.
