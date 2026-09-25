"""Regression checks for the experiment-oriented, independent facility flow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'SIMULATION'))
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gliding_mpc_simulation import build_models


def controller():
    return build_models('.', use_synthetic_polar=True)[-1]


def advance(mpc, velocity, wind, duty=35.0):
    state = jnp.array([0., 10., *velocity])
    result = mpc.advance_model(state, jnp.array([0.05, 0., 0.05]), jnp.asarray(duty),
                               mpc.fan.initial_history(duty), 0., jnp.asarray(wind))
    return result, (result[0][2:] - state[2:]) / mpc.simulation.model_dt_s


def test_virtual_velocity_does_not_change_flow_fan_loads_or_acceleration():
    mpc = controller()
    a, acc_a = advance(mpc, [6., -1.], [0.3, -0.2], duty=32.)
    b, acc_b = advance(mpc, [12., 3.], [0.3, -0.2], duty=32.)
    for index in (2, 3, 4, 5):
        np.testing.assert_allclose(a[index], b[index])
    np.testing.assert_allclose(acc_a, acc_b, atol=1e-4)
    assert 32. < float(a[2]) < 35.  # Retain finite fan response time.


def test_headwind_and_tailwind_change_polar_duty_without_changing_fan():
    mpc = controller()
    still, _ = advance(mpc, [6., 0.], [0., 0.])
    speed = float(mpc.fan.airspeed_from_duty(35.))
    for wx in (-1., 1.):
        gust, _ = advance(mpc, [6., 0.], [wx, 0.])
        np.testing.assert_allclose(gust[2], still[2])
        expected = mpc.aerodynamics.forces(35.-2.*wx,gust[1][0])
        np.testing.assert_allclose(jnp.array(gust[4:]),jnp.array(expected),rtol=1e-6)


def test_vertical_wind_changes_magnitude_and_direction():
    mpc = controller()
    still, acc_still = advance(mpc, [6., 0.], [0., 0.])
    gust, acc_gust = advance(mpc, [6., 0.], [0., 1.])
    assert float(gust[4]) > float(still[4])
    assert float(gust[5]) > float(still[5])
    assert not np.allclose(acc_still, acc_gust)
    speed, tangent, normal = mpc.relative_flow(35., jnp.array([0., 1.]))
    assert float(tangent[1]) < 0
    np.testing.assert_allclose(jnp.dot(tangent, normal), 0., atol=1e-7)


@pytest.mark.parametrize("scenario", ["landing", "obstacles"])
def test_out_of_calibration_flow_clamps_lookup_and_has_finite_derivatives(scenario):
    mpc = build_models(".", use_synthetic_polar=True, scenario=scenario)[-1]
    speed = mpc.fan.airspeed_from_duty(35.)
    wind = jnp.array([speed, 0.])
    result, _ = advance(mpc, [6., 0.], wind)
    np.testing.assert_allclose(jnp.array(result[4:]), jnp.array(mpc.aerodynamics.forces(30.,result[1][0])), atol=1e-7)
    gradient = jax.jacrev(lambda w: mpc.relative_flow(35., w)[0])(wind)
    assert np.isfinite(gradient).all()
    args = (jnp.array([0., 10., 6., 0.]), jnp.array([0.05, 0., 0.05]),
            jnp.asarray(35.), mpc.fan.initial_history(35.), jnp.asarray(0.),
            jnp.array([15., 7., 7., -0.5]), wind)
    value, gradient = jax.jit(jax.value_and_grad(mpc.cost))(mpc.initial_guess(), *args)
    assert np.isfinite(value) and np.isfinite(gradient).all()


def test_zero_wind_preserves_calibrated_loads():
    mpc = controller()
    result, _ = advance(mpc, [6., 0.], [0., 0.])
    expected = mpc.aerodynamics.forces(result[2], result[1][0])
    np.testing.assert_allclose(jnp.array(result[4:]), jnp.array(expected), rtol=1e-6)
