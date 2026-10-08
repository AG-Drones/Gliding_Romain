"""Independent plant checks and after-experiment twinning integration."""
import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator


@pytest.fixture(scope="module")
def simulation():
    folder = Path(__file__).resolve().parents[1] / "SIMULATION"
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location(
        "follow_lift_twin_test_target", folder / "run_followLiftRef_mpc_multiactions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Must neither load calibration nor launch a run.
    return module


@pytest.fixture(scope="module")
def polar_data():
    duty = np.linspace(30., 50., 5)
    angle = np.deg2rad(np.linspace(-15., 15., 13))
    x, z = angle[None, :]/np.deg2rad(15.), (duty[:, None]-40.)/10.
    return duty, angle, 45.+35.*x-2.*x*x+12.*z+5.*x*z+z*z


def original_step(state, pulse, parameters):
    """Oracle using the original script's physical constants and update order."""
    theta, rate, motor = np.asarray(state, dtype=float)
    a0, a1, b0, b1 = parameters
    step, interval = np.deg2rad(.225), .005
    motor_new = motor+pulse*step
    rate_new = rate+interval*(-a1*rate-a0*theta+b0*motor_new+b1*pulse*step/interval)
    return np.array([theta+interval*rate_new, rate_new, motor_new])


def test_explicit_twin_arguments_refresh_jit_without_changing_plant(simulation):
    wing = np.array([109.44**2, 2*.029*109.44, 109.44**2, -5.12])
    state, pulse = jnp.array([.04, .2, .025]), .8
    step = jax.jit(simulation.predict_dynamics_jax)
    unchanged_plant = simulation.plant_step(np.asarray(state), pulse, wing)
    baseline = np.asarray(step(state, pulse, jnp.asarray(wing)))
    for index, delta in [(0, 800.), (1, 3.), (2, -1200.), (3, 4.)]:
        candidate = wing.copy()
        candidate[index] += delta
        actual = np.asarray(step(state, pulse, jnp.asarray(candidate)))
        np.testing.assert_allclose(actual, original_step(state, pulse, candidate), rtol=2e-6, atol=1e-7)
        assert not np.allclose(actual[:2], baseline[:2])
        np.testing.assert_array_equal(simulation.plant_step(np.asarray(state), pulse, wing), unchanged_plant)
    evaluate = jax.jit(simulation.twin_lift_jax)
    x, z = .06/np.deg2rad(15.), .3
    features = np.array([1., x, x*x, z, x*z, z*z])
    first = np.array([45., 35., -2., 12., 5., 1.])
    second = first+np.array([3., 7., 2., -4., 1., .5])
    for coefficients in (first, second):
        np.testing.assert_allclose(evaluate(43., .06, jnp.asarray(coefficients)),
                                   features @ coefficients, rtol=2e-6)
    assert not np.isclose(evaluate(43., .06, first), evaluate(43., .06, second))


@pytest.fixture(scope="module")
def closed_loop(simulation, polar_data):
    return simulation.run_simulation(
        repetitions=2, duration=.8, horizon=.2, max_iterations=4,
        noise_lift=.2, noise_angle_deg=.01, polar_data=polar_data)


def test_real_mpc_uses_fixed_original_plant_and_aligned_sensor_logs(simulation, polar_data, closed_loop):
    result = closed_loop
    truth = np.array([109.44**2, 2*.029*109.44, 109.44**2, -5.12])
    np.testing.assert_array_equal(result["plant_wing"], truth)
    assert not result["plant_wing"].flags.writeable
    assert not np.allclose(result["initial_wing"], truth)
    assert simulation.w_alpha == .5 and result["config"]["fan_tau"] == 2.6
    assert len(result["runs"]) == 2
    force_oracle = RegularGridInterpolator(polar_data[:2], polar_data[2])
    for run in result["runs"]:
        assert run["outcome"] == "completed"
        np.testing.assert_allclose(np.diff(run["time"]), .005, atol=1e-12)
        np.testing.assert_allclose(np.diff(run["mpc_time"]), .2, atol=1e-12)
        assert np.max(np.abs(run["mpc_actions"][:, 0])) <= 20
        assert np.all((run["mpc_actions"][:, 1] >= 30) & (run["mpc_actions"][:, 1] <= 50))
        state, fan = np.zeros(3), 30.
        for k in range(len(run["time"])-1):
            state = original_step(state, run["pulse"][k], truth)
            fan += .005*(run["fan_command"][k]-fan)/2.6
            np.testing.assert_allclose([run["theta_true"][k+1], run["motor_angle"][k+1]],
                                       state[[0, 2]], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(run["effective_duty"][k+1], fan, atol=1e-12)
        points = np.column_stack((np.clip(run["effective_duty"], 30, 50),
                                  np.clip(run["theta_true"], polar_data[1][0], polar_data[1][-1])))
        np.testing.assert_allclose(run["lift_true"], force_oracle(points), rtol=2e-6, atol=1e-5)
        np.testing.assert_array_equal(run["force_t"], run["time"][::2])
        np.testing.assert_array_equal(run["force_lift"], run["lift_measured"][::2])
        np.testing.assert_array_equal(run["force_theta"], run["theta_measured"][::2])
        assert np.any(run["theta_measured"] != run["theta_true"])
        assert np.any(run["lift_measured"] != run["lift_true"])
        assert isinstance(run["wing_report"]["accepted"], bool)


def test_fits_use_measurements_after_each_run_and_next_mpc_gets_accepted_twin(
        simulation, polar_data, monkeypatch):
    solves, polar_calls, wing_calls = [], [], []

    def make_controller(*args, **kwargs):
        def solve(guess, state, current_time, effective, buffer, polar, wing):
            solves.append((np.asarray(polar).copy(), np.asarray(wing).copy()))
            return jnp.array([2., 42.]), jnp.array(1), jnp.array(1.)
        return solve

    def fit_polar(theta, duty, lift, previous):
        polar_calls.append((len(solves), theta.copy(), duty.copy(), lift.copy()))
        return previous+np.array([.1, .2, 0., 0., 0., 0.]), dict(accepted=True, reason="test update")

    def fit_wing(t, theta, motor_t, motor, previous, **options):
        wing_calls.append((len(solves), t.copy(), theta.copy(), motor_t.copy(), motor.copy(), options))
        return previous*np.array([.98, 1.02, .99, 1.01]), dict(accepted=True, reason="test update")

    monkeypatch.setattr(simulation, "make_controller", make_controller)
    monkeypatch.setattr(simulation, "fit_polar", fit_polar)
    monkeypatch.setattr(simulation, "fit_wing", fit_wing)
    result = simulation.run_simulation(repetitions=2, duration=.6, horizon=.2, polar_data=polar_data)
    assert [call[0] for call in polar_calls] == [4, 7]  # warmup + three solves per run
    assert [call[0] for call in wing_calls] == [4, 7]
    for index, run in enumerate(result["runs"]):
        np.testing.assert_array_equal(polar_calls[index][1], run["force_theta"])
        np.testing.assert_array_equal(polar_calls[index][2], run["force_duty"])
        np.testing.assert_array_equal(polar_calls[index][3], run["force_lift"])
        np.testing.assert_array_equal(wing_calls[index][1], run["time"])
        np.testing.assert_array_equal(wing_calls[index][2], run["theta_measured"])
        np.testing.assert_array_equal(wing_calls[index][3], run["motor_t"])
        np.testing.assert_array_equal(wing_calls[index][4], run["motor_event_angle"])
        assert wing_calls[index][5] == dict(model_dt=.005, integration="semi_implicit")
    for polar, wing in solves[4:]:
        np.testing.assert_allclose(polar, result["polar_history"][1], rtol=1e-6)
        np.testing.assert_allclose(wing, result["wing_history"][1], rtol=1e-6)
    other = simulation.run_simulation(repetitions=1, duration=.6, horizon=.2, update_twin=False,
        polar_data=polar_data, initial_wing=result["initial_wing"]*1.05,
        initial_polar=result["initial_polar"]*.8)
    for key in ("theta_true", "motor_angle", "lift_true", "effective_duty"):
        np.testing.assert_array_equal(other["runs"][0][key], result["runs"][0][key])
    assert len(polar_calls) == len(wing_calls) == 2
    np.testing.assert_array_equal(other["wing_history"][0], other["wing_history"][1])
