"""Independent checks for fitting the original discretized simulation plant."""

from pathlib import Path
import sys

import numpy as np
import pytest

MPC_DIRECTORY = Path(__file__).resolve().parents[1] / "EXPERIMENT" / "followLift" / "MPC"
sys.path.insert(0, str(MPC_DIRECTORY))

from experiment_twin import fit_wing, predict_wing_discrete  # noqa: E402


def original_step_oracle(times, event_indices, motor, params, theta0=0.0, rate0=0.0):
    """Original state update, implemented without the fitted recurrence/filter."""
    dt = times[1]-times[0]
    a0, a1, b0, b1 = params
    theta, rate, position = float(theta0), float(rate0), float(motor[0])
    result = [theta]
    next_event = 1
    for index in range(1, len(times)):
        next_position = position
        while next_event < len(event_indices) and event_indices[next_event] <= index:
            next_position = motor[next_event]
            next_event += 1
        motor_rate = (next_position-position)/dt
        acceleration = -a1*rate-a0*theta+b0*next_position+b1*motor_rate
        rate = rate+dt*acceleration
        theta = theta+dt*rate
        position = next_position
        result.append(theta)
    return np.asarray(result)


def synthetic_record(seed=904):
    rng = np.random.default_rng(seed)
    times = np.arange(1601)*0.005
    event_indices = np.r_[0, np.arange(31, len(times), 47)]
    motor = np.deg2rad(np.r_[0, rng.uniform(-4.0, 4.0, len(event_indices)-1)])
    truth = np.array([109.44**2, 2*0.029*109.44, 109.44**2, -5.12])
    angle = original_step_oracle(times, event_indices, motor, truth)
    return times, event_indices, motor, angle, truth


@pytest.mark.parametrize("b1", [-5.12, 3.4])
def test_discrete_predictor_matches_original_update_with_nonzero_initial_state(b1):
    times = 3.7+np.arange(901)*0.005
    indices = np.array([0, 1, 19, 19, 25, 109, 231, 466, 670, 845])
    motor = np.deg2rad([3, 5, 6, 4, 2, 3, 7, 4, 1, 2])
    params = np.array([109.44**2, 2*0.029*109.44, 11100.0, b1])
    expected = original_step_oracle(times, indices, motor, params, 0.04, -0.2)
    predicted = predict_wing_discrete(times, times[indices], motor, params,
                                     theta0=0.04, rate0=-0.2)
    np.testing.assert_allclose(predicted, expected, atol=2e-13, rtol=2e-12)


def test_noisy_discrete_fit_improves_all_four_coefficients_and_new_prediction():
    times, indices, motor, angle, truth = synthetic_record()
    rng = np.random.default_rng(808)
    noise = rng.normal(0.0, np.deg2rad(0.005), len(angle))
    noise[0] = 0.0
    prior = truth*np.array([0.94, 1.30, 1.07, 0.65])
    updated, report = fit_wing(times, angle+noise+0.12, times[indices], motor-0.15,
                               prior, integration="semi_implicit")
    assert report["accepted"], report
    assert report["integration"] == "semi_implicit"
    assert np.all(np.abs(updated-truth) < np.abs(prior-truth))
    assert report["validation_rmse_after"] < 0.9*report["validation_rmse_before"]
    test_times, test_indices, test_motor, test_angle, _ = synthetic_record(seed=307)
    old = predict_wing_discrete(test_times, test_times[test_indices], test_motor, prior, 0.0)
    new = predict_wing_discrete(test_times, test_times[test_indices], test_motor, updated, 0.0)
    assert np.linalg.norm(new-test_angle) < 0.9*np.linalg.norm(old-test_angle)


def test_discrete_fit_true_model_has_no_continuous_discretization_bias():
    times, indices, motor, angle, truth = synthetic_record()
    updated, report = fit_wing(times, angle, times[indices], motor, truth,
                               integration="semi_implicit")
    assert not report["accepted"], report
    assert report["validation_rmse_before"] < 1e-12
    np.testing.assert_array_equal(updated, truth)


@pytest.mark.parametrize("fault", ["dropped_encoder", "jittered_encoder", "offgrid_motor"])
def test_discrete_fit_rejects_invalid_grid_and_preserves_prior(fault):
    times, indices, motor, angle, truth = synthetic_record()
    event_times = times[indices].copy()
    if fault == "dropped_encoder":
        times, angle = np.delete(times, 55), np.delete(angle, 55)
    elif fault == "jittered_encoder":
        times[55] += 0.0002
    else:
        event_times[4] += 0.0002
    updated, report = fit_wing(times, angle, event_times, motor, truth,
                               integration="semi_implicit")
    assert not report["accepted"], report
    assert "grid" in report["reason"], report
    assert report["integration"] == "semi_implicit"
    np.testing.assert_array_equal(updated, truth)


def test_unknown_integrator_is_reported_without_changing_prior():
    times, indices, motor, angle, truth = synthetic_record()
    updated, report = fit_wing(times, angle, times[indices], motor, truth,
                               integration="unsupported")
    assert not report["accepted"]
    np.testing.assert_array_equal(updated, truth)
