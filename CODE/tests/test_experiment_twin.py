"""Offline identification checks: no serial ports or bench hardware are opened."""

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy import signal


MPC_DIRECTORY = Path(__file__).resolve().parents[1] / "EXPERIMENT" / "followLift" / "MPC"
sys.path.insert(0, str(MPC_DIRECTORY))

from experiment_twin import (  # noqa: E402
    fit_polar,
    fit_wing,
    initial_polar,
    polar_features,
    predict_wing,
)


def polar_design(theta, duty):
    """Independent definition of the documented, normalized lift polynomial."""
    x, z = np.broadcast_arrays(np.asarray(theta) / np.deg2rad(15),
                               (np.asarray(duty) - 40.0) / 10.0)
    return np.stack([np.ones_like(x), x, x*x, z, x*z, z*z], axis=-1)


def polar_record(count=1600, seed=183):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(np.deg2rad(-14), np.deg2rad(14), count)
    duty = rng.uniform(31, 49, count)
    return theta, duty, rng


def test_polar_convention_broadcasting_and_calibration_initialization():
    theta = np.deg2rad(np.array([-15., -7., 0., 8., 15.]))
    duty = np.array([30., 35., 40., 45., 50.])
    coefficients = np.array([42., 22., -7., 12., 4., 1.5])
    expected = polar_design(theta[None, :], duty[:, None])
    np.testing.assert_allclose(polar_features(theta[None, :], duty[:, None]), expected)
    np.testing.assert_allclose(polar_features(0., 40.), [1., 0., 0., 0., 0., 0.])
    lift_table = expected @ coefficients
    np.testing.assert_allclose(initial_polar(theta, duty, lift_table), coefficients,
                               rtol=1e-10, atol=1e-10)


def test_polar_update_improves_all_six_coefficients_with_measurement_noise():
    theta, duty, rng = polar_record()
    truth = np.array([42., 22., -7., 12., 4., 1.5])
    prior = np.array([38., 17., -4., 8., 1., 0.2])
    prior_copy = prior.copy()
    lift = polar_design(theta, duty) @ truth + rng.normal(0., 0.1, len(theta))
    updated, report = fit_polar(theta, duty, lift, prior)
    assert report["accepted"], report
    np.testing.assert_array_equal(prior, prior_copy)
    assert np.all(np.abs(updated - truth) < np.abs(prior - truth))
    # Verify generalization on separate inputs, not only the fitting record.
    test_theta, test_duty, _ = polar_record(500, seed=431)
    design = polar_design(test_theta, test_duty)
    assert np.linalg.norm(design @ (updated - truth)) < 0.9 * np.linalg.norm(design @ (prior - truth))


@pytest.mark.parametrize("vary_angle,vary_duty", [(False, False), (True, False), (False, True)])
def test_unexcited_polar_preserves_prior(vary_angle, vary_duty):
    theta, duty, _ = polar_record()
    if not vary_angle:
        theta[:] = np.deg2rad(3.)
    if not vary_duty:
        duty[:] = 40.
    prior = np.array([42., 22., -7., 12., 4., 1.5])
    updated, report = fit_polar(theta, duty, polar_design(theta, duty) @ prior, prior)
    assert not report["accepted"], report
    assert report["reason"]
    np.testing.assert_array_equal(updated, prior)


def test_polar_chronological_validation_rejects_training_only_improvement():
    theta, duty, _ = polar_record()
    prior = np.array([42., 22., -7., 12., 4., 1.5])
    lift = polar_design(theta, duty) @ prior
    # A changing force bias is present in training and gone in the final holdout.
    # A fit to all rows would hide the regression on the most recent data.
    lift[:int(0.75 * len(lift))] += 8.
    updated, report = fit_polar(theta, duty, lift, prior)
    assert not report["accepted"], report
    np.testing.assert_array_equal(updated, prior)


@pytest.mark.parametrize("count", [0, 4, 20])
def test_short_polar_record_is_rejected_without_changing_prior(count):
    theta, duty, _ = polar_record(count)
    prior = np.array([42., 22., -7., 12., 4., 1.5])
    updated, report = fit_polar(theta, duty, polar_design(theta, duty) @ prior, prior)
    assert not report["accepted"], report
    np.testing.assert_array_equal(updated, prior)


def independent_wing_response(times, motor_times, motor_angles, parameters,
                              theta0=0., rate0=0.):
    """SciPy state-space oracle, avoiding differentiation of the stepped motor.

    The transformed state q = theta_dot - b1*m has no impulse at a motor
    step, so SciPy's exact zero-order-hold simulator provides an independent
    implementation of the continuous physical equation.
    """
    a0, a1, b0, b1 = parameters
    motor = np.asarray(motor_angles)[np.searchsorted(motor_times, times, side="right") - 1]
    system = signal.StateSpace([[0., 1.], [-a0, -a1]],
                               [[b1], [b0-a1*b1]], [[1., 0.]], [[0.]])
    _, angle, _ = signal.lsim(system, U=motor, T=times,
                             X0=[theta0, rate0-b1*motor[0]], interp=False)
    return angle


def wing_record(seed=319):
    rng = np.random.default_rng(seed)
    times = np.arange(3001) * .002
    motor_times = times[::80]
    motor_angles = rng.uniform(-.035, .035, len(motor_times))
    motor_angles[0] = 0.
    truth = np.array([105.**2, 9.45, .93*105.**2, -7.5])
    prior = np.array([109.44**2, 2*.029*109.44, 109.44**2, -5.12])
    angle = independent_wing_response(times, motor_times, motor_angles, truth)
    noise = rng.normal(0., np.deg2rad(.005), len(times))
    noise[0] = 0.
    return times, angle+noise, motor_times, motor_angles, truth, prior


@pytest.mark.parametrize("a1,b1", [(3., -2.), (18., -2.), (23., 2.)])
def test_wing_replay_matches_independent_continuous_zoh_oracle(a1, b1):
    # Includes under-, critically and over-damped plants, a nonzero initial
    # motor position, initial wing angle, initial rate and both b1 signs.
    times = np.arange(801) * .005
    motor_times = times[::20]
    motor = .04 + .03*np.sin(np.arange(len(motor_times))*1.37)
    parameters = np.array([81., a1, 75., b1])
    expected = independent_wing_response(times, motor_times, motor, parameters,
                                         theta0=.03, rate0=.2)
    actual = predict_wing(times, motor_times, motor, parameters, theta0=.03, rate0=.2)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-11)


def test_wing_update_improves_all_four_physical_coefficients_with_noise_and_trim():
    times, angle, motor_times, motor, truth, prior = wing_record()
    prior_copy = prior.copy()
    # Independent encoder and motor zeros must not alter perturbation dynamics.
    updated, report = fit_wing(times, angle+np.deg2rad(4), motor_times,
                               motor+np.deg2rad(-6), prior)
    assert report["accepted"], report
    np.testing.assert_array_equal(prior, prior_copy)
    assert np.all(np.abs(updated-truth) < np.abs(prior-truth)), (updated, truth, prior)
    assert report["validation_rmse_after"] < .99*report["validation_rmse_before"]
    # A separate sequence checks that improvement transfers beyond the fit run.
    test_times, _, test_motor_times, test_motor, _, _ = wing_record(seed=897)
    expected = independent_wing_response(test_times, test_motor_times, test_motor, truth)
    before = independent_wing_response(test_times, test_motor_times, test_motor, prior)
    after = independent_wing_response(test_times, test_motor_times, test_motor, updated)
    assert np.linalg.norm(after-expected) < np.linalg.norm(before-expected)


def test_wing_chronological_validation_rejects_training_only_improvement():
    times, _, motor_times, motor, truth, prior = wing_record()
    angle = independent_wing_response(times, motor_times, motor, truth)
    tail = independent_wing_response(times, motor_times, motor, prior)
    split = int(.75 * len(times))
    # Model mismatch disappears in the last quarter of the run; accepting the
    # training fit would make prediction on that recent holdout worse.
    angle[split:] = tail[split:]
    updated, report = fit_wing(times, angle, motor_times, motor, prior)
    assert not report["accepted"], report
    assert "held-out" in report["reason"], report
    np.testing.assert_array_equal(updated, prior)


def test_continuous_wing_fit_is_rejected_when_mpc_time_step_is_unstable():
    times, angle, motor_times, motor, _, prior = wing_record()
    # The physical fit is stable, but a 30 ms semi-implicit MPC step is too
    # large for this wing. Continuous fit quality alone cannot authorize it.
    updated, report = fit_wing(times, angle, motor_times, motor, prior, model_dt=.03)
    assert not report["accepted"], report
    assert "unstable" in report["reason"], report
    np.testing.assert_array_equal(updated, prior)


def test_encoder_gap_cannot_be_hidden_by_a_fast_median_sample_period():
    times, angle, motor_times, motor, _, prior = wing_record()
    retained = (times < 2.) | (times > 2.04)
    updated, report = fit_wing(times[retained], angle[retained], motor_times, motor, prior)
    assert not report["accepted"], report
    assert "gaps" in report["reason"], report
    np.testing.assert_array_equal(updated, prior)


def test_slow_control_loop_encoder_samples_cannot_identify_wing_dynamics():
    times = np.arange(150) * .2  # 5 Hz loop averages cannot resolve a 17 Hz wing.
    motor_times = times.copy()
    motor = .02*np.sin(times)
    prior = np.array([109.44**2, 2*.029*109.44, 109.44**2, -5.12])
    angle = independent_wing_response(times, motor_times, motor, prior)
    updated, report = fit_wing(times, angle, motor_times, motor, prior)
    assert not report["accepted"], report
    assert "slow" in report["reason"], report
    np.testing.assert_array_equal(updated, prior)


@pytest.mark.parametrize("count,excitation", [(60, .02), (501, 0.), (501, 1e-5)])
def test_short_or_unexcited_wing_record_preserves_prior(count, excitation):
    times = np.arange(count)*.002
    motor_times = times[::20]
    motor = excitation*np.sin(np.arange(len(motor_times)))
    prior = np.array([109.44**2, 2*.029*109.44, 109.44**2, -5.12])
    angle = independent_wing_response(times, motor_times, motor, prior)
    updated, report = fit_wing(times, angle, motor_times, motor, prior)
    assert not report["accepted"], report
    assert report["reason"]
    np.testing.assert_array_equal(updated, prior)
