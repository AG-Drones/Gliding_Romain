"""Small, hardware-free batch estimators used between follow-lift experiments.

Angles are radians, time seconds, fan duty percent and lift in the calibration's
force units (gram-force on this bench). The lift surface is an empirical bench
polar, not a nondimensional aerodynamic CL law.
Every rejected fit returns the previous coefficients unchanged.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter


def polar_features(theta, duty):
    """Return [..., 6] features [1, x, x², z, xz, z²] (radians, percent)."""
    x, z = np.broadcast_arrays(np.asarray(theta) / np.deg2rad(15.0),
                               (np.asarray(duty) - 40.0) / 10.0)
    return np.stack((np.ones_like(x), x, x*x, z, x*z, z*z), axis=-1)


def initial_polar(theta_grid, duty_grid, lift_table):
    """Compress the prior table (n_duty, n_theta), using only ±15° pitch."""
    theta, duty, table = map(np.asarray, (theta_grid, duty_grid, lift_table))
    if theta.ndim != 1 or duty.ndim != 1 or table.shape != (len(duty), len(theta)):
        raise ValueError("lift_table must have shape (n_duty, n_theta)")
    selected = np.abs(theta) <= np.deg2rad(15.0) + 1e-10
    design = polar_features(theta[selected][None, :], duty[:, None]).reshape(-1, 6)
    target = table[:, selected].ravel()
    if not np.all(np.isfinite(design)) or not np.all(np.isfinite(target)):
        raise ValueError("prior polar contains nonfinite data")
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank < 6:
        raise ValueError("prior polar needs independent pitch and duty variation")
    return coefficients


def _reject(previous, reason, **metrics):
    return np.asarray(previous, dtype=float).copy(), dict(accepted=False, reason=reason, **metrics)


def _condition(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    return float(singular[0] / singular[-1]) if singular[-1] > 1e-12 else float("inf")


def _rmse(values):
    return float(np.sqrt(np.mean(np.square(values))))


def fit_polar(theta, duty, lift, previous):
    """Ridge fit of six lift coefficients, with a chronological 25% holdout.

    Use time-aligned, tare-corrected lift and effective (lagged) fan duty. A
    quarter of a proposed change is applied only if holdout RMSE improves 1%.
    """
    prior = np.asarray(previous, dtype=float)
    try:
        angle, fan, target = [np.asarray(v, dtype=float) for v in (theta, duty, lift)]
        if prior.shape != (6,) or any(v.ndim != 1 for v in (angle, fan, target)):
            return _reject(prior, "invalid shapes")
        if len(angle) != len(fan) or len(angle) != len(target):
            return _reject(prior, "unaligned samples")
        if not all(np.all(np.isfinite(v)) for v in (prior, angle, fan, target)):
            return _reject(prior, "nonfinite data")
        if len(angle) < 30:
            return _reject(prior, "need at least 30 force samples", n_samples=len(angle))
        if np.max(np.abs(angle)) > np.deg2rad(15.1) or np.min(fan) < 30 or np.max(fan) > 50:
            return _reject(prior, "samples outside the polar operating envelope")
        n_train = int(0.75 * len(angle))
        if np.ptp(angle[:n_train]) < np.deg2rad(2) or np.ptp(fan[:n_train]) < 2:
            return _reject(prior, "insufficient pitch or fan excitation")
        design = polar_features(angle, fan)
        train, valid = design[:n_train], design[n_train:]
        condition = _condition(train)
        if not np.isfinite(condition) or condition > 1e4:
            return _reject(prior, "polar features are not independently excited")
        ridge = np.sqrt(0.01 * n_train)
        proposed = np.linalg.lstsq(np.vstack((train, ridge*np.eye(6))),
                                  np.r_[target[:n_train], ridge*prior], rcond=None)[0]
        blend = 0.25
        change = np.max(np.abs(design @ (proposed-prior)))
        limit = max(5.0, 0.25*np.ptp(target))  # gram-force, matching bench calibration
        if change > 0:
            blend = min(blend, limit/change)
        updated = prior + blend*(proposed-prior)
        old_error = _rmse(valid @ prior-target[n_train:])
        new_error = _rmse(valid @ updated-target[n_train:])
        metrics = dict(n_samples=len(angle), n_train=n_train, condition=condition,
                       validation_rmse_before=old_error, validation_rmse_after=new_error,
                       blend=float(blend))
        if new_error >= 0.99*old_error or old_error < 1e-8:
            return _reject(prior, "held-out lift prediction did not improve by 1%", **metrics)
        return updated, dict(accepted=True, reason="validated lift update", **metrics)
    except (ValueError, TypeError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return _reject(prior, "invalid polar data: " + str(exc))


def _transition(lag, a0, a1):
    """First row of exp([[0,1],[-a0,-a1]]*lag), stable for all damping."""
    half = a1/2.0
    discriminant = half*half-a0
    if abs(discriminant) < 1e-10*max(a0, half*half, 1.0):
        decay = np.exp(-half*lag)
        return decay*(1+half*lag), decay*lag
    if discriminant < 0:
        frequency = np.sqrt(-discriminant)
        decay = np.exp(-half*lag)
        sine = np.sin(frequency*lag)/frequency
        return decay*(np.cos(frequency*lag)+half*sine), decay*sine
    root = np.sqrt(discriminant)
    slow, fast = np.exp((-half+root)*lag), np.exp((-half-root)*lag)
    e12 = (slow-fast)/(2*root)
    return (slow+fast)/2+half*e12, e12


def predict_wing(encoder_t, motor_t, motor_angle, params, theta0, rate0=0.0):
    """Exact continuous output for ZOH motor events, at irregular sample times.

    params = [a0, a1, b0, b1] in theta''+a1 theta'+a0 theta=b0 m+b1 m'.
    A motor jump Δm causes the velocity jump b1 Δm. theta0/rate0 apply at
    encoder_t[0], after any event at that instant. The first motor value must
    be known by that instant. Subsequent motor events may share a timestamp.
    """
    sample, event, motor, parameters = [np.asarray(v, dtype=float)
                                       for v in (encoder_t, motor_t, motor_angle, params)]
    if any(v.ndim != 1 for v in (sample, event, motor)) or parameters.shape != (4,):
        raise ValueError("invalid wing input shapes")
    if len(sample) == 0 or len(event) == 0 or len(event) != len(motor):
        raise ValueError("empty or unaligned wing inputs")
    if not all(np.all(np.isfinite(v)) for v in (sample, event, motor, parameters)):
        raise ValueError("nonfinite wing input")
    if np.any(np.diff(sample) <= 0) or np.any(np.diff(event) < 0) or event[0] > sample[0]:
        raise ValueError("timestamps must be ordered and initial motor state known")
    a0, a1, b0, b1 = parameters
    if a0 <= 0 or a1 <= 0 or not np.isfinite(theta0+rate0):
        raise ValueError("a0 and a1 must be positive and initial state finite")
    initial_index = np.searchsorted(event, sample[0], side="right")-1
    e11, e12 = _transition(sample-sample[0], a0, a1)
    prediction = theta0*e11 + rate0*e12 + (b0/a0)*motor[initial_index]*(1-e11)
    for index in range(initial_index+1, len(event)):
        mask = sample >= event[index]
        if not np.any(mask):
            break
        e11, e12 = _transition(sample[mask]-event[index], a0, a1)
        prediction[mask] += (motor[index]-motor[index-1])*((b0/a0)*(1-e11)+b1*e12)
    return prediction


def predict_wing_discrete(encoder_t, motor_t, motor_angle, params, theta0,
                          rate0=0.0, dt=0.005):
    """Replay the MPC's semi-implicit Euler wing model on its uniform grid.

    Units and parameter order match ``predict_wing``. A motor event is stamped
    at the END of the step in which it is executed. Encoder samples must cover
    every ``dt`` step; events must lie on the same grid. Initial theta/rate and
    motor position apply at the first sample, before subsequent steps.
    """
    sample, event, motor, parameters = [np.asarray(v, dtype=float)
                                       for v in (encoder_t, motor_t, motor_angle, params)]
    if any(v.ndim != 1 for v in (sample, event, motor)) or parameters.shape != (4,):
        raise ValueError("invalid wing input shapes")
    if len(sample) == 0 or len(event) == 0 or len(event) != len(motor):
        raise ValueError("empty or unaligned wing inputs")
    if not all(np.all(np.isfinite(v)) for v in (sample, event, motor, parameters, theta0, rate0, dt)):
        raise ValueError("nonfinite wing input")
    if dt <= 0 or np.any(np.diff(event) < 0):
        raise ValueError("dt must be positive and motor events ordered")
    if not np.allclose(np.diff(sample), dt, rtol=1e-6, atol=1e-9):
        raise ValueError("semi_implicit replay requires every uniform encoder grid sample")
    event_steps = np.rint((event-sample[0])/dt)
    if not np.allclose(event-sample[0], event_steps*dt, rtol=0, atol=max(1e-9, dt*1e-6)):
        raise ValueError("motor events must lie on the semi_implicit encoder grid")
    if event_steps[0] > 0:
        raise ValueError("initial motor state is missing")
    a0, a1, b0, b1 = parameters
    if a0 <= 0 or a1 <= 0:
        raise ValueError("a0 and a1 must be positive")
    if len(sample) == 1:
        return np.array([theta0], dtype=float)
    positions = motor[np.searchsorted(event_steps, np.arange(len(sample)), side="right")-1]
    coefficient_a, coefficient_b = 2-a1*dt-a0*dt*dt, 1-a1*dt
    forcing = b0*dt*dt*positions[1:] + b1*dt*np.diff(positions)
    previous_angle = theta0-dt*rate0
    state = [coefficient_a*theta0-coefficient_b*previous_angle, -coefficient_b*theta0]
    following, _ = lfilter([1.0], [1.0, -coefficient_a, coefficient_b], forcing, zi=state)
    return np.r_[theta0, following]


def _mpc_stable(params, dt):
    a0, a1 = params[:2]
    matrix = np.array([[1-a0*dt*dt, dt*(1-a1*dt)], [-a0*dt, 1-a1*dt]])
    return bool(np.max(np.abs(np.linalg.eigvals(matrix))) < 1.0)


def fit_wing(encoder_t, theta, motor_t, motor_angle, previous, model_dt=0.005,
             *, integration="continuous"):
    """Fit four physical coefficients without differentiating encoder angles.

    Angles and motor positions are baseline-subtracted at the settled run
    start; the model describes perturbations about that trim. An initial
    angular velocity is fitted as a nuisance variable. High-rate raw encoder
    samples and timestamped motor increments are required, not loop averages.
    ``integration='continuous'`` fits physical bench data (the default).
    ``integration='semi_implicit'`` fits a simulated plant stepped at model_dt;
    all encoder samples and end-of-step motor events must share that grid.
    """
    prior = np.asarray(previous, dtype=float)

    def reject(reason, **metrics):
        return _reject(prior, reason, integration=integration, **metrics)

    try:
        if integration not in ("continuous", "semi_implicit"):
            return reject("integration must be continuous or semi_implicit")

        def predict(times, events, angles, parameters, theta0, rate0=0.0):
            if integration == "semi_implicit":
                return predict_wing_discrete(times, events, angles, parameters,
                                              theta0, rate0, dt=model_dt)
            return predict_wing(times, events, angles, parameters, theta0, rate0)

        sample, angle, event, motor = [np.asarray(v, dtype=float)
                                       for v in (encoder_t, theta, motor_t, motor_angle)]
        if prior.shape != (4,) or any(v.ndim != 1 for v in (sample, angle, event, motor)):
            return reject("invalid shapes")
        if len(sample) != len(angle) or len(event) != len(motor) or len(event) == 0:
            return reject("unaligned samples")
        if not all(np.all(np.isfinite(v)) for v in (prior, sample, angle, event, motor)):
            return reject("nonfinite data")
        if len(sample) < 120 or sample[-1]-sample[0] < 0.5:
            return reject("need at least 120 encoder samples over 0.5 s")
        if np.any(prior[:3] <= 0) or model_dt <= 0 or not np.isfinite(model_dt):
            return reject("invalid prior or MPC time step")
        gaps = np.diff(sample)
        frequency = np.sqrt(prior[0])/(2*np.pi)
        if (np.any(gaps <= 0) or np.median(gaps) > 1/(8*frequency)
                or np.max(gaps) > 1/(4*frequency)):
            return reject("encoder samples too slow or contain long gaps",
                           median_sample_dt=float(np.median(gaps)), max_sample_dt=float(np.max(gaps)))
        if np.any(np.diff(event) < 0) or event[0] > sample[0]:
            return reject("motor event timing or initial state is missing")
        n_train = int(0.75*len(sample))
        initial_index = np.searchsorted(event, sample[0], side="right")-1
        motor = motor-motor[initial_index]
        target = angle-angle[0]
        active = (event >= sample[0]) & (event <= sample[n_train-1])
        if np.sum(active) < 5 or np.ptp(motor[active]) < np.deg2rad(0.5):
            return reject("insufficient motor excitation during training")
        if np.ptp(target[:n_train]) < np.deg2rad(0.2):
            return reject("insufficient wing motion")
        scale = np.r_[prior[:3], max(abs(prior[3]), 5.0)]
        noise_scale = max(np.std(target[:n_train]), np.deg2rad(0.1))
        rate_scale = max(1.0, np.ptp(target[:n_train])*np.sqrt(prior[0]))
        q_prior = prior/scale
        b1_bound = max(15.0, 3*abs(prior[3]))/scale[3]
        lower, upper = np.r_[0.5, 0.25, 0.5, -b1_bound, -2], np.r_[1.5, 3, 1.5, b1_bound, 2]

        def replay(q, times=sample[:n_train]):
            return predict(times, event, motor, q[:4]*scale, 0.0, q[4]*rate_scale)

        def residual(q):
            data = (replay(q)-target[:n_train])/(noise_scale*np.sqrt(n_train))
            return np.r_[data, 0.03*(q[:4]-q_prior)]

        result = least_squares(residual, np.r_[q_prior, 0.0], bounds=(lower, upper),
                               max_nfev=100, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        if not result.success or not np.all(np.isfinite(result.x)):
            return reject("wing optimizer did not converge")
        # Check identifiability from data only; remove initial-rate nuisance.
        jacobian = result.jac[:n_train, :4].copy()
        nuisance = result.jac[:n_train, 4]
        if nuisance @ nuisance > 1e-16:
            jacobian -= np.outer(nuisance, nuisance @ jacobian)/(nuisance @ nuisance)
        condition = _condition(jacobian)
        if not np.isfinite(condition) or condition > 1e5:
            return reject("wing coefficients are not independently observable")
        updated = prior + 0.25*(result.x[:4]*scale-prior)
        if not _mpc_stable(updated, model_dt):
            return reject("candidate is unstable in the MPC time discretization")

        def prediction_with_fitted_rate(parameters):
            zero = predict(sample, event, motor, parameters, 0.0)
            if integration == "semi_implicit":
                response = predict(sample, event, motor, parameters, 0.0, 1.0)-zero
            else:
                _, response = _transition(sample-sample[0], parameters[0], parameters[1])
            rate = float(response[:n_train] @ (target[:n_train]-zero[:n_train]) /
                         max(response[:n_train] @ response[:n_train], 1e-16))
            return zero+rate*response, rate

        old_prediction, _ = prediction_with_fitted_rate(prior)
        new_prediction, initial_rate = prediction_with_fitted_rate(updated)
        old_error = _rmse(old_prediction[n_train:]-target[n_train:])
        new_error = _rmse(new_prediction[n_train:]-target[n_train:])
        metrics = dict(n_samples=len(sample), n_train=n_train, condition=condition,
                       validation_rmse_before=old_error, validation_rmse_after=new_error,
                       blend=0.25, theta_trim_rad=float(angle[0]), initial_rate_rad_s=initial_rate)
        if new_error >= 0.99*old_error or old_error < 1e-10:
            return reject("held-out angle prediction did not improve by 1%", **metrics)
        return updated, dict(accepted=True, reason="validated wing update", integration=integration, **metrics)
    except (ValueError, TypeError, np.linalg.LinAlgError, FloatingPointError) as exc:
        return reject("invalid wing data: " + str(exc))
