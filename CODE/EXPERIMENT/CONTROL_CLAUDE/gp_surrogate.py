"""Affine twin trend and Matérn discrepancy model for episode returns.

The GP either fits a shared noise variance with an optional floor, or uses fixed
per-trial observation variances. Both are specified in squared cost units.
"""
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def fit_calibrated_gp(inputs, measured, twin, length_scales, alpha, likelihood_steps, *,
                      noise_floor=None, length_bounds=(0.1, 10.), noise_variances=None, use_affine_calibration=True):
    """Fixed noise_variances override alpha and noise_floor. Return latent predictions."""
    # The shared multiplier acts on distances already scaled by the ARD lengths.
    inputs = inputs / length_scales
    trend = np.column_stack([np.ones(len(twin)), twin])
    if not use_affine_calibration:
        # Fixed trend beta_0 = 0, beta_1 = 1. No free mean parameters in the residual GP.
        measured = np.asarray(measured) - np.asarray(twin)
        trend = trend[:, :0]
    elif np.linalg.matrix_rank(trend) < 2:
        trend = trend[:, :1]
    beta = np.linalg.lstsq(trend, measured, rcond=None)[0]
    scale = max(float(np.std(measured - trend @ beta)), 1e-6)
    targets, beta = measured / scale, beta / scale

    variance_bounds = (1e-6, 1e3)
    length_start = float(np.clip(1., *length_bounds))
    signal_kernel = (ConstantKernel(1., variance_bounds)
                     * Matern(length_start, length_scale_bounds=tuple(length_bounds), nu=2.5))
    if noise_variances is None:
        noise_bounds = variance_bounds
        if noise_floor is not None:
            noise_bounds = (min(max(variance_bounds[0], noise_floor / scale**2), 0.5 * variance_bounds[1]),
                            variance_bounds[1])
        noise_variance = (np.clip(alpha, *noise_bounds) if likelihood_steps
                          else alpha if noise_floor is None else max(alpha, noise_bounds[0]))
        kernel = signal_kernel + WhiteKernel(noise_variance, noise_bounds)
    else:
        noise_variances = np.asarray(noise_variances, dtype=float)
        if (noise_variances.shape != (len(targets),) or not np.isfinite(noise_variances).all()
                or np.any(noise_variances < 0.)):
            raise ValueError('Expected one finite, nonnegative cost variance per trial.')
        # Only the signal amplitude and length multiplier are optimized.
        kernel = signal_kernel
        scaled_noise = noise_variances / scale**2

    identity = np.eye(len(targets))

    def training_factor(eval_gradient=False):
        if eval_gradient:
            covariance, derivative = kernel(inputs, eval_gradient=True)
        else:
            covariance, derivative = kernel(inputs), None
        if noise_variances is not None:
            # The fixed diagonal has zero derivative and belongs only to the training covariance.
            covariance[np.diag_indices_from(covariance)] += np.maximum(scaled_noise, 1e-10)
        return cholesky(covariance, lower=True), derivative

    def negative_log_likelihood(log_params, residual):
        # Eq. (23), evaluated using Cholesky solves in scaled return units.
        kernel.theta = log_params
        lower, derivative = training_factor(eval_gradient=True)
        weight = cho_solve((lower, True), residual)
        loss = (0.5 * residual @ weight + np.log(lower.diagonal()).sum()
                + 0.5 * len(targets) * np.log(2. * np.pi))
        inv_covariance = cho_solve((lower, True), identity)
        gradient = 0.5 * np.einsum('ij,ijk->k', inv_covariance - np.outer(weight, weight), derivative)
        return loss, gradient

    lower, _ = training_factor()
    for _ in range(likelihood_steps):
        fit = minimize(negative_log_likelihood, kernel.theta, args=(targets - trend @ beta,),
                       jac=True, method='L-BFGS-B', bounds=kernel.bounds)
        kernel.theta = fit.x
        lower, _ = training_factor()
        # Eq. (20): ordinary least squares on the whitened trend and target.
        whitened_trend = solve_triangular(lower, trend, lower=True)
        trend_inverse = np.linalg.pinv(whitened_trend)
        beta = trend_inverse @ solve_triangular(lower, targets, lower=True)

    weight = cho_solve((lower, True), targets - trend @ beta)

    def predict(query_inputs, query_twin):
        query_inputs = query_inputs / length_scales
        query_trend = np.column_stack([np.ones(len(query_twin)), query_twin])[:, :trend.shape[1]]
        cross_covariance = signal_kernel(query_inputs, inputs)
        projection = solve_triangular(lower, cross_covariance.T, lower=True)
        variance = signal_kernel.diag(query_inputs) - np.sum(projection**2, axis=0)
        if likelihood_steps:
            # Eq. (22): propagate the uncertainty in the affine calibration.
            trend_error = query_trend - projection.T @ whitened_trend
            variance += np.sum((trend_error @ trend_inverse)**2, axis=1)
        mean = scale * (query_trend @ beta) if use_affine_calibration else np.asarray(query_twin)
        return (mean, scale * (cross_covariance @ weight),
                scale * np.sqrt(np.maximum(variance, 0.)))

    # Keep the three-column history. The RMS summarizes the fixed noise for reporting only.
    noise_std = (scale * np.sqrt(kernel.k2.noise_level) if noise_variances is None
                 else np.sqrt(noise_variances.mean()))
    hyperparameters = np.array([scale * np.sqrt(signal_kernel.k1.constant_value),
                                signal_kernel.k2.length_scale, noise_std])
    return predict, hyperparameters
