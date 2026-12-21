"""Affine twin trend and Matérn discrepancy model for episode returns.

Copy of SIMULATION/TWIN2/return_surrogate.py (left untouched) with two optional floors on the likelihood fit:
noise_floor, a lower bound on the noise variance in cost units, and length_bounds, the bounds of the shared length
multiplier. With noise_floor=None and length_bounds=(0.1, 10.) it is identical to the TWIN2 version.
"""
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def fit_calibrated_gp(inputs, measured, twin, length_scales, alpha, likelihood_steps, *,
                      noise_floor=None, length_bounds=(0.1, 10.)):
    # The shared multiplier acts on distances already scaled by the ARD lengths.
    inputs = inputs / length_scales
    trend = np.column_stack([np.ones(len(twin)), twin])
    if np.linalg.matrix_rank(trend) < 2:
        trend = trend[:, :1]
    beta = np.linalg.lstsq(trend, measured, rcond=None)[0]
    scale = max(float(np.std(measured - trend @ beta)), 1e-6)
    targets, beta = measured / scale, beta / scale

    variance_bounds = (1e-6, 1e3)
    noise_bounds = variance_bounds
    if noise_floor is not None:
        # The floor is in cost units: convert it to the scaled returns the GP is fitted on.
        noise_bounds = (min(max(variance_bounds[0], noise_floor / scale**2), 0.5 * variance_bounds[1]),
                        variance_bounds[1])
    noise_variance = (np.clip(alpha, *noise_bounds) if likelihood_steps
                      else alpha if noise_floor is None else max(alpha, noise_bounds[0]))
    length_start = float(np.clip(1., *length_bounds))
    kernel = (ConstantKernel(1., variance_bounds)
              * Matern(length_start, length_scale_bounds=tuple(length_bounds), nu=2.5)
              + WhiteKernel(noise_variance, noise_bounds))
    identity = np.eye(len(targets))

    def negative_log_likelihood(log_params, residual):
        # Eq. (23), evaluated using Cholesky solves in scaled return units.
        kernel.theta = log_params
        covariance, derivative = kernel(inputs, eval_gradient=True)
        lower = cholesky(covariance, lower=True)
        weight = cho_solve((lower, True), residual)
        loss = (0.5 * residual @ weight + np.log(lower.diagonal()).sum()
                + 0.5 * len(targets) * np.log(2. * np.pi))
        inv_covariance = cho_solve((lower, True), identity)
        gradient = 0.5 * np.einsum('ij,ijk->k', inv_covariance - np.outer(weight, weight), derivative)
        return loss, gradient

    lower = cholesky(kernel(inputs), lower=True)
    for _ in range(likelihood_steps):
        fit = minimize(negative_log_likelihood, kernel.theta, args=(targets - trend @ beta,),
                       jac=True, method='L-BFGS-B', bounds=kernel.bounds)
        kernel.theta = fit.x
        lower = cholesky(kernel(inputs), lower=True)
        # Eq. (20): ordinary least squares on the whitened trend and target.
        whitened_trend = solve_triangular(lower, trend, lower=True)
        trend_inverse = np.linalg.pinv(whitened_trend)
        beta = trend_inverse @ solve_triangular(lower, targets, lower=True)

    weight = cho_solve((lower, True), targets - trend @ beta)
    signal_kernel = kernel.k1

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
        return (scale * (query_trend @ beta), scale * (cross_covariance @ weight),
                scale * np.sqrt(np.maximum(variance, 0.)))

    hyperparameters = np.array([scale * np.sqrt(signal_kernel.k1.constant_value),
                                signal_kernel.k2.length_scale,
                                scale * np.sqrt(kernel.k2.noise_level)])
    return predict, hyperparameters
