# -*- coding: utf-8 -*-
"""
Created on Wed Sep 23 16:28:41 2026

@author: poletti
"""
import numpy as np
import matplotlib.pyplot as plt
import jax.numpy as jnp

duty_grid = np.array([30., 35., 40., 45., 50.])
alpha_grid_rad = np.array([-0.25580874, -0.22129206, -0.18639186, -0.15149167, -0.1160162 ,
       -0.08149952, -0.0490922 , -0.01074034,  0.02147522,  0.05982708,
        0.09108385,  0.1261758 ,  0.16280183,  0.19597618,  0.23279397,
        0.26769418])
values = np.array([[-1.30147234e-01, -1.18377127e-01, -1.19005725e-01,
        -9.57533121e-02, -5.92963248e-02, -4.24240279e-04,
         2.82444358e-02,  7.82671422e-02,  9.25436169e-02,
         9.80793163e-02,  1.59738556e-01,  1.89018950e-01,
         2.46560216e-01,  2.77292609e-01,  3.46015543e-01,
         3.44660997e-01],
       [-2.90409178e-01, -2.44222641e-01, -1.99075237e-01,
        -1.44080624e-01, -9.19184387e-02, -3.13776731e-02,
         5.25207818e-02,  1.01820126e-01,  1.55597240e-01,
         1.87580928e-01,  2.56805241e-01,  3.44478965e-01,
         4.04259264e-01,  4.75388885e-01,  5.37860036e-01,
         6.02222860e-01],
       [-3.61394644e-01, -2.99834907e-01, -2.70427942e-01,
        -1.69656709e-01, -1.44252837e-01, -4.13238518e-02,
         6.35297373e-02,  1.30769193e-01,  1.96525410e-01,
         2.75124967e-01,  3.81182998e-01,  4.55189377e-01,
         5.28203785e-01,  6.34543419e-01,  7.85117328e-01,
         7.89893627e-01],
       [-5.83646059e-01, -5.12863576e-01, -4.05009031e-01,
        -3.20534468e-01, -1.82269245e-01, -1.94100421e-02,
         8.64572823e-02,  2.11855739e-01,  2.93116212e-01,
         3.18771482e-01,  4.66435611e-01,  5.67262352e-01,
         7.76430845e-01,  8.54747713e-01,  9.96854722e-01,
         1.07946515e+00],
       [-7.65742004e-01, -6.58004582e-01, -4.99617934e-01,
        -3.50175619e-01, -1.67935491e-01, -5.27944975e-02,
         1.06663428e-01,  2.53999412e-01,  3.23677570e-01,
         3.75222772e-01,  5.73080242e-01,  6.66460991e-01,
         9.05447423e-01,  1.07542098e+00,  1.28717327e+00,
         1.34791362e+00]])/(9.81e-3)

def interpolate(duty, alpha):
    """Bilinear interpolation retained from the original MPC script."""

    alpha_grid = alpha_grid_rad
    duty_clipped = jnp.clip(duty, duty_grid[0], duty_grid[-1])
    alpha_clipped = jnp.clip(alpha, alpha_grid[0], alpha_grid[-1])

    i = jnp.clip(
        jnp.searchsorted(duty_grid, duty_clipped, side="right") - 1,
        0,
        duty_grid.shape[0] - 2,
    )
    j = jnp.clip(
        jnp.searchsorted(alpha_grid, alpha_clipped, side="right") - 1,
        0,
        alpha_grid.shape[0] - 2,
    )

    duty_1, duty_2 = duty_grid[i], duty_grid[i + 1]
    alpha_1, alpha_2 = alpha_grid[j], alpha_grid[j + 1]
    q11 = values[i, j]
    q12 = values[i, j + 1]
    q21 = values[i + 1, j]
    q22 = values[i + 1, j + 1]
    denominator = (duty_2 - duty_1) * (alpha_2 - alpha_1)

    return (
        q11 * (duty_2 - duty_clipped) * (alpha_2 - alpha_clipped)
        + q21 * (duty_clipped - duty_1) * (alpha_2 - alpha_clipped)
        + q12 * (duty_2 - duty_clipped) * (alpha_clipped - alpha_1)
        + q22 * (duty_clipped - duty_1) * (alpha_clipped - alpha_1)
    ) / denominator


print(interpolate(35,np.deg2rad(8)))
print(interpolate(35,np.deg2rad(4)))

plt.figure()
plt.plot(values[1])
