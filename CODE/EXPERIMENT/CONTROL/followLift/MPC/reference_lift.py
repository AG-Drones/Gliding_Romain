#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 15:14:21 2026

@author: poletti
"""


import numpy as np

ref = 'ref_2'
#%% REF 1 - used when dt_control is low
if ref == 'ref_1':
    f_ref = 0.3     # sinus frequency
    
    t_step_0 = 5.0  # end of the first step
    t_step_1 = 10.0 # end of the second step
    
    L_step_0 = 20.0 # amplitude of the first step
    L_step_1 = 70.0 # amplitude of the second step
    
    L_sin_off = 30.0 # offset of the sinus
    L_sin_amp = 30.0 # amplitude of the sinus
#%% REF 2 - used when dt_control is low
elif ref == 'ref_2':
    # f_ref = 0.15     # sinus frequency
    
    # t_step_0 = 4.0  # end of the first step
    # t_step_1 = 9.0 # end of the second step
    
    # L_step_0 = 20.0 # amplitude of the first step
    # L_step_1 = 80.0 # amplitude of the second step
    
    # L_sin_off = 80.0 # offset of the sinus
    # L_sin_amp = 20.0 # amplitude of the sinus
    
    f_ref = 0.1     # sinus frequency
    
    t_step_0 = 4.0  # end of the first step
    t_step_1 = 5.5 # end of the second step
    
    L_step_0 = 20.0 # amplitude of the first step
    L_step_1 = 40.0 # amplitude of the second step
    
    L_sin_off = 40.0 # offset of the sinus
    L_sin_amp = 20.0 # amplitude of the sinus
#%% REF 2 - used when dt_control is low
elif ref == 'ref_3':
    f_ref = 0.15     # sinus frequency
    
    t_step_0 = 4.0  # end of the first step
    t_step_1 = 9.0 # end of the second step
    
    L_step_0 = 100.0 # amplitude of the first step
    L_step_1 = 170.0 # amplitude of the second step
    
    L_sin_off = 40.0 # offset of the sinus
    L_sin_amp = 20.0 # amplitude of the sinus

t_steps = [t_step_0, t_step_1]
t_off_sin = np.max(t_steps)


def L_ref_np(t_in):
    return np.piecewise(
        t_in,
        [t_in < t_step_0, (t_in >= t_step_0) & (t_in < t_step_1), t_in >= t_step_1],
        [
            L_step_0,
            L_step_1,
            lambda x: L_sin_off + L_sin_amp * np.sin(2 * np.pi * f_ref * (x - t_off_sin))
        ]
    )

def L_ref_jax(t_in):
    import jax.numpy as jnp

    return jnp.where(
        t_in < t_step_0,
        L_step_0,
        jnp.where(
            t_in < t_step_1,
            L_step_1,
            L_sin_off + L_sin_amp * jnp.sin(2.0 * jnp.pi * f_ref * (t_in - t_off_sin))
        )
    )


