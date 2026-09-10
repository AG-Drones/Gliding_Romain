#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 15:14:21 2026

@author: poletti
"""


import numpy as np
import jax.numpy as jnp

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
    t_step_0 = 4.0  # end of the first step
    t_step_1 = 8.0 # end of the second step
    
    L_step_0 = 20.0 # amplitude of the first step
    L_step_1 = 40.0 # amplitude of the second step
#%% REF 2 - used when dt_control is low
elif ref == 'ref_3':
    f_ref = 0.15     # sinus frequency
    
    t_step_0 = 4.0  # end of the first step
    t_step_1 = 9.0 # end of the second step
    
    L_step_0 = 100.0 # amplitude of the first step
    L_step_1 = 170.0 # amplitude of the second step
    
    L_sin_off = 40.0 # offset of the sinus
    L_sin_amp = 20.0 # amplitude of the sinus


def L_ref_np(t_in):
    return np.piecewise(
        t_in,
        [t_in < t_step_0, (t_in >= t_step_0) & (t_in < t_step_1), t_in >= t_step_1],
        [
            L_step_0,
            L_step_1,
            L_step_0
        ]
    )

def L_ref_jax(t_in):
    return jnp.where(
        t_in < t_step_0,
        L_step_0,
        jnp.where(
            t_in < t_step_1,
            L_step_1,
            L_step_0
        )
    )


