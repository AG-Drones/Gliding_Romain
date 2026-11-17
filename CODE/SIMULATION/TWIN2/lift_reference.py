# -*- coding: utf-8 -*-
"""
Created on Sun Nov 15 11:36:37 2026

@author: poletti
"""

import numpy as np


def lift_reference(time,test_nb=0):
    
    if test_nb == 1:
        f_ref = 0.1     # sinus frequency
        
        t_step_0 = 4.0  # end of the first step
        t_step_1 = 5.5 # end of the second step
        
        L_step_0 = 20.0 # amplitude of the first step
        L_step_1 = 40.0 # amplitude of the second step
        
        L_sin_off = 40.0 # offset of the sinus
        L_sin_amp = 20.0 # amplitude of the sinus
        t_off_sin = t_step_1
        reference = L_ref_np(time,t_step_0,t_step_1,L_step_0,L_step_1,L_sin_off,L_sin_amp,f_ref,t_off_sin)
    elif test_nb == 2:
        reference = np.full(time.size, 40.)
    else:
        reference = np.full(time.size, 40.)
        
    return reference


def L_ref_np(t_in,t_step_0,t_step_1,L_step_0,L_step_1,L_sin_off,L_sin_amp,f_ref,t_off_sin):
    return np.piecewise(
        t_in,
        [t_in < t_step_0, (t_in >= t_step_0) & (t_in < t_step_1), t_in >= t_step_1],
        [
            L_step_0,
            L_step_1,
            lambda x: L_sin_off + L_sin_amp * np.sin(2 * np.pi * f_ref * (x - t_off_sin))
        ]
    )