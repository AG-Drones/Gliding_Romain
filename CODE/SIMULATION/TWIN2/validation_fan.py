# -*- coding: utf-8 -*-
"""
Created on Sun Nov 15 11:36:37 2026

@author: poletti
"""

import numpy as np


def fan_disturbance(time,test_nb=0):
    
    if test_nb == 1:
        validation_fan = np.full(time.size, 40.)
        validation_fan[(time >= 2.) & (time < 4.)] = 30.
        validation_fan[(time >= 4.) & (time < 6.)] = 45.
        validation_fan[(time >= 6.) & (time < 8.)] = 30.
        validation_fan[(time >= 8.) & (time < 12.)] = 50.
    elif test_nb == 2:
        validation_fan = np.full(time.size, 40.)
        validation_fan[(time >= 5.) & (time < 15.)] = 50.
    elif test_nb == 3:
        validation_fan = (
            40.
            + 5.0 * np.sin(2 * np.pi * 0.12 * time)
            + 3.0 * np.sin(2 * np.pi * 0.45 * time)
            + 2.0 * np.sin(2 * np.pi * 1.2 * time)
        )
    
        # Add smooth changes in the mean value
        validation_fan += (
            3.0 * np.tanh((time - 4.) / 0.5)
            - 5.0 * np.tanh((time - 8.) / 0.8)
            + 2.0 * np.tanh((time - 12.) / 0.3)
        )
    
        # Keep values within [30, 50]
        validation_fan = np.clip(validation_fan, 30., 50.)
    elif test_nb == 4:
        validation_fan = np.full(time.size, 40.)
        validation_fan[(time >= 2.) & (time < 4.)] = 50.
        validation_fan[(time >= 4.) & (time < 6.)] = 35.
        validation_fan[(time >= 6.) & (time < 8.)] = 50.
        validation_fan[(time >= 8.) & (time < 12.)] = 30.
    elif test_nb == 5:  # TAG A constant fan, no disturbance
        validation_fan = np.full(time.size, 40.)
    else:
        validation_fan = np.full(time.size, 40.)
        validation_fan[(time >= 3.) & (time < 6.)] = 45.
        validation_fan[(time >= 8.) & (time < 11.)] = 50.
        
    return validation_fan