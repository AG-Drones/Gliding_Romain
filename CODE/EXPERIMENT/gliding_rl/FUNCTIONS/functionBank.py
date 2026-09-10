'''
Contains various util functions
This could be cleaned, so that functions are in separated in dedicated 
folders/files
'''

import serial
import time
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ENCODER.encoder import *
from STEP_MOTOR.motor import *
from LOAD_CELLS.calibration import *
from FAN_ARRAY.fan import *



# ~ def rawToForce(X,ridge_model,scaler='none',basis_type='lc'):
    # ~ '''
    # ~ Transform X (8xNt), the voltage measured by the Nl load cells,
    # ~ into Y (2xNt), the lift and drag forces (g) using the ridge model
    # ~ '''
    # ~ B = build_basis(X,  basis_type)
    # ~ # Feature matrix scaling
    # ~ if (scaler != 'None') and (scaler != 'none'):
        # ~ x_scaled = scaler.transform(B.T)
    # ~ else:
        # ~ x_scaled = B.T
    # ~ # Lift/Drag
    # ~ LD_mat       = ridge_model.predict(x_scaled)

    # ~ return LD_mat.T



def wait_for_ok(ser, timeout=10,zero=0):
    """
    Wait for the rotation completion of the motor. Needed for synchronisation
    with the encoder that uses the same arduino. 
    Wait for a line containing 'ok'.
    Uses serial timeout instead of manual time tracking.
    """
    old_timeout = ser.timeout
    ser.timeout = timeout  # temporarily override
    decoded_list = 	[zero,zero]
    i = 0
    try:
        while True:
            i = i % 2
            line = ser.readline()
            #print(line)
            if not line:
                raise TimeoutError("Did not receive 'ok' from device")
            decoded = line.decode("utf-8", errors="replace").strip()
            
            decoded_list[i] = decoded
            #print("Arduino:", decoded)

            if decoded.lower() == "ok":
                if i == 0:
                    return decoded_list[1]
                else:
                    return decoded_list[0]
                #return True
            i += 1
    finally:
        ser.timeout = old_timeout  # restore original timeout

   
def gotoPitchAngle_arduino(ser, angle):
    """
    Make the stepper motor rotate by an 'angle' using a closed loop approach (hen
    (hence reading the encoder position, see Arduino code)
    """
    cmd = f"deg:{angle}\n"
    ser.write(cmd.encode())  
    wait_for_ok(ser) 
    
def gotoPitchAngle_OL_arduino(ser, angle):
    """
    Make the stepper motor rotate by an 'angle' using a more open-loop approach
    (see Arduino code)
    """
    cmd = f"deo:{angle}\n"
    ser.write(cmd.encode())  
    wait_for_ok(ser) 
    
def moveOneStep_arduino(ser, step):
    """
    Make the stepper motor rotate by an 'angle' using a more open-loop approach
    (see Arduino code)
    """
    cmd = f"onp:{step}\n"
    ser.write(cmd.encode())  
    
def moveOneStepWait_arduino(ser, step):
    """
    Make the stepper motor rotate by an 'angle' using a more open-loop approach
    (see Arduino code)
    """
    cmd = f"onw:{step}\n"
    ser.write(cmd.encode())
    wait_for_ok(ser)  
    
def gotoPitchAngleFast_arduino(ser, angle):
    """
    not used
    """
    cmd = f"dbt:{angle}\n"
    ser.write(cmd.encode())   
    wait_for_ok(ser)
    
def gotoPitchAngleZero_arduino(ser,zero):
    """
    not used anymore, go to a given angle and reset the zero
    """
    cmd = f"zer:{zero}\n"
    ser.write(cmd.encode())
    zero_updated = wait_for_ok(ser,zero=zero)  
    return zero_updated



def setDelayMotor_arduino(ser, delay):
    """
    Set the time delay between the pulses that are sent to the motor
    """
    cmd = f"del:{delay}"
    ser.write(cmd.encode())  
    wait_for_ok(ser) 


def setToleranceMotor_arduino(ser, tol):
    """
    Linked to the function gotoPitchAngle_arduino:
    The motor stops rotating when '|angle - tol|' is reached
    """
    cmd = f"tol:{tol}"
    ser.write(cmd.encode())  
    wait_for_ok(ser) 

def gotoPitchAngle(angle_ref,NTOL=1,TOL_ANGLE=0.225,sleepMethod='elapse',verbose = True):
    '''
    Python base, not used
    Rotate the wing until angle_ref is reached  
    '''
    # Set rotation direction
    angle_mes = get_positionDegree()
    # Rotate until angle_ref is reached
    set_direction_angleBased(angle_ref,angle_mes)
    while np.abs(angle_ref - angle_mes) > NTOL * TOL_ANGLE:
        set_direction_angleBased(angle_ref,angle_mes)
        # Pulse
        send_onePulse(sleepMethod = sleepMethod)
        # Angle measure
        angle_mes = get_positionDegree()
        if verbose: 
            print('Ref angle: ',angle_ref,'Current angle: ',angle_mes)
            

def interpolation_LD(pitch,LD,kind='cubic'):
    '''
    Returns the interpolant functions for forces vs pitch data
    '''
    sort_idx     = np.argsort(pitch)
    pitch_sorted = pitch[sort_idx]
    LD_sorted    = LD[:,sort_idx]

    L_interp = interp1d(pitch_sorted,LD_sorted[0,:], kind=kind, fill_value="extrapolate")
    D_interp = interp1d(pitch_sorted,LD_sorted[1,:],kind=kind,fill_value="extrapolate")
    
    return L_interp,D_interp


def add_zeroPitch(angle,offset):
	'''
	Add the zero offset to the measured angle
	'''
	return angle + offset
    
def substract_zeroPitch(angle,offset):
	'''
	Remove the zero offset to the measured angle
	'''
	return angle - offset
