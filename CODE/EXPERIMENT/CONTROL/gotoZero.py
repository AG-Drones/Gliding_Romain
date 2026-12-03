import sys
from pathlib import Path

import numpy as np
import serial

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT_DIR))

from TOOLBOX.ENCODER.encoder import get_positionDegree
from TOOLBOX.FUNCTIONS.functionBank import (
    gotoPitchAngle_arduino,
    setDelayMotor_arduino,
    setToleranceMotor_arduino,
)

zero_path = EXPERIMENT_DIR / "TOOLBOX" / "ZERO_ENCODER" / "zeroEncoder.npy"
zero_pitch = float(np.load(zero_path).item())

##### COM SETTING
# ENCODER

PORT = "/dev/ttyUSB1"
ser_encoder = serial.Serial(PORT, 115200, timeout=1)

#### MOTOR SETTING
DELAY_MOTOR = 10000 # us
RESOLUTION = 1600
TOL_ANGLE  = 360/RESOLUTION
NTOL 	   = 1
sleepMethod = 'elapse'
TOLERANCE_MOTOR = NTOL*TOL_ANGLE

# Test
angle_mes = get_positionDegree(ser_encoder)
angle_mes = get_positionDegree(ser_encoder)

#Tolerance motor
print("Setting the pitch angle tolerance for the motor")
setToleranceMotor_arduino(ser_encoder, TOLERANCE_MOTOR)

#Delay motor
print("Setting the delay between motor pulses")
setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)

gotoPitchAngle_arduino(ser_encoder, zero_pitch)
