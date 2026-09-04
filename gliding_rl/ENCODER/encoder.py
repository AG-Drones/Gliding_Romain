'''
This file contains all the functions needed to read the wing pitch 
angle using the absolute encoder. The communication is done using the serial
port connected to the Arduino. See function ... in the Arduino. 
'''

import serial
import time
import matplotlib.pyplot as plt
import numpy as np


#### This is 14 bits in int
resolution_encoder = 16383

def get_position(ser):
	'''
	Reads and returns the position
	'''
	while True:
		ser.write(b"P\n")
		raw = ser.readline()
		try:
			decoded = raw.decode("utf-8", errors="strict").strip()
			value = int(decoded[2:])
			break  # success → exit loop
		except (UnicodeDecodeError, ValueError, IndexError):
			print('error')
			# Bad decode or bad format → try again
			continue

	line = value

	return line
    
def get_positionDegree(ser):
    '''
    Reads the position, converts it into degrees and shift it between -180 
    to +180 deg
    '''
    line = get_position(ser)
    line_deg = line/resolution_encoder*360    
    line_deg -= 180

    return line_deg
    
    
def set_zero(ser):
    '''
    Reset the zero: current position is forced to zero
    '''
    ser.write(b"Z\n")
    line = ser.readline().decode(errors="ignore").strip()
    return line

