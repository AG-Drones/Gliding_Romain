'''
This code runs forever until it is interrupted (Ctrl + c). 
While running, the current position from encoder is saved. 
Once the code interrupted, the average position is saved as 
zeroName inside the folder folder_out
'''

import serial
import time
import matplotlib.pyplot as plt
import numpy as np
from encoder import *


# ENCODER - usb port, change this to ttyUSB1 if not responding
PORT = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"  # TAG A
ser_encoder = serial.Serial(PORT, 115200, timeout=1)

#### where the zero will be saved
folder_out = '../ZERO_ENCODER/'
zeroName   = 'zeroEncoder.npy'
try:
    print(set_zero(ser_encoder)) 
    rawEncoder_list = []
    while True:
        print(get_positionDegree(ser_encoder))
        print(get_positionDegree(ser_encoder))
        rawEncoder_list.append(get_positionDegree(ser_encoder))
        
except KeyboardInterrupt:
    np.save(folder_out + zeroName,np.mean(np.array(rawEncoder_list)))
    print('Ended \n')
