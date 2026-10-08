import serial
import time
import matplotlib.pyplot as plt
import numpy as np
from encoder import *

PORT = "/dev/ttyUSB1"
ser = serial.Serial(PORT, 115200, timeout=1)

dt_vals = []
try:
    print(set_zero(ser)) 
    #rawEncoder_list = []
    while True:
        t0 = time.perf_counter()
        result = get_positionDegree(ser)
        dt = time.perf_counter() - t0
        
        print(f'Enc: {result}, dt: {dt}')
        dt_vals.append(dt)
        #rawEncoder_list.append(get_positionDegree())

except KeyboardInterrupt:
    #np.save('rawEncoder_list.npy',rawEncoder_list)
    # ~ plt.figure()
    # ~ plt.plot(rawEncoder_list)
    # ~ plt.xlabel('Sample')
    # ~ plt.ylabel('Raw data')
    # ~ plt.show()
    
    dt_avg = np.mean(dt_vals)
    print(f'Ended. Average dt: {dt_avg}')

