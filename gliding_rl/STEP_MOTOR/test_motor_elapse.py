import time
import RPi.GPIO as GPIO
import matplotlib.pyplot as plt
from itertools import product
import joblib
from calibration_todel import *
hx_labels = ['DRD','DRL','URL','URD','DLD','DLL','ULL','ULD']


direction_pin   = 20
pulse_pin       = 26
cw_direction    = 0 
ccw_direction   = 1 

GPIO.setmode(GPIO.BCM)
GPIO.setup(direction_pin, GPIO.OUT)
GPIO.setup(pulse_pin, GPIO.OUT)
GPIO.output(direction_pin,cw_direction)

t_delay = 0.0001   # HIGH/LOW delay
resolutionDriver = 1600
Nrot = 0.5

n = int(Nrot*resolutionDriver)

timing_list = []
current_time = 0
try:
    while True:
        print('Direction CW')
        GPIO.output(direction_pin,cw_direction)
        for x in range(n):
            GPIO.output(pulse_pin, GPIO.HIGH)
            start_time = time.perf_counter()
            while (current_time - start_time) < t_delay: # !!! care use 100% of cpu
                current_time = time.perf_counter()
                pass
            timing_list.append(current_time - start_time)
            GPIO.output(pulse_pin, GPIO.LOW)
            start_time = time.perf_counter()
            while (current_time - start_time) < t_delay: # !!! care use 100% of cpu
                current_time = time.perf_counter()
                pass
            timing_list.append(current_time - start_time)
            

        
        time.sleep(.5)
        print('Direction CCW')
        GPIO.output(direction_pin,ccw_direction)
        for x in range(n):
            GPIO.output(pulse_pin, GPIO.HIGH)
            start_time = time.perf_counter()
            while (current_time - start_time) < t_delay: # !!! care use 100% of cpu
                current_time = time.perf_counter()
                pass
            timing_list.append(current_time - start_time)
            GPIO.output(pulse_pin, GPIO.LOW)
            start_time = time.perf_counter()
            while (current_time - start_time) < t_delay: # !!! care use 100% of cpu
                current_time = time.perf_counter()
                pass
            timing_list.append(current_time - start_time)
        
        time.sleep(.5)

except KeyboardInterrupt:
    print(timing_list)
    np.save('timing_list_elapse_meth_{}'.format(t_delay),timing_list)
    # ~ avg_raw_tot = np.array(avg_raw_tot)
    # ~ np.savetxt(
        # ~ data_filename,
        # ~ avg_raw_tot,
        # ~ fmt="%.6f",                 # adjust precision if needed
        # ~ delimiter=" ",
        # ~ header=" ".join(hx_labels),
        # ~ comments=""                 # removes '#' before header
    # ~ )
    GPIO.cleanup()
