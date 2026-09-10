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

# Sensors
N = len(hx_labels)
samples_per_weight  = 2
data_filename       = './test_data/data.txt'
times_per_sample = 10

avg_raw_tot = np.zeros((0,N))

# ~ # Assign GPIO
# ~ print("Assigning GPIO to hx pins ...")
# ~ DOUT_PIN_list, SCK_PIN_list =  assigned_GPIO()
# ~ # Setup the hxs
# ~ hx_list = setup_hx711_balance(DOUT_PIN_list = DOUT_PIN_list,SCK_PIN_list = SCK_PIN_list, channel='A',gain=128)

t_delay = 0.0001
resolutionDriver = 1600
Nrot = 0.5

n = int(Nrot*resolutionDriver)

timing_list = []

try:
    while True:
        print('Direction CW')
        GPIO.output(direction_pin,cw_direction)
        for x in range(n):
            GPIO.output(pulse_pin,GPIO.HIGH)
            t0 = time.perf_counter()
            time.sleep(t_delay)
            t1 = time.perf_counter()
            timing_list.append(t1 - t0)
            GPIO.output(pulse_pin,GPIO.LOW)
            time.sleep(t_delay)
        
        # ~ avg_raw_hx = np.zeros((times_per_sample,N))
        # ~ # Reading sensors:
        # ~ for i in range(N):
            # ~ print("Recording for load cells {}/{}".format(i,N))
            # ~ # Raw version
            # ~ print(hx_list[i].get_raw_data(times=times_per_sample))
            # ~ avg_raw_hx[:,i] = hx_list[i].get_raw_data(times=times_per_sample)
            
            # ~ # Average version
            # ~ # avg_raw_hx.append(read_raw_average(hx_list[i], samples=samples_per_weight))
        # ~ avg_raw_tot = np.concatenate((avg_raw_tot,avg_raw_hx))
        
        time.sleep(.5)
        print('Direction CCW')
        GPIO.output(direction_pin,ccw_direction)
        for x in range(n):
            GPIO.output(pulse_pin,GPIO.HIGH)
            time.sleep(t_delay)
            GPIO.output(pulse_pin,GPIO.LOW)
            time.sleep(t_delay)
        time.sleep(.5)

except KeyboardInterrupt:
    print(timing_list)
    np.save('timing_list_sleep_meth_{}'.format(t_delay),timing_list)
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
