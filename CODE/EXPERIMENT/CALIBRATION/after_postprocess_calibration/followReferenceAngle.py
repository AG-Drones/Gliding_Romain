import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import RPi.GPIO as GPIO
import serial
from scipy.interpolate import interp1d

# Add the EXPERIMENT directory to Python's search path.
EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENT_DIR))

from TOOLBOX.ENCODER.encoder import get_positionDegree
from TOOLBOX.FAN_ARRAY.fan import set_allfans, stop_fan, stop_smoothfan
from TOOLBOX.FUNCTIONS.functionBank import (
    add_zeroPitch,
    gotoPitchAngle_arduino,
    interpolation_LD,
    setDelayMotor_arduino,
    setToleranceMotor_arduino,
    substract_zeroPitch,
)
from TOOLBOX.LOAD_CELLS.calibration import hx_labels, read_raw_average, setup_and_reset_balance
from TOOLBOX.UTILS.utils import rawToForce

# LC test
syn_raspberry_pin = 16
sync_val = GPIO.HIGH
sync_val_prev = GPIO.HIGH
GPIO.setup(syn_raspberry_pin, GPIO.OUT)

##### COM SETTING
# ENCODER
PORT = "/dev/ttyUSB0"
ser_encoder = serial.Serial(PORT, 115200, timeout=1)
# FAN
PORT = "/dev/ttyUSB1"
ser_fan = serial.Serial(PORT, 115200, timeout=1)



#### Calibration and polar dataset
polar_nb = 37

folder_data = EXPERIMENT_DIR / 'CALIBRATION' / 'data'
folder_toolbox = EXPERIMENT_DIR / 'TOOLBOX'
folder_out = folder_data / 'polar' / f'polar_{polar_nb}'
folder_out.mkdir(parents=True, exist_ok=True)
folder_noWindExp = folder_toolbox / 'LOAD_CELLS' / 'weight_output'
folder_zeroEncoder = folder_toolbox / 'ZERO_ENCODER'

#### Name
testName                = 'polar' #'polarStepTest'


#### Experiment repetition
nRepeat = 2


# No-wind offset and encoder zero.
X_noFlow = np.load(folder_noWindExp / 'X_noFlow.npy')
pitch_noFlow = np.load(folder_noWindExp / 'pitch_noFlow.npy')
nameZero = 'zeroEncoder.npy'
zeroPitch = np.load(folder_zeroEncoder / nameZero, allow_pickle=True)


#### MOTOR SETTING
DELAY_MOTOR = 10000 # us
RESOLUTION = 1600
TOL_ANGLE  = 360/RESOLUTION
NTOL 	   = 1
sleepMethod = 'elapse'
TOLERANCE_MOTOR = NTOL*TOL_ANGLE

#### LC SETTING
NLC = 8
channel = 'A'
gain    =  128
# sampling rate
samples_per_weight = 2
times_per_sample   = 15

#### FAN SETTING################################################################################
curr_vel = 0 # duty cycle

#### Bookeeping
angleList = []
t_list,t_list_tmp = [],[]

# Waiting time after one control task
t_wait = 1


#### Reference lift
f        = 1
A        = 15
omega    = 2*np.pi*f
max_time = 1/f
t = np.linspace(0,max_time,100)
angle_points = A*np.sin(omega*t)

# ~ for li in liftRef:
	# ~ print(polar(li))
# ~ time.sleep(15)

angle_func = interp1d(t,angle_points,kind='cubic', fill_value="extrapolate")
Npoints = 16
angle_ref_list = np.linspace(-15,15,Npoints)
#angle_ref_list = np.flip(angle_ref_list)

#### Bookeeping
angleList = []
t_list,t_list_tmp = [],[]
X_test_mat = np.zeros((1, NLC))

try:
	#### LC
	print("Init LC ...")
	hx_list = setup_and_reset_balance(channel=channel,gain=gain)
	
	
	# Test
	angle_mes = get_positionDegree(ser_encoder)
	angle_mes = get_positionDegree(ser_encoder)
	
	
	#Tolerance motor
	print("Setting the pitch angle tolerance for the motor")
	setToleranceMotor_arduino(ser_encoder, TOLERANCE_MOTOR)
	
	#Delay motor
	print("Setting the delay between motor pulses")
	setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)
	
	# Go to 0
	print('We are at {} deg'.format(get_positionDegree(ser_encoder)))
	print('Going to zero deg',zeroPitch)
	time.sleep(1)
	gotoPitchAngle_arduino(ser_encoder, zeroPitch) # this also reset the zero position to 0
	print('We are now at {} deg'.format(get_positionDegree(ser_encoder)))
	#print('--',newZero) 
	time.sleep(1)
	# ~ newZero = get_positionDegree(ser_encoder)
	# ~ np.save(folder_zeroEncoder / nameZero,newZero)
	# ~ print('Zero was reset to {}'.format(newZero))

	
	#### Let's go to the first angle
	gotoPitchAngle_arduino(ser_encoder, angle_ref_list[0])
	
	
	#### Switching on the fans
	set_allfans(ser_fan,curr_vel,sleepTime=0.1)
	print('Fans are on')
	
	# Take some rest
	print('Sleep for 3 s')
	time.sleep(3)
	

	for k in range(nRepeat):
		t0 = time.perf_counter() 
		n = 1
		itest = 0
		while itest<Npoints:
			
			# Measure current time
			tcurr = time.perf_counter()-t0
			
			if tcurr > max_time*n:
				n+=1
				print(tcurr)
			
			# Make sure it does not go beyond the time limit of the reference lift
			tcurr_bounded = tcurr % max_time
			
			#time.sleep(0.1)
			
			#### SINUSOIDAL TRACKING
			# Use the polar to compute the reference lift
			#angle_ref = angle_func(tcurr_bounded)
			
			#### STEP TRACKING
			angle_ref = angle_ref_list[itest] #angle_func(tcurr_bounded)
			itest += 1
			
			#print('Time',tcurr_bounded,'Ref lift:',l_ref_curr,'Angle to reach:',angle_ref)
			
			# Safety
			angle_ref = max(-20,min(angle_ref,20))
			
			# Remove offset
			angle_ref = add_zeroPitch(angle_ref,zeroPitch)
			
			t_tmp = time.perf_counter()
			# Drive the motor to the angle
			#gotoPitchAngle(angle_ref,verbose=False)
			gotoPitchAngle_arduino(ser_encoder, angle_ref)
			#gotoPitchAngle_OL_arduino(ser_encoder, angle_ref)
			print('Motor dt',time.perf_counter() - t_tmp)
			
			# Sleep after the wing motion
			time.sleep(3)
			
			
			
			t_tmp = time.perf_counter()
			# Measure current force
			X_test = np.zeros(NLC)
			for i in range(NLC):
				#print('Measurement',i)
				X_test[i] = read_raw_average(hx_list[i], samples=samples_per_weight,times_per_sample=times_per_sample)	
			X_test_mat = np.vstack((X_test_mat,X_test))
			print('LC dt',time.perf_counter() - t_tmp)
		
			# Measure current angle
			angle_mes = get_positionDegree(ser_encoder)
			
			print(angle_ref,angle_mes)

			#time.sleep(2)
			# Bookeeping
			angleList.append(substract_zeroPitch(angle_mes,zeroPitch))
			t_list.append(time.perf_counter())
		
		
except KeyboardInterrupt:
	print('Switching off smoothly the fans')	
	stop_smoothfan(ser_fan, curr_vel)
	print("Interrupted by user (Ctrl+C). Saving what we have...")

except Exception as e:
	print('Switching off smoothly the fans')	
	stop_smoothfan(ser_fan, curr_vel)
	print(f"Exception occurred: {e}. Saving what we have...")
	raise  # optional: re-raise so you still see the traceback


finally:
	
	#### Fans
	print('Making sure the fans are off ...')	
	stop_smoothfan(ser_fan,curr_vel)
	stop_fan(ser_fan)
	
	
	t_list = np.array(t_list)
	#### Saving
	np.save(folder_out / 't_d{}_n{}_{}.npy'.format(curr_vel,nRepeat,testName),t_list)
	np.save(folder_out / 'X_d{}_n{}_{}.npy'.format(curr_vel,nRepeat,testName),X_test_mat)
	np.save(folder_out / 'angle_d{}_n{}_{}.npy'.format(curr_vel,nRepeat,testName),angleList)	

	

	### Ploting
	plt.figure('Angle vs time');
	plt.plot(t_list,angleList)
	plt.show()
	
	
	fig, axs = plt.subplots(4, 2, figsize=(6, 10), constrained_layout=True)
	axs = axs.flatten()
	for i in range(NLC):
		axs[i].plot(X_test_mat.T[i,1:], 'o-k',label='raw data')
		axs[i].set_title(f"{hx_labels[i]}")
		axs[i].set_ylabel("Raw LC signal")
		axs[i].set_xlabel("Sample number")
		axs[i].grid(True)
		axs[i].legend()
	plt.show() 


	print('Ended')
	GPIO.cleanup()
