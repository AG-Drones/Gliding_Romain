import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import RPi.GPIO as GPIO
import serial

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parents[2]
TOOLBOX_DIR = EXPERIMENT_DIR / 'TOOLBOX'
sys.path.insert(0, str(TOOLBOX_DIR))

from ENCODER.encoder import get_positionDegree
from FAN_ARRAY.fan import set_allfans, stop_fan, stop_smoothfan
from FUNCTIONS.functionBank import (
    add_zeroPitch,
    gotoPitchAngle_arduino,
    setDelayMotor_arduino,
    setToleranceMotor_arduino,
    substract_zeroPitch,
)
from LOAD_CELLS.calibration import hx_labels, setup_and_reset_balance
from UTILS.utils import loadPolarData, rawToForce


def read_one(hx):
    return hx.get_raw_data(times=times_per_sample)
    
def read_one_init(hx):
    return hx.get_raw_data(times=100)

times_per_sample = 5

##### COM SETTING
ENCODER_PORT = '/dev/ttyUSB1'
FAN_PORT = '/dev/ttyUSB0'

CAL_NUM = 1
basis_type = 'lc'

#### FOLDER
folder_out = HERE / 'stepResponse_dynamic'
folder_data = EXPERIMENT_DIR / 'CALIBRATION' / 'data'
folder_polar = folder_data / 'polar' / f'polar_{CAL_NUM}'
folder_weight = folder_data / 'weight_output' / f'CALIBRATION_{CAL_NUM}' / basis_type

#### Name
testName                = 'polarStep_lift'

#### Experiment repetition
nRepeat = 3

# Read zero from encoder
zero_path = TOOLBOX_DIR / 'ZERO_ENCODER' / 'zeroEncoder.npy'
zeroPitch = float(np.load(zero_path).item())

#### MOTOR SETTING
DELAY_MOTOR = 1000 # us
RESOLUTION = 1600
TOL_ANGLE  = 360/RESOLUTION
NTOL 	   = 0.5
sleepMethod = 'elapse'
TOLERANCE_MOTOR = NTOL*TOL_ANGLE

#### LC SETTING
NLC = 8
channel = 'A'
gain    =  128
# sampling rate


#### FAN SETTING
curr_vel = 40 # duty cycle

#### Bookeeping
angleList = []
t_list,t_list_tmp = [],[]

#### Timing
# Waiting time after one control task
t_wait = 1
# Measurement time
t_meas = 10

#### Reference lift

t_step_0 = 4.0  # end of the first step
t_step_1 = 8.0 # end of the second step
t_f = 12

t_ref_list = [t_step_0,t_step_1,t_f]

L_step_0 = 20.0 # amplitude of the first step
L_step_1 = 40.0 # amplitude of the second step

def L_ref_np(t_in):
    return np.piecewise(
        t_in,
        [t_in < t_step_0, (t_in >= t_step_0) & (t_in < t_step_1), t_in >= t_step_1],
        [
            L_step_0,
            L_step_1,
            L_step_0
        ]
    )


nrepeat_wind         = 2
remove_outlier_polar = True

print(f'\n =========== \n Using {basis_type} \n=========== \n')

ridge_model = joblib.load(folder_weight / 'ridge_model.joblib')
scaler = joblib.load(folder_weight / 'x_scaler.joblib')

ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}

duty_cycle_list = [0, curr_vel]
pitch_list, _, Y_pitch_flow, L_interp_noFlow, _ = loadPolarData(
    duty_cycle_list, nrepeat_wind, ridge_dict,
    removeOulier=remove_outlier_polar, folder_polar=str(folder_polar) + '/',
)

pitch_D40 = pitch_list[0]
Y_D40 = Y_pitch_flow[0]


L_D40 = Y_D40[0, :] - L_interp_noFlow(pitch_D40)

x = pitch_D40
y = L_D40
coeff = np.polyfit(y, x, 1)
polar = np.poly1d(coeff)

Ltest = np.linspace(0,100,100)
# ~ plt.figure()
# ~ plt.plot(pitch_D40,L_D40)
# ~ plt.plot(polar(Ltest),Ltest,'--')
# ~ plt.ylabel('L (g)')
# ~ plt.xlabel('alpha (deg)')
# ~ plt.show()

step_lifts = L_ref_np(np.array([0., t_step_0, t_step_1]))
print('Lift steps (g):', step_lifts)
print('Pitch targets (deg):', np.clip(polar(step_lifts), -20, 20))

#### Bookeeping
angleList = []
t_list,t_list_tmp = [],[]
indexTest_list = []
X_test_mat = np.zeros((1, NLC))
angleList_list, t_list_list, X_test_mat_list = [], [], []
fan_started = False

folder_out.mkdir(parents=True, exist_ok=True)
ser_encoder = serial.Serial(ENCODER_PORT, 115200, timeout=1)
ser_fan = serial.Serial(FAN_PORT, 115200, timeout=1)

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
	setDelayMotor_arduino(ser_encoder, 10000)
	gotoPitchAngle_arduino(ser_encoder, zeroPitch)
	setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)
	print('We are now at {} deg'.format(get_positionDegree(ser_encoder)))
	#print('--',newZero) 
	time.sleep(1)
	# ~ newZero = get_positionDegree(ser_encoder)
	# ~ print('Zero was reset to {}'.format(newZero))

	# ~ #### Let's go to the first angle
	# ~ gotoPitchAngle_arduino(ser_encoder, angle_ref_list[0])
	
	
	#### Switching on the fans
	fan_started = True
	set_allfans(ser_fan,curr_vel,sleepTime=0.1)
	print('Fans are on')
	
	# Take some rest
	print('Sleep for 3 s')
	time.sleep(5)
	
	
	
	for k in range(nRepeat):
		
		n = 1
		itest = 0
		tcurr = 0
		t0 = time.perf_counter()
		kk = 0
		
		setDelayMotor_arduino(ser_encoder, 10000)
		gotoPitchAngle_arduino(ser_encoder, zeroPitch)
		setDelayMotor_arduino(ser_encoder, DELAY_MOTOR)
		
		
		# Measure current time
		t0 = time.perf_counter() 
		tcurr = 0
		print('===== \n ====== \n Test {}/{} ===== \n ====== \n'.format(k+1,nRepeat))
		angleList,t_list = [],[]
		X_test_mat = np.zeros((1, NLC))
		
		while tcurr < t_f:

			# Fixed lift test
			angle_ref = polar(L_ref_np(tcurr))
			itest += 1

			# Safety
			angle_ref = max(-20,min(angle_ref,20))
			
			# Remove offset
			angle_ref = add_zeroPitch(angle_ref,zeroPitch)
			
			t_tmp = time.perf_counter()
			# Drive the motor to the angle
			#gotoPitchAngle(angle_ref,verbose=False)
			gotoPitchAngle_arduino(ser_encoder, angle_ref)
			#print('Motor dt',time.perf_counter() - t_tmp)
			
			# Sleep after the wing motion
			t_meas = time.perf_counter() - t0
			while t_meas < t_ref_list[kk]:
				t_tmp = time.perf_counter()
				with ThreadPoolExecutor(max_workers=NLC) as pool:
					results = list(pool.map(read_one, hx_list))
				#print('LC dt',time.perf_counter() - t_tmp)
				X_test = np.column_stack(results)
				X_test_mat = np.vstack((X_test_mat,X_test))

				# Measure current angle
				angle_mes = get_positionDegree(ser_encoder)

				# Bookeeping
				angleList.append(substract_zeroPitch(angle_mes,zeroPitch))
				t_list.append(t_meas)
				
				t_meas = time.perf_counter() -t0
			
			print('ref angle=', angle_ref, 'meas angle:', substract_zeroPitch(angle_mes,zeroPitch))
			tcurr = time.perf_counter()-t0
			kk += 1
		angleList_list.append(angleList)
		X_test_mat_list.append(X_test_mat)
		t_list_list.append(t_list)
		
	# ~ angleList.append(9999)
	# ~ t_list.append(9999)
	# ~ indexTest_list.append(9999)
	# ~ X_test_mat = np.vstack((X_test_mat, np.ones(8) * 9999))
	
except KeyboardInterrupt:
	print("Interrupted by user (Ctrl+C). Saving what we have...")

except Exception as e:
	print(f"Exception occurred: {e}. Saving what we have...")
	raise  # optional: re-raise so you still see the traceback


finally:
	
	#### Fans
	print('Making sure the fans are off ...')	
	if fan_started:
		stop_smoothfan(ser_fan, curr_vel)
	stop_fan(ser_fan)
	
	t_list_list     = np.array(t_list_list,dtype=object)
	X_test_mat_list = np.array(X_test_mat_list,dtype=object)
	angleList_list  = np.array(angleList_list,dtype=object)
	# ~ #### Saving
	np.save(folder_out / 't_d{}_n{}_{}.npy'.format(curr_vel,nRepeat,testName),t_list_list)
	np.save(folder_out / 'X_d{}_n{}_{}.npy'.format(curr_vel,nRepeat,testName),X_test_mat_list)
	np.save(folder_out / 'angle_d{}_n{}_{}.npy'.format(curr_vel,nRepeat,testName),angleList_list)
	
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

	
	fig_lift, ax_lift = plt.subplots(num='Force vs time', figsize=(9, 5), layout='constrained')
	last_lift_trace = None
	for run, (times, angles, raw) in enumerate(zip(t_list_list, angleList_list, X_test_mat_list), start=1):
		# Each timestamp and pitch measurement corresponds to one load-cell batch.
		n_batches = min(len(times), len(angles), (len(raw) - 1) // times_per_sample)
		if not n_batches:
			continue

		n_raw = n_batches * times_per_sample
		batches = np.asarray(raw[1:1 + n_raw], dtype=float).reshape(n_batches, times_per_sample, NLC)
		LD = rawToForce(batches.mean(axis=1).T, ridge_model, scaler=scaler, basis_type=basis_type)
		pitch = np.asarray(angles[:n_batches], dtype=float)
		lift = LD[0] - L_interp_noFlow(pitch)
		ax_lift.plot(np.asarray(times[:n_batches], dtype=float), lift, label=f'run {run}')
		last_lift_trace = pitch, lift

	ax_lift.hlines(step_lifts, [0., *t_ref_list[:-1]], t_ref_list,
	               colors='black', linestyles='--', label='Reference')
	ax_lift.set(xlabel='t (s)', ylabel='L (g)')
	ax_lift.grid(True)
	ax_lift.legend(loc='upper left', bbox_to_anchor=(1.02, 1),
	               ncol=2 if len(t_list_list) > 10 else 1)
	plt.show()

	if last_lift_trace is not None:
		pitch, lift = last_lift_trace
		plt.figure('Force vs angle')
		plt.plot(pitch, lift, label='lift')
		plt.legend()
		plt.show()

	print('Ended')
	GPIO.cleanup()





