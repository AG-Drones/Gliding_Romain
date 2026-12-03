import time
import RPi.GPIO as GPIO
from itertools import product
import joblib

direction_pin   = 20
pulse_pin       = 26
cw_direction    = 0 
#ccw_direction   = 1 

GPIO.setmode(GPIO.BCM)
GPIO.setup(direction_pin, GPIO.OUT, initial=GPIO.LOW)  # TAG A
GPIO.setup(pulse_pin, GPIO.OUT, initial=GPIO.LOW)  # TAG A
GPIO.output(direction_pin,cw_direction)

t_delay = 0.01
resolutionDriver = 1600
Nrot = 0.5

n = int(Nrot*resolutionDriver)

timing_list = []


def send_onePulse(sleepMethod = 'elapse'):
	# Sleeping time more accurate, especially when low
	if sleepMethod == 'elapse':
		current_time = 0
		GPIO.output(pulse_pin, GPIO.HIGH)
		start_time = time.perf_counter()
		while (current_time - start_time) < t_delay: # !!! care use 100% of cpu
			current_time = time.perf_counter()
			pass
		GPIO.output(pulse_pin, GPIO.LOW)
		start_time = time.perf_counter()
		while (current_time - start_time) < t_delay: # !!! care use 100% of cpu
			current_time = time.perf_counter()
			pass
	else:
		GPIO.output(pulse_pin,GPIO.HIGH)
		time.sleep(t_delay)
		GPIO.output(pulse_pin,GPIO.LOW)
		time.sleep(t_delay)
		
def set_direction(direction):		
	GPIO.output(direction_pin,direction)
	

def set_direction_angleBased(ref_angle,curr_angle):	
	delta_angle_pos = (ref_angle - curr_angle)
	delta_angle_neg = (curr_angle - ref_angle)
	if curr_angle < ref_angle:
		GPIO.output(direction_pin,0)
		#print('Set to cw')
	else:
		GPIO.output(direction_pin,1)
		#print('Set to ccw')


	
	
def doNTurn(n,sleepMethod = 'elapse'):
	'''
	n: n= 1 -> 360deg rotation
	'''		
	n = int(n*resolutionDriver)
	for x in range(n):
		send_onePulse(sleepMethod = sleepMethod)
    
    
    
