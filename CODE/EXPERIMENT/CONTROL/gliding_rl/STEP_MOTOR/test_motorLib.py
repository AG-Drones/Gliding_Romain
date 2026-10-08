import time
import RPi.GPIO as GPIO
import matplotlib.pyplot as plt
from itertools import product
import joblib
from motor import *


try:
    while True:
        direction = 1
        set_direction(direction)	
        doNTurn(0.5,sleepMethod = 'elapse')
            
        time.sleep(0.5)
        
        direction = 0
        set_direction(direction)		
        doNTurn(0.5,sleepMethod = 'elapse')
            
        time.sleep(0.5)


except KeyboardInterrupt:
    print('Ended')
    GPIO.cleanup()
