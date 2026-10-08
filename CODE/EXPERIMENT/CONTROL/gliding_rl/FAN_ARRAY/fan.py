'''
This file contains the functions to command the fans rotation speed.
Instructions are sent from the RaspberryPi to the ESP32 (place behind
the fans) using serial communication.
See function ... in the ESP32. 
'''

import serial
import time


def set_fan(ser, fan, duty):
    """
    Send fan rotation speed (given by the duty cycle) to the fan 'fan' 
    on the serial port. 
    ser: serial number
    fan: fan ID: 1..4, each number correspond to a different row
    duty: 1..50 (%): duty cycle of the PWM
    """
    cmd = f"F{fan} {duty}\n"
    ser.write(cmd.encode())
    #print("Sent:", cmd.strip())

    
def stop_fan(ser):
    """
    Harsh stop of the fans
    """
    set_fan(ser, 1, 0)
    set_fan(ser, 2, 0)
    set_fan(ser, 3, 0)
    set_fan(ser, 4, 0)
    
def stop_smoothfan(ser, duty):
    """
    Smooth stop
    """
    while duty >0:
        duty -=1
        set_fan(ser, 1, duty)
        set_fan(ser, 2, duty)
        set_fan(ser, 3, duty)
        set_fan(ser, 4, duty)
        time.sleep(0.01)

def set_allfans(ser, duty,sleepTime = 1):
    """
    Set all the fans to a same duty cycle
    """
    set_fan(ser, 1, duty)
    time.sleep(sleepTime)
    set_fan(ser, 2, duty)
    time.sleep(sleepTime)
    set_fan(ser, 3, duty)
    time.sleep(sleepTime)
    set_fan(ser, 4, duty)
    time.sleep(sleepTime)
    
def set_allfans_noSleep(ser, duty):
    """
    Set all the fans to a same duty cycle
    """
    set_fan(ser, 1, duty)
    set_fan(ser, 2, duty)
    set_fan(ser, 3, duty)
    set_fan(ser, 4, duty)

def set_allfans_fast(ser, duty):
    """
    Set all the fans to a same duty cycle
    """
    set_fan(ser, 5, duty)




