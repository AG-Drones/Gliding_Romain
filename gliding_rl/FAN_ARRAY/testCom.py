import serial
import time

# Adjust if needed
PORT = "/dev/ttyUSB0" #"/dev/ttyACM0" # "/dev/ttyUSB0"   # or /dev/ttyACM0
BAUD = 115200

ser = serial.Serial(PORT, BAUD, timeout=1)

# ESP32 resets when serial opens
#time.sleep(2)

def set_fan(fan, duty):
    """
    fan: 1..4
    duty: 1..50 (%)
    """
    cmd = f"F{fan} {duty}\n"
    ser.write(cmd.encode())
    print("Sent:", cmd.strip())



try:
    while True:
        # Examples
        # ~ set_fan(1, 20)
        # ~ time.sleep(1)

        # ~ set_fan(2, 20)
        # ~ time.sleep(1)

        # ~ set_fan(3, 20)
        # ~ time.sleep(1)

        # ~ set_fan(4, 20)
        # ~ time.sleep(1)
        
        set_fan(1, 50)
        time.sleep(1)

        set_fan(2, 50)
        time.sleep(1)

        set_fan(3, 50)
        time.sleep(1)

        set_fan(4, 50)
        time.sleep(1)

except KeyboardInterrupt:
    set_fan(1, 0)
    set_fan(2, 0)
    set_fan(3, 0)
    set_fan(4, 0)
        
    print("Stopping.")




