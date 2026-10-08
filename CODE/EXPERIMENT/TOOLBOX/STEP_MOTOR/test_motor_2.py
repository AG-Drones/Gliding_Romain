import pigpio
import time

STEP = 26
DIR  = 20

pi = pigpio.pi()
pi.set_mode(STEP, pigpio.OUTPUT)
pi.set_mode(DIR, pigpio.OUTPUT)

pi.write(DIR, 1)

def send_wave(step_delay_us, steps):
    pi.wave_clear()
    wave = []

    for _ in range(steps):
        wave.append(pigpio.pulse(1<<STEP, 0, 5)) # mask of the gpio on, mask of the gpio off, delay us, number of time to hold this state
        wave.append(pigpio.pulse(0, 1<<STEP, step_delay_us))

    pi.wave_add_generic(wave)
    wid = pi.wave_create()
    pi.wave_send_once(wid)

    while pi.wave_tx_busy():
        pass

    pi.wave_delete(wid)

# Acceleration ramp
delays = [800, 600, 400] #, 300, 200, 150]  # µs
steps_per_wave = 200

try:
    for d in delays:
        send_wave(d, steps_per_wave)
        pi.stop()
        
except KeyboardInterrupt:
    GPIO.cleanup()
    pi.stop()
