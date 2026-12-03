import time
import os
import RPi.GPIO as GPIO
from hx711 import HX711
import matplotlib.pyplot as plt
from itertools import product
from pathlib import Path
import sys

# Add EXPERIMENT directory to Python's search path
CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from TOOLBOX.LOAD_CELLS.calibration import *


cal_nb = '1' # calibration number

s = ""
# Throw warning if calibration with that number already exists
if os.path.exists(f'./CALIBRATION_{cal_nb}'):
    s = input(f'Warning! Calibration {cal_nb} already exists! Leave empty to overwrite. Otherwise enter new calibration number: ')

if s == "":
    pass
elif s.isdigit():
    cal_nb = int(s)
    input(f'New calibration will be named: CALIBRATION_{cal_nb}. Press enter to continue ')
else:
    print("Not an integer!")
    exit(-1)

# Accronym:
# 1st letter: D = Downstream / U = Upstream
# 2nd letter: L =  Left / R = Right
# 3rd letter: D = Drag / L = Lift

# Assign GPIO
print("Assigning GPIO to hx pins ...")
DOUT_PIN_list, SCK_PIN_list =  assigned_GPIO()
# Setup the hxs
hx_list = setup_hx711_balance(DOUT_PIN_list = DOUT_PIN_list,SCK_PIN_list = SCK_PIN_list, channel='A',gain=128)

#### Number of points saved for each hung mass
samples_per_weight  = 30 


# Recording data
# ~ record_calibration_points_balance(hx_list, known_weights_grams, samples_per_weight=samples_per_weight,
    # ~ data_filename=data_filename)

if not os.path.exists(f'../data/CALIBRATION_{cal_nb}'):
    os.mkdir(f'../data/CALIBRATION_{cal_nb}')

#%% ZERO sampling

print('============= \n Do no put any weight on the wing \n =============')
data_filename       = '../data/CALIBRATION_{}/ZERO/data'.format(cal_nb)

if not os.path.exists(f'../data/CALIBRATION_{cal_nb}/ZERO'):  # TAG B
    os.mkdir(f'../data/CALIBRATION_{cal_nb}/ZERO')  # TAG B

known_weights_grams = [0] 
record_calibration_points_balance_keepAllPoints(hx_list, known_weights_grams, samples_per_weight=samples_per_weight,data_filename=data_filename, cleanup_flag=False)


#%% Lift/drag sampling

print('============= \n Lift-drag calibration, follow the upcoming instructions :) \n =============')

data_filename_0       = '../data/CALIBRATION_{}/LD/'.format(cal_nb)
known_weights_grams = [0,20,50,70,100,120] #

if not os.path.exists('../data/CALIBRATION_{}/LD/'.format(cal_nb)):
    os.mkdir(data_filename_0)

data_filename_list = [
    os.path.join(data_filename_0, f'DRAG_{v}/data')
    for v in known_weights_grams
]

# Create the folder if not there
for path in data_filename_list:
    os.makedirs(path, exist_ok=True)

    
N_call = len(data_filename_list)
for i in range(len(data_filename_list)):
    print('=====================\n          New Drag          \n========================= \n')
    data_filename_i = data_filename_list[i]
    # Recording data        
    record_calibration_points_balance_keepAllPoints(hx_list, known_weights_grams, samples_per_weight=samples_per_weight,data_filename=data_filename_i,N_call=N_call, cleanup_flag=False)

#%% MOMENT sampling

print('============= \n Moment calibration, first on the TE then on the LE \n =============')
print('DO NOT FORGET TO TURN ON MOTOR. DO NOT FORGET TO TURN ON MOTOR!!!')


data_filename_0       = '../data/CALIBRATION_{}/MOMENT/'.format(cal_nb)
known_weights_grams = [0,20,50,70,100,120,150,170,200,220,250]

data_filename_list       = ['r120/data','r40m/data']

if not os.path.exists(data_filename_0):
    os.mkdir(data_filename_0)

data_filename_list_full = [
    os.path.join(data_filename_0, data_filename_list[v])
    for v in range(len(data_filename_list))
]

for path in data_filename_list_full:
    os.makedirs(path, exist_ok=True)

N_call = len(data_filename_list_full)
for i in range(len(data_filename_list_full)):
    print('=====================\n          New Drag          \n========================= \n')
    data_filename_i =  data_filename_list_full[i]
    # Recording data        
    record_calibration_points_balance_keepAllPoints(hx_list, known_weights_grams, samples_per_weight=samples_per_weight,data_filename=data_filename_i,N_call=N_call)
