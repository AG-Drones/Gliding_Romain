import time
import matplotlib.pyplot as plt
import numpy as np

# Accronym:
# 1st letter: D = Downstream / U = Upstream
# 2nd letter: L =  Left / R = Right
# 3rd letter: D = Drag / L = Lift

hx_labels = ['DRD','DRL','URL','URD','DLD','DLL','ULL','ULD']
Nl = 8 # number of load cells
path = ['./lift_calibration/data_','./drag_calibration/data_','./liftDrag_calibration/']
folder_out = './weight_output/'

Npath = len(path)
# Check number of tested weights
mass_list = []
Nw        = 0 # number of total calibration point
Nw_list   = [] # number of calibration point for each calibration (lift and drag type)

force_arr, raw_measuredMass_arr = [],[]
force_arr            = np.empty((2,0))   # will be 2xNcalibrationpoints
raw_measuredMass_arr = np.empty((Nl,0))  # will be 8xNcalibrationpoints
offset_list = np.zeros((8,Npath))
for i in range(Npath):
    
    mass_arr = np.loadtxt(path[i] + hx_labels[0], delimiter=',',skiprows=1)[:,0]
    mass_list.append(mass_arr)
    
    if path[i][2] == 'd': # Selection based on the calibration done
        lift_row = np.zeros_like(mass_arr)
        out_arr_tmp  = np.vstack((lift_row,mass_arr))
    else:
        if path[i][6] == 'D': # lift drag tests
            for name in os.listdir(path[i]):
                full_path = os.path.join(folder_path, name)
                if os.path.isdir(full_path):
                    if name == 'constantLift':
                        for name_w in os.listdir(full_path):
                            lift_row     = int(name_w) * np.ones_like(mass_arr)
                            out_arr_tmp  = np.vstack((lift_row,mass_arr))  
                    elif name == 'constantDrag':
                        for name_w in os.listdir(full_path):
                            drag_row     = int(name_w) * np.ones_like(mass_arr)
                            out_arr_tmp  = np.vstack((mass_arr,drag_row)) 
                    else:
                        raise ValueError('Wrong name in subfolder: should be either constantLift or constantDrag')
                        
                    folders.append(name)
            
            fir         
   
        
            mass_str = path[i][10:13] 
            last_char = s[-1]
            if last_char.isdigit():
                mass_int = int(mass_str)
            else:
                mass_int = int(mass_str[:-1])
                
            out_arr_tmp  = np.vstack((mass_arr,mass_arr))  
        else: # lift test   
            drag_row = np.zeros_like(mass_arr)
            out_arr_tmp  = np.vstack((mass_arr,drag_row))         
    
    Nw_tmp = len(mass_list[i])
    Nw     += Nw_tmp
