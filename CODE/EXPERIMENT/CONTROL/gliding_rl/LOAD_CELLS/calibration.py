#!/usr/bin/env python3
import time
import RPi.GPIO as GPIO
from hx711 import HX711
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler


hx_labels = ['DRD','DRL','URL','URD','DLD','DLL','ULL','ULD']

def return_hxlabels():
    return hx_labels


def assigned_GPIO():
    print("   Assigning GPIO to hx pins ...",end=" ", flush=True)
    DOUT_PIN_DRD = 17    
    SCK_PIN_DRD  = 27     

    DOUT_PIN_DRL = 22    
    SCK_PIN_DRL  = 10  

    DOUT_PIN_URL = 9    
    SCK_PIN_URL  = 11  

    DOUT_PIN_URD = 5    
    SCK_PIN_URD  = 6 

    DOUT_PIN_DLL = 14    
    SCK_PIN_DLL  = 15  

    DOUT_PIN_DLD = 23    
    SCK_PIN_DLD  = 24    

    DOUT_PIN_ULD = 25    
    SCK_PIN_ULD  = 8 

    DOUT_PIN_ULL = 7
    SCK_PIN_ULL  = 1   
    
    DOUT_PIN_LIST = [DOUT_PIN_DRD, DOUT_PIN_DRL, DOUT_PIN_URL, DOUT_PIN_URD, DOUT_PIN_DLD, DOUT_PIN_DLL, DOUT_PIN_ULD, DOUT_PIN_ULL]
    SCK_PIN_LIST  = [SCK_PIN_DRD,  SCK_PIN_DRL,  SCK_PIN_URL,  SCK_PIN_URD,  SCK_PIN_DLD,  SCK_PIN_DLL,  SCK_PIN_ULD,  SCK_PIN_ULL]
    print("Completed.")
    return DOUT_PIN_LIST, SCK_PIN_LIST

def setup_hx711(DOUT_PIN=5,SCK_PIN=6,channel='A',gain=128):
    '''
    Initialise one hx711
    '''
    GPIO.setmode(GPIO.BCM)
    hx = HX711(
        dout_pin=DOUT_PIN,
        pd_sck_pin=SCK_PIN,
        channel=channel,
        gain=gain
    )
    hx.reset()
    return hx
    
    
def setup_hx711_balance(DOUT_PIN_list = [],SCK_PIN_list = [], channel='A',gain=128):
    '''
    Initialise all the hx of the setup
    Order convention:
    DRD - DRL - URL - URD - DLD - DLL - ULL - ULD
    '''
    print("Initialisation of hx devices ...",end=" ", flush=True)
    if len(DOUT_PIN_list) != len(SCK_PIN_list):
        raise RuntimeError("DOUT_PIN length must be = SCK_PIN length")
    elif len(DOUT_PIN_list)==0:
        raise RuntimeError("Please set at least one entry in the list DOUT_PIN")
    
    hx_list = []
    for i in range(len(DOUT_PIN_list)):
        hx_list.append(setup_hx711(DOUT_PIN=DOUT_PIN_list[i],SCK_PIN=SCK_PIN_list[i],channel='A',gain=128))
    print("Completed.")  
    return hx_list

def setup_and_reset_balance(channel='A',gain=128):
    '''
    Initialise all the hx of the setup
    Order convention:
    DRD - DRL - URL - URD - DLD - DLL - ULL - ULD
    '''
    
    DOUT_PIN_list, SCK_PIN_list =  assigned_GPIO()
    
    print("   Initialisation of hx devices ...") #end=" ", flush=True)
    if len(DOUT_PIN_list) != len(SCK_PIN_list):
        raise RuntimeError("DOUT_PIN length must be = SCK_PIN length")
    elif len(DOUT_PIN_list)==0:
        raise RuntimeError("Please set at least one entry in the list DOUT_PIN")
    
    hx_list = []
    for i in range(len(DOUT_PIN_list)):
        print('   LC:', i,DOUT_PIN_list[i],SCK_PIN_list[i])
        hx_list.append(setup_hx711(DOUT_PIN=DOUT_PIN_list[i],SCK_PIN=SCK_PIN_list[i],channel='A',gain=128))
    print("   Completed.")  
    
    print("   Resetting hxs ...")
    for hx in hx_list:
        hx.reset()
    print("   Resetting hxs completed.")
    
    return hx_list

def build_basis(X,basisType):
    if basisType == 'lc':
        B = X
    elif basisType == 'lc_reduced':
        B = X[:4,:]
    elif basisType == 'lc_reduced_up':
        B = X[4:,:]
    elif basisType == 'lc_cross_lr':
        B_supp_right = np.stack((X[0,:]*X[1,:], X[0,:]*X[2,:], X[0,:]*X[3,:], X[1,:]*X[2,:], X[1,:]*X[3,:], X[2,:]*X[3,:]))
        B_supp_left =  np.stack((X[4,:]*X[5,:], X[4,:]*X[6,:], X[4,:]*X[7,:], X[5,:]*X[6,:], X[5,:]*X[7,:], X[6,:]*X[7,:]))
        B = np.concatenate((X,B_supp_right,B_supp_left),axis=0)
        B = B
    elif basisType == 'lc_cross':
        cross_terms = []
        for i in range(np.shape(X)[0]):
            for j in range(i + 1, np.shape(X)[0]):   # i < j avoids squares + duplicates
                cross_terms.append(X[i,:] * X[j,:])
        B_cross = np.vstack(cross_terms)
        B = np.vstack((X, B_cross))
    else:
        raise ValueError('The basis type {} is not implemented'.format(basisType))
    return B
    
    
def read_raw_average(hx, samples=10, times_per_sample=5):
    """
    Take several raw readings from HX711 and return the average.
    Uses your hx.get_raw_data(times=...) function.
    """
    values = []
    k = 0
    while k < samples:
        v = hx.get_raw_data(times=times_per_sample)
        if v is not None:
            values.append(v)
        k += 1
    values = np.array(values).flatten()
    #print(values)
    return np.sum(values) / (samples*times_per_sample)

def read_raw_keep(hx, times_per_sample=5):
    """
    Return several raw readings from HX711.
    Uses your hx.get_raw_data(times=...) function.
    """
    v = hx.get_raw_data(times=times_per_sample)
    return v


def record_zero(
    hx,
    samples_per_weight=1000,
    data_filename='./myFile'
):
    """
    1) Ask user to place each known weight.
    2) Measure raw average for each weight.
    3) Append weight,raw_average to a text file.
    """
    hx.reset()
    print("=== RECORD ZERO ===")
    print(f"Data will be saved to '{data_filename}'.")
    print("Make sure the load cell is not loaded.\n")

    try:
        with open(data_filename, "w") as f:
            f.write("# weight_g,raw_average\n")
            input(f"When ready to sample, press Enter...")
            avg_raw = read_raw_average(hx, samples=samples_per_weight)
            f.write(f"Zero = {avg_raw}\n")

        print(f"Zero reading {avg_raw} saved to '{data_filename}' based on {samples_per_weight}x5 samples.")

    finally:
        GPIO.cleanup()
        

def record_calibration_points(
    hx,
    known_weights_grams,
    samples_per_weight=20,
    data_filename='./myFile'
):
    """
    1) Ask user to place each known weight.
    2) Measure raw average for each weight.
    3) Append weight,raw_average to a text file.
    """
    hx.reset()
    print("=== RECORD CALIBRATION DATA ===")
    print(f"Data will be saved to '{data_filename}'.")
    print("Make sure the load cell is stable and on a firm surface.\n")

    try:
        with open(data_filename, "w") as f:
            f.write("# weight_g,raw_average\n")
            for w in known_weights_grams:
                input(f"Place {w} g on the load cell, "
                      f"wait for it to settle, then press Enter...")
                avg_raw = read_raw_average(hx, samples=samples_per_weight)
                print(f"  Raw reading for {w} g: {avg_raw:.0f}")
                f.write(f"{w},{avg_raw}\n")

        print(f"\nCalibration data saved to '{data_filename}'.")

    finally:
        GPIO.cleanup()
        
def record_calibration_points_balance(
    hx_list,
    known_weights_grams,
    samples_per_weight=20,
    data_filename='./myFile',
    call_index = 0,
    N_call = 1,
):
    """
    
    1) Ask user to place each known weight.
    2) Measure raw average for each weight.
    3) Append weight,raw_average to a text file.
    
    Inputs: 
    samples_per_weight: int: nb of samples (divided by 5) taken for each weight test
    """
    N = len(hx_list)
    if N !=8:
        print("Care you are not using the 8 load cells of the balance")
    
    if call_index == 0:
        print("Resetting hxs ...")
        for hx in hx_list:
            hx.reset()
        print("Resetting hxs completed.")

    print("=== RECORD CALIBRATION DATA ===")
    print(f"Data will be saved to '{data_filename}'.")
    print("Make sure the load cell is stable and on a firm surface.\n")
    
    avg_raw_weight = [] # nbWeightx1
    try:
        for w in known_weights_grams:
            input(f"Place {w} g on the load cell, "
                  f"wait for it to settle, then press Enter...")
            avg_raw_hx = []     # 8x1
            for i in range(N):
                print("Recording for load cells {}/{}".format(i,N))
                avg_raw_hx.append(read_raw_average(hx_list[i], samples=samples_per_weight))
                print(avg_raw_hx[i])
            avg_raw_weight.append(avg_raw_hx)
        
        for j in range(len(known_weights_grams)):
            print(f"  Raw reading for {known_weights_grams[j]} g: {avg_raw_weight[j]} \n")
        
        print("Writing results ... \n")
        for i in range(N):
            with open(data_filename + '_' + hx_labels[i], "w") as f:
                f.write("# weight_g,raw_average\n")
                for j in range(len(known_weights_grams)): 
                    f.write(f"{known_weights_grams[j]},{avg_raw_weight[j][i]}\n")

        print(f"\nCalibration data saved to '{data_filename}'.")

    finally:
        if N_call == (call_index +1):
            GPIO.cleanup()
            
            
            
def record_calibration_points_balance_keepAllPoints(
    hx_list,
    known_weights_grams,
    samples_per_weight=20,
    data_filename='./myFile',
    call_index = 0,
    N_call = 1,
    cleanup_flag = True
):
    """
    
    1) Ask user to place each known weight.
    2) Measure raw average for each weight.
    3) Append weight,raw_average to a text file.
    
    Inputs: 
    samples_per_weight: int: nb of samples (divided by 5) taken for each weight test
    """
    N = len(hx_list)
    if N !=8:
        print("Care you are not using the 8 load cells of the balance")
    
    if call_index == 0:
        print("Resetting hxs ...")
        for hx in hx_list:
            hx.reset()
        print("Resetting hxs completed.")

    print("=== RECORD CALIBRATION DATA ===")
    print(f"Data will be saved to '{data_filename}'.")
    print("Make sure the load cell is stable and on a firm surface.\n")
    
    avg_raw_weight = [] # nbWeightx1
    try:
        for w in known_weights_grams:
            input(f"Place {w} g on the load cell, "
                  f"wait for it to settle, then press Enter...")
            avg_raw_hx = []     # 8x1
            for i in range(N):
                print("Recording for load cells {}/{}".format(i,N))
                avg_raw_hx.append(read_raw_keep(hx_list[i], times_per_sample=samples_per_weight))
                print(avg_raw_hx[i])
            avg_raw_weight.append(avg_raw_hx)
        
        for j in range(len(known_weights_grams)):
            print(f"  Raw reading for {known_weights_grams[j]} g: {avg_raw_weight[j]} \n")
        
        print("Writing results ... \n")
        for i in range(N):
            
            with open(data_filename + '_' + hx_labels[i], "w") as f:
                f.write("# weight_g,raw_average\n")
                for j in range(len(known_weights_grams)): 
                    f.write(f"{known_weights_grams[j]},{','.join(map(str, avg_raw_weight[j][i]))}\n")
                    #f.write(f"{known_weights_grams[j]},{avg_raw_weight[j][i]}\n")

        print(f"\nCalibration data saved to '{data_filename}'.")

    finally:
        if N_call == (call_index +1) and cleanup_flag:
            GPIO.cleanup()
            
def simpelCheck(
    hx_list,
    samples_per_weight=20,
):
    """
    
    1) Ask user to place each known weight.
    2) Measure raw average for each weight.
    3) Append weight,raw_average to a text file.
    
    Inputs: 
    samples_per_weight: int: nb of samples (divided by 5) taken for each weight test
    """
    N = len(hx_list)
    if N !=8:
        print("Care you are not using the 8 load cells of the balance")
        
    print("Resetting hxs ...")
    for hx in hx_list:
        hx.reset()
    print("Resetting hxs completed.")

    print("=== RECORD CALIBRATION DATA ===")
    print("Make sure the load cell is stable and on a firm surface.\n")
    
    avg_raw_weight = [] # nbWeightx1
    avg_raw_hx = []     # 8x1
    
    values = []
    try:
        while True:
            
            # ~ for i in range(len(hx_list)):
            values.append(hx_list[1].get_raw_data(times=5))
                #values.append(read_raw_average(hx_list[i],samples=1, times_per_sample=5))
                
            print(values[-1])
            
            time.sleep(0.2)

    except KeyboardInterrupt:
        print("Stopping.")
    
    # ~ try:
        # ~ while True:
            # ~ for i in range(N):
                # ~ print("Recording for load cells {}/{}".format(i,N))
                # ~ avg_raw_hx.append(read_raw_average(hx_list[i], samples=samples_per_weight))
                # ~ print(avg_raw_hx[i])
            # ~ avg_raw_weight.append(avg_raw_hx)
        
    # ~ except KeyboardInterrupt:
        # ~ print("Stopping.")    
        # ~ GPIO.cleanup()


penalty = 0 #0.00001 #0.01 #5e-4



def scale_basis(B,scaling_type = 'min_max'):
    '''
    B: np.array: input
    scaling_type: np.array: type of scaling
    '''
    
    # Scaling choice
    if scaling_type == "min_max":
        scaler = MinMaxScaler()
    elif scaling_type == "standard": 
        scaler = StandardScaler()
    elif scaling_type == "none": 
        scaler = 'dummy'
    else:
        raise ValueError(f"Scaling_type must be min_max, standard or none")
    
    # Apply scaling
    if scaling_type != "none":
        B = scaler.fit_transform(B)
    else:
        print('No scaling applied on the bases \n') 
    
    return  B, scaler
        
def Ridge_reg(B, y, alpha=0.01, scaling_type = 'min_max'):
    '''
    B: np.array: input
    y: np.array: output
    '''
        
    # Basis scaling
    B, scaler = scale_basis(B,scaling_type = scaling_type)
    
    
    Rid = Ridge(fit_intercept=False, alpha=alpha)
    Rid.fit(B, y)
    w_reg_R = Rid.coef_
    y_hat_R = Rid.predict(B)
    return Rid, scaler
    
            
def compute_calibration_from_file(
    data_filename='./myInputFile',
    coeffs_filename='./myOutputFile'
):
    """
    1) Read calibration_data.txt (weight_g,raw_average pairs).
    2) Compute linear coefficients a, b such that:
           weight_g = a * raw + b
    3) Save a and b to calibration_coeffs.txt.
    """
    # Load data
    weights = []
    raws = []
    with open(data_filename, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) != 2:
                continue
            w = float(parts[0])
            r = float(parts[1])
            weights.append(w)
            raws.append(r)

    if len(weights) < 2:
        raise RuntimeError("Not enough calibration points in file.")

    n = len(weights)
    x = raws
    y = weights

    sum_x = sum(x)
    sum_y = sum(y)
    sum_xx = sum(val * val for val in x)
    sum_xy = sum(x[i] * y[i] for i in range(n))

    denom = (n * sum_xx - sum_x * sum_x)
    if denom == 0:
        raise RuntimeError(
            "Calibration failed: denominator is zero.\n"
            "Check that raw readings differ for different weights."
        )

    a = (n * sum_xy - sum_x * sum_y) / denom   # grams per count
    b = (sum_y - a * sum_x) / n                # grams offset

    print("=== CALIBRATION COEFFICIENTS ===")
    print(f"a (grams per count) = {a}")
    print(f"b (grams offset)    = {b}")
    print(f"\nSaving to '{coeffs_filename}'")

    with open(coeffs_filename, "w") as f:
        f.write(f"a={a}\n")
        f.write(f"b={b}\n")

    return a, b
    
def load_calibration_coeffs(coeffs_filename='./myOutputFile'):
    """Load a and b from calibration_coeffs.txt."""
    a = None
    b = None
    with open(coeffs_filename, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("a="):
                a = float(line.split("=", 1)[1])
            elif line.startswith("b="):
                b = float(line.split("=", 1)[1])
    if a is None or b is None:
        raise RuntimeError("Could not read a and b from coeffs file.")
    return a, b
    
def read_weight(hx, a,b, samples_per_weight = 10):
    """Compute the weight using a linear function based on the coefficient a and b"""
    hx.reset()
    avg_raw = read_raw_average(hx, samples=samples_per_weight)
    w = a * avg_raw + b
    return w

