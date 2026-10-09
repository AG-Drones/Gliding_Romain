'''
This file allows to:
1) Read calibration data
2) Fitler calibration data (some spurious spikes are sometimes ouput by the load cells)
3) Do the regression
4) Plot some stuffs
(I quickly comment this files; forgive me for the typos :)) 
'''
import matplotlib.pyplot as plt
import joblib
import numpy as np

import sys
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from TOOLBOX.UTILS.utils import read_data_calibration_keepAll, build_basis, Ridge_reg, removeOutlierFilter, plotLCRawData


####### INPUT ####
cal_nb = 37


# Accronym to identify the 8 load cells:
# 1st letter: D = Downstream / U = Upstream
# 2nd letter: L =  Left / R = Right
# 3rd letter: D = Drag / L = Lift
#hx_labels = ['DRD','DRL','URL','URD','DLD','DLL','ULL','ULD']
hx_labels = ['DRL','URL','URD','DLD','DLL','ULL','ULD']
#hx_labels = ['DRD','DRL','URL','URD']

lift_LC   = np.array([0,1,1,0,0,1,1,0]).astype(bool)
drag_LC   = np.logical_not(lift_LC).astype(int)

Nl = len(hx_labels) # number of load cells

##### Calibration #5 - lift, drag and moment, wing included. Those are the reference data
calibration_name = 'CALIBRATION_{}'.format(cal_nb)
root             = '../data/CALIBRATION_{}/'.format(cal_nb)
path = ['ZERO/','LD/','MOMENT/'] #,'PURE_MOMENT/']
for i in range(len(path)):
    path[i] = root +  path[i]
folder_out = '../data/weight_output/' + calibration_name + '/lc_reduced/' #reduced_minmax_alpha10/'

folder_out_abs = os.path.abspath(folder_out)

os.makedirs(folder_out, exist_ok=True)

Nout = 3

plt.close('all')

#%%  Training

# Flag to remove 0 offset from data: the offset correspond to the plate supporting the weight
remove_offset = True

apply_dynamic_diff = False # calibration of the calibration flag

#%% Read in/out data
# X = raw_measuredMass
# Y = force_arr

#### CALIBRATION  5
X, Y, meanOffset, indCal_list = read_data_calibration_keepAll(path, remove_offset = remove_offset, verbose=True)
Nw = Y.shape[1]
plotLCRawData([np.arange(X.shape[1])], [X], label=['ref'])


#%% Remove outlier - other version
# This is another way of doing it, using a median filter
X_clean = removeOutlierFilter(X,threshold=0,threshold_border=0)
Y_clean = Y

#%% Replace X and Y with their filtered version

X = X_clean 
Y = Y_clean

#%% Plot all the sorted filtered data
# Sanity check to see if all the measurement 'look' ok

# Just for plot purposes
# False: keep the data in the order they were colleced
# True: order the data in ascending order
sort=False 



#%% Train/test separation
# Here we separate the whole calibration data into 
# 1) Training data set: used to find the w from Y=wX
# 2) Testing data set: used to verify whether w is also working with unseen data
from sklearn.model_selection import train_test_split
rand_state =  3  # np.random.randint(100)  - was using 3 for plotting results
test_size = 0.15 #15 %


X_train,       X_test,       Y_train_lift, Y_test_lift = train_test_split(X.T, Y[0,:], test_size=test_size, random_state=rand_state)
X_train_check, X_test_check, Y_train_drag, Y_test_drag = train_test_split(X.T, Y[1,:], test_size=test_size, random_state=rand_state)

if Nout==3:
    X_train_check, X_test_check, Y_train_moment, Y_test_moment = train_test_split(X.T, Y[2,:], test_size=test_size, random_state=rand_state)

if Nout==2:
    Y_train = np.vstack((Y_train_lift,Y_train_drag))
    Y_test  = np.vstack((Y_test_lift,Y_test_drag))
elif Nout==3:
    Y_train = np.vstack((Y_train_lift,Y_train_drag,Y_train_moment))
    Y_test  = np.vstack((Y_test_lift,Y_test_drag,Y_test_moment))

if not np.array_equal(X_train, X_train_check):
    if not np.array_equal(X_test, X_test_check):
        raise("Train/test splitting is not consisten btween lift and drag axis")


N_train = len(X_train)
N_test = len(X_test)

#### Renaming 
X = X_train.T
Y = Y_train
X_test = X_test.T

print(' ============ \n Calibration data separated in {} training points and {} testing points \n ============'.format(N_train,N_test))

#%% Ridge regression: output weights w matrix (2x8)
scaling_type = 'none' #'none' 'min_max' 'standard'                                            # basis scaling
alpha        = 0.1 #0.1 or 0.01 penalty
allow_bias   = True # allow b in Ax + b
mom_model    = True

### Build input basis matrix
# Note: nothing prevents us to build 'fancy' X matrix
# What we have seen until now is X=[data_lc_0, data_lc_1, ...]
# but maybe X=[data_lc_0^2, data_lc_1^2, ...] works better

basis_type = 'lc_reduced'              # 'lc' 'lc_reduced 'lc_cross_lr' 'lc_cross'
B = build_basis(X,basis_type)  # returns X if basis_type = 'lc'
### Perform ridge regression [L,D,M] = w*X
model, scaler = Ridge_reg(B.T, Y.T, alpha=alpha,allow_bias=allow_bias, scaling_type=scaling_type) # scaling + ridge
#### Other way: two separate models:  [L,D] = w_0*X and [M] = w_1*X 
if mom_model:
    model, scaler         = Ridge_reg(B.T, Y[:2].T, alpha=alpha,allow_bias=allow_bias, scaling_type=scaling_type) # scaling + ridge
    # the moment model is actually not needed since we are not using the moment 
    model_mom, scaler_mom = Ridge_reg(B.T, Y[-1].T, alpha=alpha,allow_bias=allow_bias, scaling_type=scaling_type) # scaling + ridge

w = model.coef_
b = model.intercept_
print("Bias vector: ", b)

#%% Plot ridge on training data
# Check how good is the regression performing

if (scaling_type != 'None') and (scaling_type != 'none'):
    xTrain_scaled = scaler.transform(B.T)
else:
    xTrain_scaled = B.T # avoid scaling when not needed
    
LDTrain 	  = model.predict(xTrain_scaled)
LDTrain       = LDTrain.T

if mom_model:
    LDTrain_mom 	  = model_mom.predict(xTrain_scaled)
    LDTrain_mom       = LDTrain_mom.T

title_list = ['lift','drag', 'moment']
fig,axs = plt.subplots(1,Nout)
for i in range(Nout):
    axs[i].set_title(title_list[i])
    j = np.argsort(Y[i,:])
    axs[i].plot(Y[i,j],'-ok',label='True')
    if mom_model and (i == (Nout-1)):
        print('Using mom model for plot')
        axs[i].plot(LDTrain_mom[j],'b',label='Model')
    else:
        axs[i].plot(LDTrain[i,j],'b',label='Model')
    axs[i].set_ylabel("Imposeg weight (g)")
    axs[i].set_xlabel("Sample number")
    axs[i].legend()
    axs[i].grid(True)

#%% Exporting

if apply_dynamic_diff:
     print('\n Exporting with offset \n')
     joblib.dump(scaler,folder_out + 'x_scaler_offseted.joblib')
     joblib.dump(model, folder_out + 'ridge_model_offseted.joblib')
    
     joblib.dump(scaler_mom,folder_out + 'x_scaler_mom_offseted.joblib')
     joblib.dump(model_mom, folder_out + 'ridge_model_mom_offseted.joblib')
else:
     print('\n Exporting without offset \n')
     joblib.dump(scaler,folder_out + 'x_scaler.joblib')
     joblib.dump(model, folder_out + 'ridge_model.joblib')
   
     joblib.dump(scaler_mom,folder_out + 'x_scaler_mom.joblib')
     joblib.dump(model_mom, folder_out + 'ridge_model_mom.joblib')

print('Weight has been saved in', folder_out)
print("Weight shape: ", w.shape) #,ld_pred.shape)
print("Weight:",  w)

#%% Test dataset - scikit splitting
# Test the regression capabilities on unseen data

# Build test bases
Btest = build_basis(X_test, basis_type)

# Basis scaling
if (scaling_type != 'None') and (scaling_type != 'none'):
    xTest_scaled = scaler.transform(Btest.T)
else:
    xTest_scaled = Btest.T

LDTest 		 = model.predict(xTest_scaled)
LDTest = LDTest.T

fig, axs = plt.subplots(1, 2,constrained_layout=True)
axs[0].set_title('Lift')
j = np.argsort(Y_test[0,:])
axs[0].plot(Y_test[0,j],'-ok',label='True')
axs[0].plot(LDTest[0,j],'-ob',label='Model prediction {}'.format(basis_type))
axs[0].set_xlabel('Sample number')
axs[0].set_ylabel('Lift [g]')
axs[0].legend()
axs[0].grid(True)
axs[1].set_title('Drag')
j = np.argsort(Y_test[1,:])
axs[1].plot(Y_test[1,j],'-ok',label='True')
axs[1].plot(LDTest[1,j],'-ob',label='Model prediction {}'.format(basis_type))
axs[1].set_xlabel('Sample number')
axs[1].set_ylabel('Drag [g]')
axs[1].grid(True)
axs[1].legend()

plt.show()


#%% Article
save_article = False
if save_article == True:
    fontsize =18
    
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    
    fig, axs = plt.subplots(1, 2,figsize =(8,4), constrained_layout=True)
    axs[0].set_title('Training',fontsize=fontsize)
    j = np.argsort(Y_test[0,:])
    axs[0].plot(Y[0,:],LDTrain[0,:],'ob',label='Lift')
    axs[0].plot(Y[1,:],LDTrain[1,:],'or',label='Drag')
    axs[0].set_xlabel('Reference (g)',fontsize=fontsize)
    axs[0].set_ylabel('Mesurement (g)',fontsize=fontsize)
    axs[0].legend(fontsize=fontsize)
    axs[0].grid(True)
    axs[1].set_title('Testing',fontsize=fontsize)
    j = np.argsort(Y_test[0,:])
    axs[1].plot(Y_test[0,j],LDTest[0,j],'ob',label='Lift')
    axs[1].plot(Y_test[1,j],LDTest[1,j],'or',label='Drag')
    axs[1].set_xlabel('Reference (g)',fontsize=fontsize)
    axs[1].set_ylabel('Mesurement (g)',fontsize=fontsize)
    axs[1].legend(fontsize=fontsize)
    axs[1].grid(True)
    plt.savefig('C:/Users/poletti/OneDrive - vki.ac.be/PostDoc/ARTICLES/experiment/calibration.pdf')
    
    from scipy.stats import pearsonr
    #train
    rl_train, pl_train = pearsonr(LDTrain[0,:], Y[0,:])
    rd_train, pd_train = pearsonr(LDTrain[1,:], Y[1,:])
    #test
    rl_test, pl_test = pearsonr(LDTest[0,j], Y_test[0,j])
    rd_test, pd_test = pearsonr(LDTest[1,j], Y_test[1,j])

#plotLCRawData([np.arange(X.shape[1])], [X],label=['raw data'])
#%% Report

print(" ===== Calibration report =====")
print("Number of calibration points",X.shape[1])
print("Weight:",  w)
print(" ===== ================== ===== \n")
