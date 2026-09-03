# -*- coding: utf-8 -*-
"""
Created on Sun Feb 15 18:09:20 2026

This file contain functions that are used in the post-process script

@author: poletti
"""


import time
import matplotlib.pyplot as plt
from itertools import product
import joblib
import numpy as np
from scipy.interpolate import interp1d
import os

from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler,StandardScaler

from sklearn.ensemble import IsolationForest
from sklearn.svm import SVR

from scipy.signal import medfilt,butter, filtfilt

hx_labels = ['DRD','DRL','URL','URD','DLD','DLL','ULL','ULD']
base_colors = ['b', 'r', 'g', 'c', 'm', 'y', 'k']

#%% Miscellaneous

def av_mat(X,nRepeat):
    '''
    This function takes an matrix/vector X = [X_1,X_2,X_3,...,X_nRepeat]
    where nRepeat is the number of the (same) experiment performed and X_i 
    contains the data from one test where the pitch angle is varied from a to b
    The function returns Xav ; the average over the pitch angle
    '''
    Np = int(X.shape[-1]/nRepeat) # number of pitch angle
    
    if len(X.shape) == 2 : # = load cell matrix
        nl = X.shape[0]
        Xav = np.zeros((nl,Np))
        for i in range(Np):
            Xav[:,i] = np.mean(X[:,i::Np],axis=1)
    elif len(X.shape) == 1: # = pitch angle vector
        Xav = np.zeros(Np)
        for i in range(Np):
            Xav[i] = np.mean(X[i::Np])
    else:
        raise ValueError('Shape of X not take into account')
        
    return Xav

def print_error(Y_pred,Y_true):
    '''
    Weighted absolute percentage error
    This error type avoid division by Y_true which is problematic when = 0
    '''
    err = np.sum(np.abs(Y_pred-Y_true))/np.sum(Y_true)*100
    print(" ==== \n Total error: {} \% \n ==== ".format(err))
       
#%% 

def scale_basis(B,scaling_type = 'min_max'):
    '''
    Rescale the feature from the input matrix (load cell raw data)
    Input:
        B: np.array: input
        scaling_type: np.array: type of scaling
    Output: 
        - B: np.array: scaled input matrix
        - scaler: Scikit scaler pointer
    '''
    
    # Scaling choice
    if scaling_type == "min_max":
        scaler = MinMaxScaler()
    elif scaling_type == "standard": 
        scaler = StandardScaler()
    elif scaling_type == "none": 
        scaler = 'none'
    else:
        raise ValueError("Scaling_type must be min_max, standard or none")
    
    # Apply scaling
    if scaling_type != "none":
        B = scaler.fit_transform(B)
    else:
        print('No scaling applied on the bases \n') 
    
    return  B, scaler
        
def Ridge_reg(B, y, alpha=0.01, allow_bias = True, scaling_type = 'min_max'):
    '''
    Input: 
        B: np.array: input matrix
        y: np.array: ouput matrix
    Returns
    -------
        Rid: Scikit object containing the 
        scaler: Scikit pointer to the scaling
    '''
        
    # Basis scaling
    B, scaler = scale_basis(B,scaling_type = scaling_type)
    
    
    Rid = Ridge(fit_intercept=allow_bias, alpha=alpha)
    Rid.fit(B, y)
    # w_reg_R = Rid.coef_
    # y_hat_R = Rid.predict(B)
    return Rid, scaler

def build_basis(X,basisType):
    '''
    Build the feature matrix used for the regression. If basicType == lc, B=input matrix
    Input:
        B: np.array: input matrix
        basisType: Str: type of basis used to build the feature matrix
    Returns
    -------
        B: Feature matrix
    '''
    if basisType == 'lc':
        B = X
    elif basisType == 'lc_reduced':
        B = X[4:,:]
        print('You are using only 4 out of the 8 LC')
    elif basisType == 'lc_test':
        ind = np.random.choice(8, 4, replace=False).tolist()
        B = X[ind,:]
        print('You are using only 4 out of the 8 LC')
    elif basisType == 'lc_reduced_mot':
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
    
def rawToForce(X,ridge_model,scaler='none',basis_type='lc'):
    '''
    Transform X (8xNt), the voltage measured by the Nl load cells,
    into Y (2xNt), the lift and drag forces (g) using the ridge model
    
    Parameters
    ---------- 
        X: np.array: input matrix
        ridge_model: Scikit object: regressor function
        
    Returns
    -------
        LD_mat: np.array: force matrix (lift and drag)
    '''
    B = build_basis(X,  basis_type)
    # Feature matrix scaling
    if (scaler != 'None') and (scaler != 'none'):
        x_scaled = scaler.transform(B.T)
    else:
        x_scaled = B.T
    # Lift/Drag
    LD_mat 		 = ridge_model.predict(x_scaled)
    
    return LD_mat.T

def outlierFilter(X,Y,filterType,parameters = [0.05,0],accept_marginsvr=True,alwaysKeepFirst=0, overWriteFirstAndLast = 0, verbose=True):
    '''
    Filter outlier from input data
    Parameters
    ---------- 
        X,Y: np.array
        filterType: type of filer

    Returns
    -------
        mask: np.array: 1 and 0 vector, 0 flagging outliers
    '''
    if filterType == 'forest':
        iso = IsolationForest(contamination=parameters[0], random_state=parameters[1])
        mask = iso.fit_predict(X.T) == 1
    elif filterType == 'percentile':
        # Percentile not appropriate for this kind of data because
        # for example, LC DRL has mostly negative value except for some test
        # hence it puts the Q3 thresh too low
        Q1 = np.percentile(X, 20, axis=1,keepdims=True)
        Q3 = np.percentile(X, 80, axis=1,keepdims=True)
        IQR = Q3 - Q1

        bottom_thres = Q1 - 1.5 * IQR
        top_thres    = Q3 + 1.5 * IQR

        mask = np.all(
            (X >= bottom_thres) &
            (X <= top_thres),
            axis=0
        )
    elif filterType == 'svr':
        
        Nl = X.shape[0]
        indCal_list = parameters[2]
        mask_tot = np.zeros(0)
        
        # Hardcoding: used to check if first and last points are outliers
        p = 0.5
        lowestPercentage  = 1-p
        largestPercentage = 1+p
        
        scaler = MinMaxScaler()
        X = scaler.fit_transform(X.T)
        X = X.T
        
        for i in range(len(indCal_list)-1): # Loop over all the calibration tests
            
            istart = indCal_list[i]
            iend = indCal_list[i+1]
            
            
            lc_raw = X[:,istart:iend]
            lc_raw = lc_raw[:,alwaysKeepFirst:] # remove the first entry from the svr filtering
            
            # Only used for first point selection. Keep only the lift or the drag, based on which was varied
            # If both are varied, chose one the other indefferently
            ind_row = np.argmax(np.mean(np.diff(Y[:,istart:iend],axis=1),axis=1))
            out_raw = Y[ind_row,istart:iend]
            out_raw = out_raw[alwaysKeepFirst:]
            # if np.mean(np.diff(Y[0,istart:iend]))>np.mean(np.diff(Y[1,istart:iend])):
            #     out_raw = Y[0,istart:iend]
            #     out_raw = out_raw[alwaysKeepFirst:]
            # else:
            #     out_raw = Y[1,istart:iend]
            #     out_raw = out_raw[alwaysKeepFirst:]
            
            xdum = np.arange(np.shape(lc_raw)[1])            
            xdum = np.atleast_2d(xdum).T
            mask = np.ones(np.shape(lc_raw)[1]) == 1
            for j in range(Nl): # Loop over the LC
                svr = SVR(kernel="linear", C=parameters[0], epsilon=parameters[1])
                svr.fit(xdum, lc_raw[j,:])     
            
                lc_raw_pred = svr.predict(xdum)
                residuals = np.abs(lc_raw[j,:] - lc_raw_pred)
                mask_tmp = residuals <= svr.epsilon
                
                if accept_marginsvr:
                    mask_tmp_forSlope = np.copy(mask_tmp)
                    mask_tmp_forSlope[0] =False
                    mask_tmp_forSlope[-1] =False
                    avgSlope_insidepoint = np.mean(np.diff(lc_raw[j,mask_tmp_forSlope])/np.diff(out_raw[mask_tmp_forSlope]))
                    
                    slope0 = (lc_raw[j,1] - lc_raw[j,0])/(out_raw[1]-out_raw[0]) # slope btween first and second point
                    if lowestPercentage<slope0/avgSlope_insidepoint<largestPercentage: # slope ~ avg slope: safe to keep the point
                        mask_tmp[0] = True
                    slopef = (lc_raw[j,-1] - lc_raw[j,-2])/(out_raw[-1]-out_raw[-2]) # slope btween first and second point
                    if lowestPercentage<slopef/avgSlope_insidepoint<largestPercentage: # slope ~ avg slope: safe to keep the point
                        mask_tmp[-1] = True
                    mask_tmp[0] = True
                    mask_tmp[-1] = True
                
                mask = mask & mask_tmp
                
            if overWriteFirstAndLast:
                mask[0]  = 1
                mask[-1] = 1
                
            if alwaysKeepFirst:
                mask = np.concatenate((np.array([1]),mask)) # Inject the first entry that was ignored from the filtering
            mask_tot = np.concatenate((mask_tot,mask))
        mask = mask_tot
    else:
        raise ValueError('{} filter type is not implemented yet'.format(filterType))

    if verbose:
        print("===== Outlier  status ====")
        print("Number of input data per LC w/ outlier: ",len(mask_tot))
        print("Number of input data per LC w/o outlier: ",int(np.sum(mask_tot)))
        print("==========================")

    
    return mask.astype(bool)
    
def filterLiftMPC(L_vec,L_ref_k,th = 0.5):
	'''

	Parameters
	----------
	X : array
		8xNpoint.

	Returns
	-------
	None.

	'''

	L_vec_filtered = []
	for k in range(len(L_vec)):
		L_vec_k = L_vec[k]
		if L_ref_k >0 and ((1-th)*L_ref_k < L_vec_k <(1+th)*L_ref_k):
			L_vec_filtered.append(L_vec_k)
		elif L_ref_k <0 and ((1+th)*L_ref_k < L_vec_k <(1-th)*L_ref_k):
			L_vec_filtered.append(L_vec_k)
		else:
			print('Measurement {} with L = {} excluded while Lref ={}'.format(k,L_vec_k,L_ref_k))
		
	if len(L_vec_filtered) == 0:
		j = np.argmin(np.abs(L_vec - L_ref_k))
		L_vec_filtered = L_vec[j]
		print('All measurement were outliers, taking measurement {} which is the closest to the reference'.format(j))
		
	return L_vec_filtered

def removeOutlierFilter(X,kernel_size=5):
    '''
    Remove the outlier using a median-based filter. Do this using load cell by
    load cell
    Parameters
    ----------
    X : array
        8xNpoint.

    Returns
    -------
    None.

    '''
    
    X_filtered = np.copy(X)
    for i in range(X.shape[0]):
        X_filtered[i,:] = medfilt(X[i,:], kernel_size=kernel_size)
        
    return X_filtered
        
def low_pass_filter(X, alpha=0.1):
    """
    Simple exponential low-pass filter.
    
    :param data: list or iterable of numbers
    :param alpha: smoothing factor (0 < alpha < 1)
    :return: filtered data list
    """
    
    X_filtered = np.copy(X)
    
    for i in range(X.shape[0]):
        filtered = []
        data = X[i,:]
        y = data[0]  # initialize with first value
        
        for x in data:
            y = alpha * x + (1 - alpha) * y
            filtered.append(y)
        X_filtered[i,:] = np.array(filtered)
        
    return X_filtered  


def butter_lowpass_filter(X, cutoff, fs, order=4):
    """
    Butterworth low-pass filter.
    
    :param data: array-like signal
    :param cutoff: cutoff frequency (Hz)
    :param fs: sampling frequency (Hz)
    :param order: filter order
    :return: filtered signal
    """
    
    X_filtered = np.copy(X)
    
    for i in range(X.shape[0]):
        data = X[i,:]
        
        nyquist = 0.5 * fs
        normal_cutoff = cutoff / nyquist
        
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        X_filtered[i,:] = filtfilt(b, a, data)
    
    return X_filtered

def low_pass_filter_y(data, alpha=0.05):
    filtered = np.copy(data)
    y = data[:,0]
    for i in range(data.shape[1]):
        x = data[:,i]
        y = alpha * x + (1 - alpha) * y
        filtered[:,i]=y
    return np.array(filtered)
#%% Correct calibration


def correct_calibration(Xin,Xout,order=1):
    '''
    Compute the regression coefficient between two calibration data
    Parameters
    ----------
    Xin : np.array
        input matrix containing the calibration data from the reference day.
    Xout : TYPE
        input matrix containing the calibration data from the current day.
    order : scalar, optional
        regression order. The default is 1.

    Returns
    -------
    coeffs : TYPE
        coefficients of the regression.

    '''
    coeffs = []
    for i in range(Xin.shape[0]):
        coeffs.append(np.polyfit(Xin[i,:],Xout[i,:],order))
    return coeffs
    
    

#%% Polars

# def load_data_compute_polars(folder_polar,duty_cycle_list,nRepeat_Wind):
#     Y_pitch, pitch_list, dt_label = [], [], []
#     X_pitch, Y_pitch_flow  = [], []
#     for i in range(len(duty_cycle_list)): # loop over the differnt wind tests
    
        
#         # Load data
#         X_tmp     = np.load(folder_polar + 'X_d{}_n{}_polar.npy'.format(duty_cycle_list[i],nRepeat_Wind))
#         pitch_tmp = np.load(folder_polar + 'angle_d{}_n{}_polar.npy'.format(duty_cycle_list[i],nRepeat_Wind))
#         print(X_tmp.shape)
#         X_tmp = X_tmp[1:].T # first line is a zero in the saved matrix
#         Np = int(X_tmp.shape[-1]/nRepeat_Wind) # number of pitch angle
    
        
    
#         # Averaging over the 'nRepeat_Wind' tests
#         Xav = av_mat(X_tmp,nRepeat_Wind)
#         pitch_av = av_mat(pitch_tmp,nRepeat_Wind)
        
        
#         # Wing weight offset
#         if duty_cycle_list[i] == 0:
#             X_noFlow     = Xav
#             pitch_noFlow = pitch_av
#             LD_noFlow    = rawToForce(X_noFlow,ridge_model,basis_type=basis_type,scaler=scaler)
    
#             sort_idx            = np.argsort(pitch_noFlow)
#             pitch_noFlow_sorted = pitch_noFlow[sort_idx]
#             LD_noFlow_sorted    = LD_noFlow[:,sort_idx]
        
#             # Obtain the interpolant: either 'linear', 'quadratic', 'cubic'
#             L_interp_noFlow = interp1d(pitch_noFlow_sorted, LD_noFlow_sorted[0,:], kind='cubic', fill_value="extrapolate")
#             D_interp_noFlow = interp1d(pitch_noFlow_sorted, LD_noFlow_sorted[1,:], kind='cubic', fill_value="extrapolate")
        
#         if duty_cycle_list[i] > 0:
#             # Save each wind data in a list
#             X_pitch.append(Xav)    
#             pitch_list.append(pitch_av)
    
#             dt_label.append('duty = ' + str(duty_cycle_list[i]) + '%')
        
#             # Convert into force using the ridge regression model 
#             LD = rawToForce(X_pitch[-1],ridge_model,basis_type=basis_type,scaler=scaler)
#             Y_pitch_flow.append(LD)
    
#     return X_pitch, Y_pitch


def computeCoeffPolar(polarPitch,polarForce,polynomialOrder = 3, export=True,folder_out='./',name = 'polar_x',polarType='pitch'):
    '''
    Do a regression between the pitch angle and the force
    Parameters
    ----------
    polarPitch : np.array
         Array containing pitch values (e.g. np.linspace(-15,15,31))
    polarForce : np.array
        Force (lift or drag) measured at the respective pitch angle.
    polynomialOrder : TYPE, optional
        DESCRIPTION. The default is 3.
    export : TYPE, optional
        DESCRIPTION. The default is True.
    folder_out : TYPE, optional
        DESCRIPTION. The default is './'.
    name : TYPE, optional
        DESCRIPTION. The default is 'polar_x'.
    polarType : TYPE, optional
        if pitch compute coefficients in the direction: pitch=f(force). The default is 'pitch'.

    Returns
    -------
    coeffs : TYPE
        DESCRIPTION.

    '''
    if polarType == 'pitch':
        coeffs = np.polyfit(polarForce,polarPitch,polynomialOrder)
    else:
        coeffs = np.polyfit(polarPitch,polarForce,polynomialOrder)
    
    os.makedirs(folder_out, exist_ok=True)
    
    # Export
    np.save(folder_out + name + '_' + polarType + '.npy',coeffs)
    
    return coeffs


def plotLCRawData(pitch, X,label=['ref']):
    '''
    Plot the raw data from the 8 load cells, each in a subplot

    Parameters
    ----------
    pitch : TYPE
        DESCRIPTION.
    X : TYPE
        DESCRIPTION.
    label : TYPE, optional
        DESCRIPTION. The default is ['ref'].

    Returns
    -------
    None.

    '''
    fig, axs = plt.subplots(4, 2, constrained_layout=True) # sharey=True
    axs = axs.flatten()
    
    # convert into list in case only one element is plot
    if not isinstance(X, list):
        X = [X]; pitch = [pitch]
        
    if len(label) != len(X):
        label = []
        for i in range(len(X)):
            label += str(i+1)
            
    cList = [base_colors[i % len(base_colors)] for i in range(len(label))]

        
    for i in range(8):
        for j in range(len(label)):
            axs[i].plot(pitch[j],X[j][i,:],c=cList[j],label=label[j],linewidth=3)
        axs[i].set_title(f"{hx_labels[i]}")
        axs[i].set_ylabel("Raw LC signal")
        axs[i].set_xlabel("pitch (deg)")
        axs[i].grid(True)
        axs[i].legend()
    plt.show() 



def plotPolarsData(duty_cycle_list,pitch_list,Y_pitch_flow,L_interp_noFlow,D_interp_noFlow,npolars = 1):
	'''
		Plot the polars and overlapped them for the different fan velocity

		Parameters
		----------
		duty_cycle_list : TYPE
			DESCRIPTION.
		pitch_list : TYPE
			DESCRIPTION.
		Y_pitch_flow : TYPE
			DESCRIPTION.
		L_interp_noFlow : TYPE
			DESCRIPTION.
		D_interp_noFlow : TYPE
			DESCRIPTION.

		Returns
		-------
		None.

		'''
	if npolars == 1:
		fig, axes = plt.subplots(1, 2, figsize=(15, 4))
		for i in range(len(duty_cycle_list)):    
			axes[0].plot(pitch_list[i],(Y_pitch_flow[i][0, :]-L_interp_noFlow(pitch_list[i])),label=str(duty_cycle_list[i]))
			axes[1].plot(pitch_list[i],(Y_pitch_flow[i][1, :]-D_interp_noFlow(pitch_list[i])),label=str(duty_cycle_list[i]))
			axes[0].legend(); axes[1].legend()
			axes[0].set_ylabel("Lift (g)")
			axes[1].set_ylabel("Drag (g)")
			axes[0].set_xlabel("Pitch angle (deg)")
			axes[1].set_xlabel("Pitch angle (deg)")
			# axes[0].set(xlim=(pitch_list[0][0],pitch_list[0][-1]), ylim=(Y_pitch[2][0, 0], Y_pitch[2][0, -1]))
			# axes[1].set(xlim=(pitch_list[0][0], pitch_list[0][-1]), ylim=(Y_pitch[2][1, 0], Y_pitch[2][1, -1]))
		plt.tight_layout()
		plt.show()
	else:
		colour_list = ['b','r','m','k']
		fig, axes = plt.subplots(1, 2, figsize=(15, 4))
		for j in range(len(pitch_list)):
			pitch_list_j     = pitch_list[j]
			Y_pitch_flow_j    = Y_pitch_flow[j]
			L_interp_noFlow_j = L_interp_noFlow[j]
			D_interp_noFlow_j = D_interp_noFlow[j]
			for i in range(len(duty_cycle_list)):    
				axes[0].plot(pitch_list_j[i],(Y_pitch_flow_j[i][0, :]-L_interp_noFlow_j(pitch_list_j[i])),label=str(duty_cycle_list[i]),c = colour_list[i])
				axes[1].plot(pitch_list_j[i],(Y_pitch_flow_j[i][1, :]-D_interp_noFlow_j(pitch_list_j[i])),label=str(duty_cycle_list[i]),c = colour_list[i])
				axes[0].legend(); axes[1].legend()
				axes[0].set_ylabel("Lift (g)")
				axes[1].set_ylabel("Drag (g)")
				axes[0].set_xlabel("Pitch angle (deg)")
				axes[1].set_xlabel("Pitch angle (deg)")
				# axes[0].set(xlim=(pitch_list[0][0],pitch_list[0][-1]), ylim=(Y_pitch[2][0, 0], Y_pitch[2][0, -1]))
				# axes[1].set(xlim=(pitch_list[0][0], pitch_list[0][-1]), ylim=(Y_pitch[2][1, 0], Y_pitch[2][1, -1]))
				plt.tight_layout()
		plt.show()
        
def loadPolarData(duty_cycle_list,nRepeat_Wind,ridge_dict,
                  interpolationKind = 'cubic',removeOulier = False,folder_polar='./'):       
    
    # Unwrap dictionnary
    ridge_model = ridge_dict['model']
    basis_type  = ridge_dict['basis_type']
    scaler      = ridge_dict['scaler']
    
    pitch_list = []
    X_pitch, Y_pitch_flow  = [], []
    for i in range(len(duty_cycle_list)): # loop over the differnt wind tests
        
        # Load data
        X_tmp     = np.load(folder_polar + 'X_d{}_n{}_polar.npy'.format(duty_cycle_list[i],nRepeat_Wind))
        pitch_tmp = np.load(folder_polar + 'angle_d{}_n{}_polar.npy'.format(duty_cycle_list[i],nRepeat_Wind))
        X_tmp = X_tmp[1:].T # first line is a zero in the saved matrix    
    
        # Averaging over the 'nRepeat_Wind' tests
        Xav = av_mat(X_tmp,nRepeat_Wind)
        pitch_av = av_mat(pitch_tmp,nRepeat_Wind)
        
        if removeOulier:
            Xav = removeOutlierFilter(Xav)
    
        
        # Wing weight offset
        if duty_cycle_list[i] == 0:
            X_noFlow     = Xav
            pitch_noFlow = pitch_av

            LD_noFlow    = rawToForce(X_noFlow,ridge_model,basis_type=basis_type,scaler=scaler)
    
            sort_idx            = np.argsort(pitch_noFlow)
            pitch_noFlow_sorted = pitch_noFlow[sort_idx]
            LD_noFlow_sorted    = LD_noFlow[:,sort_idx]
        
            # Obtain the interpolant: either 'linear', 'quadratic', 'cubic'
            L_interp_noFlow = interp1d(pitch_noFlow_sorted, LD_noFlow_sorted[0,:], kind=interpolationKind, fill_value="extrapolate")
            D_interp_noFlow = interp1d(pitch_noFlow_sorted, LD_noFlow_sorted[1,:], kind=interpolationKind, fill_value="extrapolate")
        
        if duty_cycle_list[i] > 0:
            # Save each wind data in a list
            X_pitch.append(Xav)    
            pitch_list.append(pitch_av)
            # Convert into force using the ridge regression model 
            LD = rawToForce(X_pitch[-1],ridge_model,basis_type=basis_type,scaler=scaler)
            Y_pitch_flow.append(LD)
            
    return pitch_list, X_pitch, Y_pitch_flow, L_interp_noFlow, D_interp_noFlow

#%% Calibration data
def  read_data_calibration(path,remove_offset = False,verbose=True,Nout = 3):
    '''
    Parameters
    ----------
    path : List of string
        Paths to import data from.
    remove_offset : Bool, optional
        DESCRIPTION. True to substract offset from data The default is True.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    raw_measuredMass_arr : array (N_loadCells x N_calibrationPoints)
        LC signal.
    force_arr : array (2 x N_calibrationPoints)
        Imposed weights [g].
    meanOffset : TYPE
        DESCRIPTION.
    indCal_list : List
        Indices of each calibration start.
    removal_meth : STRING
        substract or eject

    '''
    
    Nl = len(hx_labels) # number of load cells
    Npath = len(path)  # number of folder to import data from
    
    mass_list = []     # Number of tested weights during calibration
    
    force_arr, raw_measuredMass_arr = [], []
    force_arr                       = np.empty((Nout,0))   # will be 3xNcalibrationpoints
    raw_measuredMass_arr            = np.empty((Nl,0))     # will be 8xNcalibrationpoints
    offset_list                     = np.zeros((Nl,0))
    
    indCal_list = [0] # This list keep the indices of each calibration tests
    
    # Build input (X, LC signal) and output mat (Y, imposed mass in [g])
    for i in range(Npath):
        if verbose: print(path[i])
        if 'DRAG/' in path[i] or 'LIFT/' in path[i]: # Pure lift or pure drag
            ## Load imposed mass (list)
            mass_arr = np.loadtxt(path[i] + 'data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
            Nw_tmp = len(mass_arr) # Ncalibrationpoints 
            mass_list.append(mass_arr)
            print("Reading {} containing {} calibration points".format(path[i] + 'data_'  + hx_labels[0],Nw_tmp))

            if 'DRAG' in path[i]:
                lift_row   = np.zeros_like(mass_arr) # lift = 0 during drag test
                moment_row = np.zeros_like(mass_arr) # moment = 0 during drag test
                out_arr_tmp  = np.vstack((lift_row,mass_arr,moment_row)) # output matrix    
            elif 'LIFT' in path[i]:
                drag_row   = np.zeros_like(mass_arr) # drag = 0 during lift test
                moment_row = np.zeros_like(mass_arr) # moment = 0 during lift test
                out_arr_tmp  = np.vstack((mass_arr,drag_row,moment_row)) # output matrix

            ## Load the 8 LC signals for the imposed mass (= input)
            raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
            for j in range(Nl):
                raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(path[i] +'/data_'+ hx_labels[j],delimiter=',',skiprows=1)[:,-1]
            
            if remove_offset:
                try:
                    raw_measuredMass_arr_zero = raw_measuredMass_arr_tmp[:,0] - raw_measuredMass_arr_noMassNoPlate # first measurement point = balance w/o m 
                except NameError:
                    raise RuntimeError("If you set remove_offset=True, you must load a ZERO folder first")
                # Remove this offset from all the measurements
                raw_measuredMass_arr_tmp -= np.atleast_2d(raw_measuredMass_arr_zero).T
                # Disregard this point from X and Y 
                raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,1:]
                out_arr_tmp               = out_arr_tmp[:,1:]    
            
            
            indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
            
            # Save in X, Y matrix
            force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)   # concatenate with other calibration's result
            raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)  
            
        elif 'MOMENT/' in path[i] or 'PURE_MOMENT/' in path[i]: # moment (lift != 0) or pure moment (lift = 0)
            
            for name in os.listdir(path[i]): # loop on the folders inside (PURE_)MOMENT
                ## Load imposed mass (list)
                full_path = os.path.join(path[i], name)
                mass_arr  = np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
                Nw_tmp    = len(mass_arr) # Ncalibrationpoints 
                mass_list.append(mass_arr)
                
                print("Reading {} containing {} calibration points".format(full_path + 'data_'  + hx_labels[0],Nw_tmp))

                # Decode the folder name to find the lever am used during the calibration
                if 'MOMENT' in path[i]:
                    rst = name[1:]
                    if rst[-1] == 'm': #ccw
                        r = int(rst[:-1])*-1
                    else: #cw
                        r = int(rst)
                        
                    drag_row   = np.zeros_like(mass_arr) # drag = 0 
                    moment_row = mass_arr * r/100 
                    out_arr_tmp  = np.vstack((mass_arr,drag_row,moment_row)) # lift, 0, moment
                elif 'PURE_MOMENT' in path[i]:
                    rst = name[1:]
                    if rst[-1] == 'm':
                        r = int(rst[:-1])*-1
                    else:
                        r = int(rst)
                            
                    lift_row     = np.zeros_like(mass_arr)   # lift = 0 
                    drag_row     = np.zeros_like(mass_arr)   # drag = 0 
                    moment_row   = mass_arr * r/100
                    out_arr_tmp  = np.vstack((lift_row,drag_row,moment_row)) # # 0, 0, moment
   
                ## Load the 8 LC signals for the imposed mass (= input)
                raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
                for j in range(Nl):
                    raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(full_path +'/data_'+ hx_labels[j],delimiter=',',skiprows=1)[:,-1]
                
                if remove_offset:
                    # first measurement point = balance w/o any mass applied besides the calibration plates 
                    try:
                        raw_measuredMass_arr_zero = raw_measuredMass_arr_tmp[:, 0] - raw_measuredMass_arr_noMassNoPlate # plate mass
                    except NameError:
                        raise RuntimeError("If you set remove_offset=True, you must load a ZERO folder first")
                    # Remove this offset from all the measurements
                    raw_measuredMass_arr_tmp -= np.atleast_2d(raw_measuredMass_arr_zero).T
                    # Disregard the first point from X and Y. This is the no mass point; it is saved inside the LD loop
                    raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,1:]
                    out_arr_tmp               = out_arr_tmp[:,1:] 
                                
                indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
                            
                # Save in X, Y matrix
                force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)   # concatenate with other calibration's result
                raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)   
                
        elif 'ZERO/' in path[i]: # set-up without anything but the wing = pretension of the LC
            print('\n\n Make sure the ZERO folder is placed first on the path list')
            ## Load the 8 LC signals for the imposed mass (= input)
            raw_measuredMass_arr_noMassNoPlate = np.zeros(Nl) #  size = "Number of load cells"
            for j in range(Nl):
                raw_measuredMass_arr_noMassNoPlate[j]  = np.loadtxt(path[i] + 'data_' + hx_labels[j],delimiter=',',skiprows=1)[-1]
            wingMass = raw_measuredMass_arr_noMassNoPlate  # also include the load cell pretension
            
        else:
            if 'LD/' in path[i]:  # this corresponds to combined lift-drag calibration (i.e. non zero mass on each balance)
                for name in os.listdir(path[i]): # loop on the different calibration kind (e.g. constantDrag (i.e. constant mass on one dir. while the other vary))
                    full_path = os.path.join(path[i], name)
                    if os.path.isdir(full_path):

                        mass_arr = np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
                        print("Reading {} containing {} calibration points".format(full_path,len(mass_arr)))
                        mass_list.append(mass_arr)
                        
                        cste_drag    =  int(name[5:]) 
                        drag_row     = cste_drag * np.ones_like(mass_arr)
                        moment_row   = np.zeros_like(mass_arr) # moment = 0 during drag test
                        out_arr_tmp  = np.vstack((mass_arr,drag_row,moment_row)) 
                        
                        
                        ## Load the 8 LC signals for the imposed mass (= input)
                        Nw_tmp = len(mass_arr)
                        raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
                        for j in range(Nl):
                            raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(full_path + '/data_' + hx_labels[j],delimiter=',',skiprows=1)[:,-1]

                        
                        # This 'if' is needed because only for the run with drag = 0 we have both a calibration point
                        # with both drag and lift = 0
                        # It allows to compute the calibration plate mass
                        if cste_drag == 0:
                            print(' == Reading L=0, D=0 to compute the plate mass == ')
                            rawPlateSignal = raw_measuredMass_arr_tmp[:,0]
                            rawPlateSignal = rawPlateSignal - raw_measuredMass_arr_noMassNoPlate

                            
                        # Remove offset due to calibration plate from measurements
                        if remove_offset:
                            raw_measuredMass_arr_tmp -= np.atleast_2d(rawPlateSignal).T
                            # Disregard the 1st point from X and Y (L=0 is not relevant due to wing's weight)
                            # raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,1:]
                            # out_arr_tmp               = out_arr_tmp[:,1:]    
                        
                        raw_measuredMass_arr_zero = raw_measuredMass_arr_tmp[:,0] # first measurement point = balance w/o m
                        offset_list = np.concatenate((offset_list,np.atleast_2d(raw_measuredMass_arr_zero).T), axis=1) 
                        
                        # Keep track of the location of the current calibration in X,Y
                        indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
                        
                        # Save in X and Y matrix
                        raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)  
                        force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)
    
                                
            else: # calibration case not taken into accounte yet:  
                raise ValueError('Calibration case not taken into account yet: can not be read')


    return raw_measuredMass_arr, force_arr, wingMass, indCal_list

def  read_data_calibration_keepAll(path,remove_offset = False,verbose=True,Nout = 3):
    '''
    Compared to 'read_data_calibration', the data have not been averaged while read
    Parameters
    ----------
    path : List of string
        Paths to import data from.
    remove_offset : Bool, optional
        DESCRIPTION. True to substract offset from data The default is True.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    raw_measuredMass_arr : array (N_loadCells x N_calibrationPoints)
        LC signal.
    force_arr : array (2 x N_calibrationPoints)
        Imposed weights [g].
    meanOffset : TYPE
        DESCRIPTION.
    indCal_list : List
        Indices of each calibration start.
    removal_meth : STRING
        substract or eject

    '''
    
    Nl = len(hx_labels) # number of load cells
    Npath = len(path)  # number of folder to import data from
    
    mass_list = []     # Number of tested weights during calibration
    
    force_arr, raw_measuredMass_arr = [], []
    force_arr                       = np.empty((Nout,0))   # will be 3xNcalibrationpoints
    raw_measuredMass_arr            = np.empty((Nl,0))     # will be 8xNcalibrationpoints
    
    indCal_list = [0] # This list keep the indices of each calibration tests
    
    # Build input (X, LC signal) and output mat (Y, imposed mass in [g])
    for i in range(Npath):
        if verbose: print(path[i])
            
        if 'MOMENT/' in path[i] or 'PURE_MOMENT/' in path[i]: # moment (lift != 0) or pure moment (lift = 0)
            
            for name in os.listdir(path[i]): # loop on the folders inside (PURE_)MOMENT
                ## Load imposed mass (list)
                full_path = os.path.join(path[i], name)
                mass_arr  = np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
                # Number of points per weight
                npt    = len(np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[0,1:])
                nm     = len(mass_arr)
                # Number of calibration point = number of tested weights * number of acquired point per weight
                Nw_tmp = nm * npt
                mass_list.append(mass_arr)
                
                print("Reading {} containing {} calibration points".format(full_path + 'data_'  + hx_labels[0],Nw_tmp))

                # Decode the folder name to find the lever am used during the calibration
                if 'MOMENT' in path[i]:
                    rst = name[1:]
                    if rst[-1] == 'm': #ccw
                        r = int(rst[:-1])*-1
                    else: #cw
                        r = int(rst)
                    
                    mass_arr_extend = []
                    for im in range(nm):     
                       mass_arr_extend.append(np.ones(npt) * mass_arr[im])
                    mass_arr_extend = np.array(mass_arr_extend).flatten()
                    

                    drag_row     = np.zeros_like(mass_arr_extend) # drag = 0 
                    moment_row   = mass_arr_extend * r/100 
                    out_arr_tmp  = np.vstack((mass_arr_extend,drag_row,moment_row)) # lift, 0, moment
                elif 'PURE_MOMENT' in path[i]:
                    rst = name[1:]
                    if rst[-1] == 'm':
                        r = int(rst[:-1])*-1
                    else:
                        r = int(rst)
                    
                    lift_row     = np.zeros_like(mass_arr)   # lift = 0 
                    drag_row     = np.zeros_like(mass_arr)   # drag = 0 
                    moment_row   = mass_arr * r/100
                    out_arr_tmp  = np.vstack((lift_row,drag_row,moment_row)) # # 0, 0, moment
   
                ## Load the 8 LC signals for the imposed mass (= input)
                raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
                for j in range(Nl):
                    raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(full_path +'/data_'+ hx_labels[j],delimiter=',',skiprows=1)[:,1:].reshape(1,-1)[0]
                
                if remove_offset:
                    # first measurement point = balance w/o any mass applied besides the calibration plates 
                    try:
                        raw_measuredMass_arr_zero = np.mean(raw_measuredMass_arr_tmp[:, :npt]) - wingMass # plate mass
                    except NameError:
                        raise RuntimeError("If you set remove_offset=True, you must load a ZERO folder first")
                    # Remove this offset from all the measurements
                    raw_measuredMass_arr_tmp -= np.atleast_2d(raw_measuredMass_arr_zero).T
                    # Disregard the first point from X and Y. This is the no mass point; it is saved inside the LD loop
                    raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,npt:]
                    out_arr_tmp               = out_arr_tmp[:,npt:] 
                                
                indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
                            
                # Save in X, Y matrix
                force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)   # concatenate with other calibration's result
                raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)   
                
        elif 'ZERO/' in path[i]: # set-up without anything but the wing = pretension of the LC
            print('\n\n Make sure the ZERO folder is placed first on the path list')
            ## Load the 8 LC signals for the imposed mass (= input)
            npt = len(np.loadtxt(path[i] + 'data_' + hx_labels[0],delimiter=',',skiprows=1)[1:])
            raw_measuredMass_arr_noMassNoPlate = np.zeros((Nl,npt)) #  size = "Number of load cells"
            for j in range(Nl):
                raw_measuredMass_arr_noMassNoPlate[j,:]  = np.loadtxt(path[i] + 'data_' + hx_labels[j],delimiter=',',skiprows=1)[1:]
            wingMass = np.mean(raw_measuredMass_arr_noMassNoPlate,axis=1)  # also include the load cell pretension
            if len(wingMass) != 8:
                raise ValueError('Mean of the zero measurement is performed on the wrong direction')
            
        else:
            if 'LD/' in path[i]:  # this corresponds to combined lift-drag calibration (i.e. non zero mass on each balance)
                for name in os.listdir(path[i]): # loop on the different calibration kind (e.g. constantDrag (i.e. constant mass on one dir. while the other vary))
                    full_path = os.path.join(path[i], name)
                    if os.path.isdir(full_path):

                        mass_arr = np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
                        print("Reading {} containing {} calibration points".format(full_path,len(mass_arr)))
                        mass_list.append(mass_arr)
                        
                        # number of points per weight
                        npt    = len(np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[0,1:])
                        nm     = len(mass_arr)
                        Nw_tmp = nm * npt
                        
                        mass_arr_extend = []
                        for im in range(nm):     
                           mass_arr_extend.append(np.ones(npt) * mass_arr[im])
                        mass_arr_extend = np.array(mass_arr_extend).flatten()
                        
                        cste_drag    =  int(name[5:]) 
                        drag_row     = cste_drag * np.ones_like(mass_arr_extend)
                        moment_row   = np.zeros_like(mass_arr_extend) # moment = 0 during drag test
                        out_arr_tmp  = np.vstack((mass_arr_extend,drag_row,moment_row)) 
                        
                        
                        ## Load the 8 LC signals for the imposed mass (= input)
                        raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
                        for j in range(Nl):
                            raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(full_path + '/data_' + hx_labels[j],delimiter=',',skiprows=1)[:,1:].reshape(1,-1)[0]

                        
                        # This 'if' is needed because only for the run with drag = 0 we have both a calibration point
                        # with both drag and lift = 0
                        # It allows to compute the calibration plate mass
                        if cste_drag == 0:
                            print(' == Reading L=0, D=0 to compute the plate mass == ')
                            rawPlateSignal = raw_measuredMass_arr_tmp[:,:npt]
                            rawPlateSignal = np.mean(rawPlateSignal,axis=1) - wingMass

                            
                        # Remove offset due to calibration plate from measurements
                        if remove_offset:
                            raw_measuredMass_arr_tmp -= np.atleast_2d(rawPlateSignal).T
                            # Disregard the 1st point from X and Y (L=0 is not relevant due to wing's weight)
                            # raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,1:]
                            # out_arr_tmp               = out_arr_tmp[:,1:]    
                        
                        
                        # Keep track of the location of the current calibration in X,Y
                        indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
                        
                        # Save in X and Y matrix
                        raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)  
                        force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)
    
                                
            else: # calibration case not taken into accounte yet:  
                raise ValueError('Calibration case not taken into account yet: can not be read')


    return raw_measuredMass_arr, force_arr, wingMass, indCal_list


def  read_data_calibration_keepAll_debug(path,remove_offset = False,verbose=True,Nout = 3):
    '''
    Compared to 'read_data_calibration', the data have not been averaged while read
    Parameters
    ----------
    path : List of string
        Paths to import data from.
    remove_offset : Bool, optional
        DESCRIPTION. True to substract offset from data The default is True.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    raw_measuredMass_arr : array (N_loadCells x N_calibrationPoints)
        LC signal.
    force_arr : array (2 x N_calibrationPoints)
        Imposed weights [g].
    meanOffset : TYPE
        DESCRIPTION.
    indCal_list : List
        Indices of each calibration start.
    removal_meth : STRING
        substract or eject

    '''
    
    Nl = len(hx_labels) # number of load cells
    Npath = len(path)  # number of folder to import data from
    
    mass_list = []     # Number of tested weights during calibration
    
    force_arr, raw_measuredMass_arr = [], []
    force_arr                       = np.empty((Nout,0))   # will be 3xNcalibrationpoints
    raw_measuredMass_arr            = np.empty((Nl,0))     # will be 8xNcalibrationpoints
    
    indCal_list = [0] # This list keep the indices of each calibration tests
    
    # Build input (X, LC signal) and output mat (Y, imposed mass in [g])
    for i in range(Npath):
        if verbose: print(path[i])
            
        if 'MOMENT/' in path[i] or 'PURE_MOMENT/' in path[i]: # moment (lift != 0) or pure moment (lift = 0)
            
            for name in os.listdir(path[i]): # loop on the folders inside (PURE_)MOMENT
                ## Load imposed mass (list)
                full_path = os.path.join(path[i], name)
                mass_arr  = np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
                # Number of points per weight
                npt    = len(np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[0,1:])
                nm     = len(mass_arr)
                # Number of calibration point = number of tested weights * number of acquired point per weight
                Nw_tmp = nm * npt
                mass_list.append(mass_arr)
                
                print("Reading {} containing {} calibration points".format(full_path + 'data_'  + hx_labels[0],Nw_tmp))

                # Decode the folder name to find the lever am used during the calibration
                if 'MOMENT' in path[i]:
                    rst = name[1:]
                    if rst[-1] == 'm': #ccw
                        r = int(rst[:-1])*-1
                    else: #cw
                        r = int(rst)
                    
                    mass_arr_extend = []
                    for im in range(nm):     
                       mass_arr_extend.append(np.ones(npt) * mass_arr[im])
                    mass_arr_extend = np.array(mass_arr_extend).flatten()
                    

                    drag_row     = np.zeros_like(mass_arr_extend) # drag = 0 
                    moment_row   = mass_arr_extend * r/100 
                    out_arr_tmp  = np.vstack((mass_arr_extend,drag_row,moment_row)) # lift, 0, moment
                elif 'PURE_MOMENT' in path[i]:
                    rst = name[1:]
                    if rst[-1] == 'm':
                        r = int(rst[:-1])*-1
                    else:
                        r = int(rst)
                    
                    lift_row     = np.zeros_like(mass_arr)   # lift = 0 
                    drag_row     = np.zeros_like(mass_arr)   # drag = 0 
                    moment_row   = mass_arr * r/100
                    out_arr_tmp  = np.vstack((lift_row,drag_row,moment_row)) # # 0, 0, moment
   
                ## Load the 8 LC signals for the imposed mass (= input)
                raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
                for j in range(Nl):
                    raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(full_path +'/data_'+ hx_labels[j],delimiter=',',skiprows=1)[:,1:].reshape(1,-1)[0]
                
                if remove_offset:
                    # first measurement point = balance w/o any mass applied besides the calibration plates 
                    try:
                        raw_measuredMass_arr_zero = np.mean(raw_measuredMass_arr_tmp[:, :npt]) - wingMass # plate mass
                    except NameError:
                        raise RuntimeError("If you set remove_offset=True, you must load a ZERO folder first")
                    # Remove this offset from all the measurements
                    raw_measuredMass_arr_tmp -= np.atleast_2d(raw_measuredMass_arr_zero).T
                    # Disregard the first point from X and Y. This is the no mass point; it is saved inside the LD loop
                    raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,npt:]
                    out_arr_tmp               = out_arr_tmp[:,npt:] 
                                
                indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
                            
                # Save in X, Y matrix
                force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)   # concatenate with other calibration's result
                raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)   
                
        elif 'ZERO/' in path[i]: # set-up without anything but the wing = pretension of the LC
            print('\n\n Make sure the ZERO folder is placed first on the path list')
            ## Load the 8 LC signals for the imposed mass (= input)
            npt = len(np.loadtxt(path[i] + 'data_' + hx_labels[0],delimiter=',',skiprows=1)[1:])
            raw_measuredMass_arr_noMassNoPlate = np.zeros((Nl,npt)) #  size = "Number of load cells"
            for j in range(Nl):
                raw_measuredMass_arr_noMassNoPlate[j,:]  = np.loadtxt(path[i] + 'data_' + hx_labels[j],delimiter=',',skiprows=1)[1:]
            wingMass = np.mean(raw_measuredMass_arr_noMassNoPlate,axis=1)  # also include the load cell pretension
            if len(wingMass) != 8:
                raise ValueError('Mean of the zero measurement is performed on the wrong direction')
            
        else:
            if 'LD/' in path[i]:  # this corresponds to combined lift-drag calibration (i.e. non zero mass on each balance)
                for name in os.listdir(path[i]): # loop on the different calibration kind (e.g. constantDrag (i.e. constant mass on one dir. while the other vary))
                    full_path = os.path.join(path[i], name)
                    if os.path.isdir(full_path):

                        mass_arr = np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
                        print("Reading {} containing {} calibration points".format(full_path,len(mass_arr)))
                        mass_list.append(mass_arr)
                        
                        # number of points per weight
                        npt    = len(np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[0,1:])
                        nm     = len(mass_arr)
                        Nw_tmp = nm * npt
                        
                        mass_arr_extend = []
                        for im in range(nm):     
                           mass_arr_extend.append(np.ones(npt) * mass_arr[im])
                        mass_arr_extend = np.array(mass_arr_extend).flatten()
                        
                        cste_drag    =  int(name[5:]) 
                        drag_row     = cste_drag * np.ones_like(mass_arr_extend)
                        moment_row   = np.zeros_like(mass_arr_extend) # moment = 0 during drag test
                        out_arr_tmp  = np.vstack((mass_arr_extend,drag_row,moment_row)) 
                        
                        
                        ## Load the 8 LC signals for the imposed mass (= input)
                        raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
                        for j in range(Nl):
                            raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(full_path + '/data_' + hx_labels[j],delimiter=',',skiprows=1)[:,1:].reshape(1,-1)[0]

                        
                        # This 'if' is needed because only for the run with drag = 0 we have both a calibration point
                        # with both drag and lift = 0
                        # It allows to compute the calibration plate mass
                        if cste_drag == 0:
                            print(' == Reading L=0, D=0 to compute the plate mass == ')
                            rawPlateSignal = raw_measuredMass_arr_tmp[:,:npt]
                            rawPlateSignal = np.mean(rawPlateSignal,axis=1) - wingMass

                            
                        # Remove offset due to calibration plate from measurements
                        if remove_offset:
                            raw_measuredMass_arr_tmp -= np.atleast_2d(rawPlateSignal).T
                            # Disregard the 1st point from X and Y (L=0 is not relevant due to wing's weight)
                            # raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,1:]
                            # out_arr_tmp               = out_arr_tmp[:,1:]    
                        
                        
                        # Keep track of the location of the current calibration in X,Y
                        indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
                        
                        # Save in X and Y matrix
                        raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)  
                        force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)
    
                                
            else: # calibration case not taken into accounte yet:  
                raise ValueError('Calibration case not taken into account yet: can not be read')


    return raw_measuredMass_arr, force_arr, wingMass, indCal_list
    
# def read_data_cal3(path,remove_offset = False,verbose=True,Nout = 3):
#     '''
#     Parameters
#     ----------
#     path : List of string
#         Paths to import data from.
#     remove_offset : Bool, optional
#         DESCRIPTION. True to substract offset from data The default is True.

#     Raises
#     ------
#     ValueError
#         DESCRIPTION.

#     Returns
#     -------
#     raw_measuredMass_arr : array (N_loadCells x N_calibrationPoints)
#         LC signal.
#     force_arr : array (2 x N_calibrationPoints)
#         Imposed weights [g].
#     meanOffset : TYPE
#         DESCRIPTION.
#     indCal_list : List
#         Indices of each calibration start.
#     removal_meth : STRING
#         substract or eject

#     '''
#     Nl = len(hx_labels) # number of load cells
    
#     Npath = len(path)  # number of folder to import data from
    
#     mass_list = []     # Number of tested weights durin calibration
    
    
    
#     force_arr, raw_measuredMass_arr = [],[]
#     force_arr            = np.empty((Nout,0))   # will be 3xNcalibrationpoints
#     raw_measuredMass_arr = np.empty((Nl,0))  # will be 8xNcalibrationpoints
#     offset_list = np.zeros((Nl,0))
    
#     indCal_list = [0]
#     k = 0
    
#     for i in range(Npath):
#         print(path[i])
#         # Build input and output mat (LC signal and imposed mass in [g])
#         if 'DRAG/' in path[i] or 'LIFT/' in path[i]: # Pure lift and pure drag
#             k += 1
#             ## Load imposed mass (list)
#             mass_arr = np.loadtxt(path[i] + 'data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
#             Nw_tmp = len(mass_arr) # Ncalibrationpoints 
#             mass_list.append(mass_arr)
#             print("Reading {} containing {} calibration points".format(path[i] + 'data_'  + hx_labels[0],Nw_tmp))

#             if 'DRAG' in path[i]:
#                 lift_row   = np.zeros_like(mass_arr) # lift = 0 during drag test
#                 moment_row = np.zeros_like(mass_arr) # moment = 0 during drag test
#                 out_arr_tmp  = np.vstack((lift_row,mass_arr,moment_row)) # output matrix    
#             elif 'LIFT' in path[i]:
#                 drag_row   = np.zeros_like(mass_arr) # lift = 0 during drag test
#                 moment_row = np.zeros_like(mass_arr) # moment = 0 during drag test
#                 out_arr_tmp  = np.vstack((mass_arr,drag_row,moment_row)) # output matrix

#             ## Load the 8 LC signals for the imposed mass (= input)
#             raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
#             for j in range(Nl):
#                 raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(path[i] +'/data_'+ hx_labels[j],delimiter=',',skiprows=1)[:,-1]
            
#             if remove_offset:
#                 # Save offset for each calibration
#                 raw_measuredMass_arr_zero = raw_measuredMass_arr_tmp[:,0] - raw_measuredMass_arr_noMassNoPlate # first measurement point = balance w/o m 
#                 # Remove this offset from all the measurements
#                 raw_measuredMass_arr_tmp -= np.atleast_2d(raw_measuredMass_arr_zero).T
#                 # Disregard this point from X and Y 
#                 raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,1:]
#                 out_arr_tmp               = out_arr_tmp[:,1:]    
            
#             #offset_list = np.concatenate((offset_list,np.atleast_2d(raw_measuredMass_arr_zero).T), axis=1) 
            
#             indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
            
#             # Save in X, Y matrix
#             force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)   # concatenate with other calibration's result
#             raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)  
            
#         elif 'MOMENT/' in path[i] or 'PURE_MOMENT/' in path[i]: # this corresponds to drag calibration (lift = 0)
#             k += 1
            
#             for name in os.listdir(path[i]):
#                 ## Load imposed mass (list)
#                 full_path = os.path.join(path[i], name)
#                 mass_arr = np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
#                 Nw_tmp = len(mass_arr) # Ncalibrationpoints 
#                 mass_list.append(mass_arr)
                
#                 print("Reading {} containing {} calibration points".format(full_path + 'data_'  + hx_labels[0],Nw_tmp))

                
#                 if 'MOMENT' in path[i]:
#                     rst = name[1:]
#                     if rst[-1] == 'm':
#                         r = int(rst[:-1])*-1
#                     else:
#                         r = int(rst)
                        
#                     drag_row   = np.zeros_like(mass_arr) # drag = 0 during drag test
#                     moment_row = mass_arr * r/100 
#                     out_arr_tmp  = np.vstack((mass_arr,drag_row,moment_row)) # output matrix
#                 elif 'PURE_MOMENT' in path[i]:
#                     rst = name[1:]
#                     if rst[-1] == 'm':
#                         r = int(rst[:-1])*-1
#                     else:
#                         r = int(rst)
                            
#                     lift_row   = np.zeros_like(mass_arr) # lift = 0 during drag test
#                     drag_row = np.zeros_like(mass_arr)   # moment = 0 during drag test
#                     moment_row = mass_arr * r/100
#                     out_arr_tmp  = np.vstack((lift_row,drag_row,moment_row)) # output matrix
   
#                 ## Load the 8 LC signals for the imposed mass (= input)
#                 raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
#                 for j in range(Nl):
#                     raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(full_path +'/data_'+ hx_labels[j],delimiter=',',skiprows=1)[:,-1]
                
#                 if remove_offset:
#                     # Save offset for each calibration
#                     raw_measuredMass_arr_zero = raw_measuredMass_arr_tmp[:,0]  - raw_measuredMass_arr_noMassNoPlate # first measurement point = balance w/o m 
#                     # Remove this offset from all the measurements
#                     raw_measuredMass_arr_tmp -= np.atleast_2d(raw_measuredMass_arr_zero).T
#                     # Disregard this point from X and Y 
#                     raw_measuredMass_arr_tmp  = raw_measuredMass_arr_tmp[:,1:]
#                     out_arr_tmp               = out_arr_tmp[:,1:] 
                
#                 #offset_list = np.concatenate((offset_list,np.atleast_2d(raw_measuredMass_arr_zero).T), axis=1) 
                
#                 indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
    
                            
#                 # Save in X, Y matrix
#                 force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)   # concatenate with other calibration's result
#                 raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)   
                
#         elif 'ZERO/' in path[i]: # this corresponds to drag calibration (lift = 0)
#             print('\n\n Make sure the ZERO folder is placed first on the path list')
#             ## Load the 8 LC signals for the imposed mass (= input)
#             raw_measuredMass_arr_noMassNoPlate = np.zeros(Nl) #  "Number of load cells" x "Number of calibration points"
#             for j in range(Nl):
#                 raw_measuredMass_arr_noMassNoPlate[j]  = np.loadtxt(path[i] + '/data_' + hx_labels[j],delimiter=',',skiprows=1)[-1]
            
#         else:
#             if 'LD/' in path[i]:  # this corresponds to combined lift-drag calibration (i.e. non zero mass on each balance)
#                 for name in os.listdir(path[i]): # loop on the different calibration kind (e.g. constantDrag (i.e. constant mass on one dir. while the other vary))
#                     k += 1
#                     full_path = os.path.join(path[i], name)
#                     if os.path.isdir(full_path):

#                         mass_arr = np.loadtxt(full_path + '/data_' + hx_labels[0], delimiter=',',skiprows=1)[:,0]
#                         print("Reading {} containing {} calibration points".format(full_path,len(mass_arr)))
#                         mass_list.append(mass_arr)
                        
#                         cste_drag    =  int(name[5:]) 
#                         drag_row     = cste_drag * np.ones_like(mass_arr)
#                         moment_row   = np.zeros_like(mass_arr) # moment = 0 during drag test
#                         out_arr_tmp  = np.vstack((mass_arr,drag_row,moment_row)) 
                        
                        
#                         ## Load the 8 LC signals for the imposed mass (= input)
#                         Nw_tmp = len(mass_arr)
#                         raw_measuredMass_arr_tmp = np.zeros((Nl,Nw_tmp)) #  "Number of load cells" x "Number of calibration points"
#                         for j in range(Nl):
#                             raw_measuredMass_arr_tmp[j,:]  = np.loadtxt(full_path + '/data_' + hx_labels[j],delimiter=',',skiprows=1)[:,-1]
                        
#                         ## Not used since the first measurement is different from zero
#                         # Save offset for each calibration
#                         if cste_drag == 0 and k>1:
#                             ValueError('DRAG_0 must be read first')
                        
#                         if cste_drag == 0:
#                             print('Reading L=0, D=0')
#                             rawPlateSignal = raw_measuredMass_arr_tmp[:,0]
#                             rawPlateSignal = rawPlateSignal - raw_measuredMass_arr_noMassNoPlate

                            
#                         # Remove offset from measurements
#                         if remove_offset:
#                             raw_measuredMass_arr_tmp -= np.atleast_2d(rawPlateSignal).T
#                             # Disregard the 1st point from X and Y (L=0 is not relevant due to wing's weight)
#                             raw_measuredMass_arr_tmp = raw_measuredMass_arr_tmp[:,1:]
#                             out_arr_tmp              = out_arr_tmp[:,1:]    
                        
#                         raw_measuredMass_arr_zero = raw_measuredMass_arr_tmp[:,0] # first measurement point = balance w/o m
#                         offset_list = np.concatenate((offset_list,np.atleast_2d(raw_measuredMass_arr_zero).T), axis=1) 
                        
#                         # Keep track of the location of the current calibration in X,Y
#                         indCal_list.append(raw_measuredMass_arr_tmp.shape[1] + indCal_list[-1])
                        
#                         # Save in X and Y matrix
#                         raw_measuredMass_arr = np.concatenate((raw_measuredMass_arr,raw_measuredMass_arr_tmp), axis=1)  
#                         force_arr = np.concatenate((force_arr,out_arr_tmp), axis=1)
    
                                
#             else: # calibration case not taken into accounte yet:  
#                 raise ValueError('Calibration case not taken into account yet: can not be read')

     

#     meanOffset = 0
#     if verbose:
#         print("Load {} calibration set".format(k))
#     return raw_measuredMass_arr, force_arr, meanOffset, indCal_list
