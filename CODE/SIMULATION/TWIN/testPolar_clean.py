
import matplotlib.pyplot as plt
import numpy as np
import joblib
import sys
import os	

from pathlib import Path
CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from EXPERIMENT.TOOLBOX.UTILS.utils import read_data_calibration_keepAll, build_basis, Ridge_reg, removeOutlierFilter,loadPolarData, plotLCRawData, plotPolarsData
#sys.path.append(os.path.abspath("./Post processing"))
#from UTILS.utils import av_mat, rawToForce, plotPolarsData, computeCoeffPolar, removeOutlierFilter, loadPolarData


duty_cycle_list = [0,30,35,40,45,50] 
duty_cycle_list_noZero = duty_cycle_list[1:]
nRepeat_Wind = 2
removeOulier = True
CAL_NUMBER_p = '37'
CAL_NUMBER_w = '37'

folder_polar = str(CODE_DIR.as_posix()) +'/EXPERIMENT/' + 'CALIBRATION/data/polar/polar_{}/'.format(CAL_NUMBER_p)
folder_weight = str(CODE_DIR.as_posix()) +'/EXPERIMENT/' +'CALIBRATION/data/weight_output/CALIBRATION_{}/lc_reduced/'.format(CAL_NUMBER_w) #+ 'lc_reduced/'

#### Basis type
basis_type = 'lc_reduced'

#### Load ridge model 
ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
ridge_model_mom = joblib.load(folder_weight + "ridge_model_mom.joblib")

scaler     = joblib.load(folder_weight + "x_scaler.joblib")
scaler_mom = joblib.load(folder_weight  + "x_scaler_mom.joblib")

ridge_dict = {'model':ridge_model, 'scaler':scaler,'basis_type': basis_type}


pitch_list_2, X_pitch_flow_2, Y_pitch_flow_2, L_interp_noFlow_2, D_interp_noFlow_2 = loadPolarData(duty_cycle_list,nRepeat_Wind,ridge_dict,
removeOulier = removeOulier,folder_polar=folder_polar)

plotPolarsData(duty_cycle_list_noZero,pitch_list_2,Y_pitch_flow_2,L_interp_noFlow_2,D_interp_noFlow_2)

#%% Plot L vs pitch and L vs duty

from scipy.interpolate import RegularGridInterpolator


Lift_mat = np.array(Y_pitch_flow_2)[:,0,:]
pitch = np.mean(pitch_list_2,axis=0)

lift_interp = RegularGridInterpolator(
    (duty_cycle_list_noZero, pitch), Lift_mat, method="linear")

N=10
Np = 10
duty_np  = np.linspace(np.min(duty_cycle_list_noZero),np.max(duty_cycle_list_noZero),N)
pitch_np  = np.linspace(np.min(pitch),np.max(pitch),Np)

lifts_a = []
for i in range(Np):
    pitch_i_np = pitch_np[i]*np.ones(N)
    duty_pitch_mat = np.vstack((duty_np.T,pitch_i_np.T)).T
    lifts_a.append(lift_interp(duty_pitch_mat))
lifts_d = []
for i in range(Np):
    duty_i_np = duty_np[i]*np.ones(N)
    duty_pitch_mat = np.vstack((duty_i_np.T,pitch_np.T)).T
    lifts_d.append(lift_interp(duty_pitch_mat))

fig,axs = plt.subplots(1,2)
for i in range(Np):
    axs[0].plot(pitch_np,lifts_d[i],label='D ='+str(int(duty_np[i])))
    axs[1].plot(duty_np,lifts_a[i],label='pitch ='+ str(int(pitch_np[i])))
axs[0].set_xlabel('Pitch (°)')
axs[1].set_xlabel('Duty (%)')
axs[0].set_ylabel('Lift (g)'); axs[1].set_ylabel('Lift (g)')
axs[0].legend(); axs[1].legend()
axs[0].grid(); axs[1].grid()

#%%


D, P = np.meshgrid(duty_cycle_list_noZero, pitch, indexing="ij")
L = np.asarray(Lift_mat)

# Each row represents one measurement: [pitch, duty, duty*pitch]
X = np.column_stack([np.ones(len(P.ravel())),P.ravel(), D.ravel(), (D * P).ravel()])

# Minimize ||X @ coefficients - L.ravel()||₂
a0, a, b, c = np.linalg.lstsq(X, L.ravel(), rcond=None)[0]

def lift(pitch, duty):
    pitch = np.asarray(pitch)
    duty = np.asarray(duty)
    return a0 + a * pitch + b * duty + c * duty * pitch

L_fit = lift(P, D)
print(f"a={a:.6g}, b={b:.6g}, c={c:.6g}")
print(f"RMSE={np.sqrt(np.mean((L_fit - L)**2)):.6g}")

# Example: use the same duty units as in duty_cycles
lift_model_a, lift_model_d = [],[]
for i in range(N):
    lift_model_a_tmp, lift_model_d_tmp = [],[]
    for j in range(N):
        lift_model_d_tmp.append(lift(pitch_np[j], duty_np[i]))
        lift_model_a_tmp.append(lift(pitch_np[i], duty_np[j]))
    lift_model_a.append(lift_model_a_tmp)
    lift_model_d.append(lift_model_d_tmp)


fig,axs = plt.subplots(1,2)
for i in range(Np):
    line, = axs[0].plot(pitch_np, lifts_d[i], label='D ='+str(int(duty_np[i])))
    axs[0].plot(pitch_np, lift_model_d[i], '--', color=line.get_color(), label='Dm ='+str(int(duty_np[i])))
    line, =axs[1].plot(duty_np,lifts_a[i],label='pitch ='+ str(int(pitch_np[i])))
    axs[1].plot(duty_np,lift_model_a[i],'--',color=line.get_color(),label='pitchm ='+ str(int(pitch_np[i])))
axs[0].set_xlabel('Pitch (°)')
axs[1].set_xlabel('Duty (%)')
axs[0].set_ylabel('Lift (g)'); axs[1].set_ylabel('Lift (g)')
axs[0].legend(); axs[1].legend()
axs[0].grid(); axs[1].grid()


#%% Article


save_article = False
if save_article == True:
    
    pitch_list = pitch_list_2
    Y_pitch_flow = Y_pitch_flow_2
    L_interp_noFlow = L_interp_noFlow_2
    D_interp_noFlow = D_interp_noFlow_2
    
    def fast_interp_numpy(U, theta, U_grid, theta_grid, values):
        """
        Bilinear interpolation on a regular grid with clipping.
    
        Parameters
        ----------
        U : float
            Flow velocity.
        theta : float
            Wing pitching angle.
        U_grid : ndarray
            1D array of grid values along the U direction.
        theta_grid : ndarray
            1D array of grid values along the theta direction.
        values : ndarray
            2D array of values with shape (len(U_grid), len(theta_grid)).
        """
    
        # Clip inputs to grid bounds
        Uc = np.clip(U, U_grid[0], U_grid[-1])
        thetac = np.clip(theta, theta_grid[0], theta_grid[-1])
    
        # Find cell indices
        i = np.searchsorted(U_grid, Uc, side='right') - 1
        j = np.searchsorted(theta_grid, thetac, side='right') - 1
    
        i = np.clip(i, 0, len(U_grid) - 2)
        j = np.clip(j, 0, len(theta_grid) - 2)
    
        # Grid coordinates
        U1, U2 = U_grid[i], U_grid[i + 1]
        t1, t2 = theta_grid[j], theta_grid[j + 1]
    
        # Corner values
        Q11 = values[i, j]
        Q12 = values[i, j + 1]
        Q21 = values[i + 1, j]
        Q22 = values[i + 1, j + 1]
    
        # Bilinear interpolation
        denom = (U2 - U1) * (t2 - t1)
    
        return (
            Q11 * (U2 - Uc) * (t2 - thetac)
            + Q21 * (Uc - U1) * (t2 - thetac)
            + Q12 * (U2 - Uc) * (thetac - t1)
            + Q22 * (Uc - U1) * (thetac - t1)
        ) / denom
    
    
    pitchAngle = pitch_list[0]
    pitchAngle_rad = np.deg2rad(pitchAngle)
    
    Lift_list_off = []
    Drag_list_off = []
    for j in range(len(duty_cycle_list_noZero)):
        Lift_list_off.append(Y_pitch_flow[j][0, :] - L_interp_noFlow(pitch_list[j]))
        Drag_list_off.append(Y_pitch_flow[j][1, :] - D_interp_noFlow(pitch_list[j]))
    
    Lift_list_off = np.array(Lift_list_off, dtype=np.float64)
    Lift_list_off = Lift_list_off.reshape(len(duty_cycle_list_noZero), len(pitchAngle))
    
    lift_test = []
    drag_test = []
    pitchAngle_rad_test = np.deg2rad(np.linspace(-15,15,100))
    for i in range(len(duty_cycle_list_noZero)):
        lift_theta = []
        drag_theta = []
        for j in range(len(pitchAngle_rad_test)):
            theta = pitchAngle_rad_test[j]
            lift_theta.append(fast_interp_numpy(
                U=duty_cycle_list_noZero[i]
                ,
                theta=theta,
                U_grid=duty_cycle_list_noZero,
                theta_grid=pitchAngle_rad,
                values=Lift_list_off,
            ))
            drag_theta.append(fast_interp_numpy(
                U=duty_cycle_list_noZero[i]
                ,
                theta=theta,
                U_grid=duty_cycle_list_noZero,
                theta_grid=pitchAngle_rad,
                values=np.array(Drag_list_off),
            ))
        lift_test.append(lift_theta)
        drag_test.append(drag_theta)
    
    fontsize =18
    
    plt.rcParams['text.usetex'] = True
    plt.rcParams['font.family'] = 'serif'
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    for i in range(len(duty_cycle_list_noZero)):    
        axes[0].scatter(pitch_list[i],(Y_pitch_flow[i][0, :]-L_interp_noFlow(pitch_list[i])),label='D=' +str(duty_cycle_list[i]) + '\%')
        axes[0].plot(np.rad2deg(pitchAngle_rad_test),lift_test[i]) #,label='Fit, D=' + str(duty_cycle_list[i])+ '\%')
        axes[1].scatter(pitch_list[i],(Y_pitch_flow[i][1, :]-D_interp_noFlow(pitch_list[i])),label='D=' +str(duty_cycle_list[i])+ '\%')
        axes[1].plot(np.rad2deg(pitchAngle_rad_test),drag_test[i]) #,label='Fit, D=' + str(duty_cycle_list[i])+ '\%')
        axes[0].legend(fontsize=fontsize); axes[1].legend(fontsize=fontsize)
        axes[0].grid(); axes[1].grid()
        axes[0].set_ylabel("Lift (g)",fontsize=fontsize)
        axes[1].set_ylabel("Drag (g)",fontsize=fontsize)
        axes[0].set_xlabel("Pitch angle (deg)",fontsize=fontsize)
        axes[1].set_xlabel("Pitch angle (deg)",fontsize=fontsize)
        # axes[0].set(xlim=(pitch_list[0][0],pitch_list[0][-1]), ylim=(Y_pitch[2][0, 0], Y_pitch[2][0, -1]))
        # axes[1].set(xlim=(pitch_list[0][0], pitch_list[0][-1]), ylim=(Y_pitch[2][1, 0], Y_pitch[2][1, -1]))
        plt.tight_layout()
        
    plt.show()
    plt.savefig('C:/Users/poletti/OneDrive - vki.ac.be/PostDoc/ARTICLES/experiment/polar.pdf')
    
#%%
ref = 'ref_2'

if ref == 'ref_1':
    f_ref = 0.3     # sinus frequency
    
    t_step_0 = 5.0  # end of the first step
    t_step_1 = 10.0 # end of the second step
    
    L_step_0 = 20.0 # amplitude of the first step
    L_step_1 = 70.0 # amplitude of the second step
    
    L_sin_off = 30.0 # offset of the sinus
    L_sin_amp = 30.0 # amplitude of the sinus
#% REF 2 - used when dt_control is low
elif ref == 'ref_2':
    f_ref = 0.15     # sinus frequency
    
    t_step_0 = 4.0  # end of the first step
    t_step_1 = 9.0 # end of the second step
    
    L_step_0 = 20.0 # amplitude of the first step
    L_step_1 = 80.0 # amplitude of the second step
    
    L_sin_off = 80.0 # offset of the sinus
    L_sin_amp = 20.0 # amplitude of the sinus
#% REF 2 - used when dt_control is low
elif ref == 'ref_3':
    f_ref = 0.15     # sinus frequency
    
    t_step_0 = 4.0  # end of the first step
    t_step_1 = 9.0 # end of the second step
    
    L_step_0 = 100.0 # amplitude of the first step
    L_step_1 = 170.0 # amplitude of the second step
    
    L_sin_off = 40.0 # offset of the sinus
    L_sin_amp = 20.0 # amplitude of the sinus

t_steps = [t_step_0, t_step_1]
t_off_sin = np.max(t_steps)


def L_ref_np(t_in):
    return np.piecewise(
        t_in,
        [t_in < t_step_0, (t_in >= t_step_0) & (t_in < t_step_1), t_in >= t_step_1],
        [
            L_step_0,
            L_step_1,
            lambda x: L_sin_off + L_sin_amp * np.sin(2 * np.pi * f_ref * (x - t_off_sin))
        ]
    )

t0,tf = 0,15
N =150
t = np.linspace(t0,tf,N)
L = []
for ti in t:
    L.append(L_ref_np(ti))

from matplotlib.ticker import MultipleLocator

plt.figure(figsize=(7,3))
plt.plot(t, L, '--k')

plt.ylabel('Lift (g)', fontsize=fontsize)
plt.xlabel('t (s)', fontsize=fontsize)

ax = plt.gca()
ax.yaxis.set_major_locator(MultipleLocator(20))  # 20 g spacing

plt.grid()
plt.tight_layout()

plt.show()
plt.savefig('C:/Users/poletti/OneDrive - vki.ac.be/PostDoc/ARTICLES/experiment/lref.pdf')
