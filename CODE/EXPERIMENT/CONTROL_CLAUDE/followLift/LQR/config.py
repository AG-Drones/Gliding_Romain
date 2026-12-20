# -*- coding: utf-8 -*-
"""
Created on Mon Jul 20 13:37:28 2026

@author: poletti
"""

from dataclasses import dataclass, field, replace
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class HardwareConfig:
    #### Serial port
    encoder_port: str = "/dev/ttyUSB0"
    fan_port: str = "/dev/ttyUSB1"
    baud_rate: int = 115_200
    
    #### LC 
    load_cell_count: int = 8
    load_cell_channel: str = "A"
    load_cell_gain: int = 128
    samples_per_weight: int = 1
    times_per_sample: int = 3
    
    #### Motor
    motor_delay_us: int = 1_000
    motor_resolution: int = 1_600
    motor_tolerance_steps: int = 1


@dataclass(frozen=True)
class MpcConfig:
    
    w_alpha: float = 5
    w_U: float = 0.0001
    w_smooth_step: float = 1
    w_smooth_duty: float = 5

    final_time: float = 15.0
    model_dt: float = 0.005
    sampling_dt: float = 0.01
    repetitions: int = 1 # number of times the MPC episode is repeated
    
    # Sampling time
    f_sc: float    = 5
    dT_sc: float   = 0.2
    dT_meas: float = 0.15
    
    dT_sc_control: float = 0.1 # control every dT_sc_control (s)
    eps_control_j: float= 0.00001
    ncontrol_tick_horizon: int = 10 # dummy
    ncontrol_horizon: int = 10 # dummy
    lower_bounds: jax.Array = field(default_factory = lambda: jnp.empty(0))
    upper_bounds: jax.Array = field(default_factory = lambda: jnp.empty(0))
    

    motor_min: float = -1.0
    motor_max: float = 1.0
    fan_min: float = 40.0
    fan_max: float = 50.0    

    # Cost function
    lift_weight: float = 1.0
    angle_weight: float = 5.0
    fan_weight: float = 0.001
    motor_smoothness_weight: float = 1.0
    fan_smoothness_weight: float = 1.0
    
    # Mpc solver
    max_iter: int = 10 
    tolerance: float = 1e-2
    q_solver_name: str = "lbfgs"


@dataclass(frozen=True)
class PathConfig:
    calibration_num_w: float # for the weight
    calibration_num_p: float # for the polars
    output: str = "../MPC/CL_data"
    zero_encoder: str = "../ZERO_ENCODER"
    fan_data: str = "./fan_npy"
    def __post_init__(self):
        object.__setattr__(
            self,
            "folder_polar",
            f"../DIOGENIS/polar_{self.calibration_num_p}/",
        )
        object.__setattr__(
            self,
            "folder_weight",
            f"../Post processing/weight_output/CALIBRATION_{self.calibration_num_w}/",
        )
        
        
def compute_bounds_mpc(horizon_time,safety_margin,params):
    '''

    Parameters
    ----------
    horizon_time : TYPE
        DESCRIPTION.
    safety_margin : TYPE
        control is applied every safety_margin*model_dt
    params : TYPE
        DESCRIPTION.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    None.

    '''
    dt_control = params.model_dt
    dT_sc      = params.dT_sc
    dT_meas    = params.dT_meas
    dT_meas    = params.dT_meas
    u_min      = params.motor_min
    u_max      = params.motor_max
    U_min      = params.fan_min
    U_max      = params.fan_max
    
    th = horizon_time
    th_eff = th - th/dT_sc * dT_meas
    dT_sc_control = dt_control * safety_margin

    ncontrol_tick_horizon = int(th_eff / dT_sc_control)
    nNocontrol_tick_horizon = (th - th_eff) / dT_sc_control
    ncontrol_horizon = int((ncontrol_tick_horizon + nNocontrol_tick_horizon)*safety_margin)

    # if ncontrol_horizon % (dT_sc/dT_sc_control) !=0:
    #     raise ValueError('Error when defining ncontrol_horizon')

        
    print('Horizon time = {} s'.format(th))
    print('Control will be done every {} s'.format(dT_sc_control))

    # bounds arrays for vector optimization
    lower_bounds_np = np.empty(2 * ncontrol_tick_horizon, dtype=np.float64)
    upper_bounds_np = np.empty(2 * ncontrol_tick_horizon, dtype=np.float64)
    lower_bounds_np[0::2] = u_min
    upper_bounds_np[0::2] = u_max
    lower_bounds_np[1::2] = U_min
    upper_bounds_np[1::2] = U_max

    lower_bounds = jnp.array(lower_bounds_np)
    upper_bounds = jnp.array(upper_bounds_np)
    
    updated_params = replace(params, dT_sc_control=dT_sc_control, ncontrol_tick_horizon=ncontrol_tick_horizon,ncontrol_horizon=ncontrol_horizon,lower_bounds=lower_bounds,upper_bounds=upper_bounds)
    
    return updated_params
    
def compute_bounds_mpc_CL(horizon_time,params):
    '''

    Parameters
    ----------
    horizon_time : TYPE
        DESCRIPTION.
    safety_margin : TYPE
        control is applied every safety_margin*model_dt
    params : TYPE
        DESCRIPTION.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    None.

    '''
    dt_control    = params.model_dt
    dT_sc_control = params.dT_sc_control
    dT_sc      = params.dT_sc
    dT_meas    = params.dT_meas
    dT_meas    = params.dT_meas
    u_min      = params.motor_min
    u_max      = params.motor_max
    U_min      = params.fan_min
    U_max      = params.fan_max
    
    th = horizon_time
    th_eff = th - th/dT_sc * dT_meas


    ncontrol_tick_horizon = int(th / dT_sc_control)
    ncontrol_horizon = int(th / dt_control)

    # if ncontrol_horizon % (dT_sc/dT_sc_control) !=0:
    #     raise ValueError('Error when defining ncontrol_horizon')

        
    print('Horizon time = {} s'.format(th))
    print('Control will be done every {} s'.format(dT_sc_control))

    # bounds arrays for vector optimization
    lower_bounds_np = np.empty(2 * ncontrol_tick_horizon, dtype=np.float64)
    upper_bounds_np = np.empty(2 * ncontrol_tick_horizon, dtype=np.float64)
    lower_bounds_np[0::2] = u_min
    upper_bounds_np[0::2] = u_max
    lower_bounds_np[1::2] = U_min
    upper_bounds_np[1::2] = U_max

    lower_bounds = jnp.array(lower_bounds_np)
    upper_bounds = jnp.array(upper_bounds_np)
    
    updated_params = replace(params, dT_sc_control=dT_sc_control, ncontrol_tick_horizon=ncontrol_tick_horizon,ncontrol_horizon=ncontrol_horizon,lower_bounds=lower_bounds,upper_bounds=upper_bounds)
    
    return updated_params
    
def compute_bounds_1D_mpc_CL(horizon_time,params):
    '''

    Parameters
    ----------
    horizon_time : TYPE
        DESCRIPTION.
    safety_margin : TYPE
        control is applied every safety_margin*model_dt
    params : TYPE
        DESCRIPTION.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    None.

    '''
    dt_control    = params.model_dt
    dT_sc_control = params.dT_sc_control
    dT_sc      = params.dT_sc
    dT_meas    = params.dT_meas
    dT_meas    = params.dT_meas
    u_min      = params.motor_min
    u_max      = params.motor_max
    U_min      = params.fan_min
    U_max      = params.fan_max
    
    th = horizon_time
    th_eff = th - th/dT_sc * dT_meas

    ncontrol_tick_horizon = int(th / dT_sc_control)
    ncontrol_horizon = int(th / dt_control)

    # if ncontrol_horizon % (dT_sc/dT_sc_control) !=0:
    #     raise ValueError('Error when defining ncontrol_horizon')

        
    print('Horizon time = {} s'.format(th))
    print('Control will be done every {} s'.format(dT_sc_control))

    # bounds arrays for vector optimization
    lower_bounds_np = np.empty(ncontrol_tick_horizon, dtype=np.float64)
    upper_bounds_np = np.empty(ncontrol_tick_horizon, dtype=np.float64)
    lower_bounds_np[:] = u_min
    upper_bounds_np[:] = u_max

    lower_bounds = jnp.array(lower_bounds_np)
    upper_bounds = jnp.array(upper_bounds_np)
    
    updated_params = replace(params, dT_sc_control=dT_sc_control, ncontrol_tick_horizon=ncontrol_tick_horizon,ncontrol_horizon=ncontrol_horizon,lower_bounds=lower_bounds,upper_bounds=upper_bounds)
    
    return updated_params
def compute_bounds_1D_mpc_CL(horizon_time,params):
    '''

    Parameters
    ----------
    horizon_time : TYPE
        DESCRIPTION.
    safety_margin : TYPE
        control is applied every safety_margin*model_dt
    params : TYPE
        DESCRIPTION.

    Raises
    ------
    ValueError
        DESCRIPTION.

    Returns
    -------
    None.

    '''
    dt_control    = params.model_dt
    dT_sc_control = params.dT_sc_control
    dT_sc      = params.dT_sc
    dT_meas    = params.dT_meas
    dT_meas    = params.dT_meas
    u_min      = params.motor_min
    u_max      = params.motor_max
    U_min      = params.fan_min
    U_max      = params.fan_max
    
    th = horizon_time
    th_eff = th - th/dT_sc * dT_meas

    ncontrol_tick_horizon = int(th / dT_sc_control)
    ncontrol_horizon = int(th / dt_control)

    # if ncontrol_horizon % (dT_sc/dT_sc_control) !=0:
    #     raise ValueError('Error when defining ncontrol_horizon')

        
    print('Horizon time = {} s'.format(th))
    print('Control will be done every {} s'.format(dT_sc_control))

    # bounds arrays for vector optimization
    lower_bounds_np = np.empty(ncontrol_tick_horizon, dtype=np.float64)
    upper_bounds_np = np.empty(ncontrol_tick_horizon, dtype=np.float64)
    lower_bounds_np[:] = u_min
    upper_bounds_np[:] = u_max

    lower_bounds = jnp.array(lower_bounds_np)
    upper_bounds = jnp.array(upper_bounds_np)
    
    updated_params = replace(params, dT_sc_control=dT_sc_control, ncontrol_tick_horizon=ncontrol_tick_horizon,ncontrol_horizon=ncontrol_horizon,lower_bounds=lower_bounds,upper_bounds=upper_bounds)
    
    return updated_params
