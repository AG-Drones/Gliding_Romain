# -*- coding: utf-8 -*-
"""
Created on Mon Sep  7 17:14:34 2026

@author: poletti
"""

"""Online cascaded LQR controller for the variable-pitch test bench.

The hardware acquisition, filtering, safety checks, reference, polar loading,
logging, and plotting follow the online MPC experiment.  The horizon optimizer
is replaced by a gain designed once from the identified model before the
experiment.  During the experiment the controller receives only measured lift,
measured pitch, filtered pitch rate, and the pulse-based motor-angle estimate.
Neither commanded nor effective fan duty is passed to the controller.
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import matplotlib.pyplot as plt
import numpy as np
import serial
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE_DIR))
print(CODE_DIR)
from TOOLBOX.ENCODER.encoder import *
from TOOLBOX.LOAD_CELLS.calibration import *
from TOOLBOX.FAN_ARRAY.fan import *
from TOOLBOX.FUNCTIONS.functionBank import *
from TOOLBOX.UTILS.utils import (
    av_mat,
    rawToForce,
    plotPolarsData,
    computeCoeffPolar,
    removeOutlierFilter,
    loadPolarData,
)

test_name = 'LQR_cascade_force_feedback'
cal_nb = 37

# Path shortcuts
HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[2]

def _original_L_ref_np(time_s):
    """The ``ref_2`` lift reference used by the original online MPC file."""
    time_s = np.asarray(time_s, dtype=float)
    return np.where(
        time_s < 4.0,
        20.0,
        np.where(
            time_s < 5.5,
            40.0,
            40.0 + 20.0 * np.sin(2.0 * np.pi * 0.1 * (time_s - 5.5)),
        ),
    )


#%% Config
from config import HardwareConfig, PathConfig

# Include Serial port, LC and stepper motor
times_per_sample = 5
hardware_config   = HardwareConfig(encoder_port="/dev/ttyUSB0",fan_port="/dev/ttyUSB1", times_per_sample = times_per_sample)

ser_encoder = serial.Serial(hardware_config.encoder_port, 115200, timeout=1)
ser_fan = serial.Serial(hardware_config.fan_port, 115200, timeout=1)

print(type(ser_encoder))

delta_theta = np.deg2rad(360/hardware_config.motor_resolution)
tolerance_motor = hardware_config.motor_tolerance_steps*delta_theta
delay_motor = hardware_config.motor_delay_us


nlc = hardware_config.load_cell_count


# Experiment settings
save_var = True
tf            = 15.0
dT_sc_control = 0.2
model_dt      = 0.005
nrepeat       = 5  # number of time MPC exp is repeated
fan_min = 30.0
fan_max = 50.0
fan_initial = 40.0
fan_nominal = 40.0

# Inner-LQR model and weights.  The gain is calculated once below, before the
# hardware loop, and is never recomputed during an experiment.
zeta_opt = 0.029
wn_opt = 109.44
b1_opt = -5.12
design_lift_g = 30.0
lift_error_scaling = 40.0
wing_angle_scale = np.deg2rad(12.0)
wing_rate_scale = np.deg2rad(50.0)
motor_angle_scale = np.deg2rad(12.0)
q_lift = 10.0
q_wing_angle = 0.2
q_wing_rate = 0.05
q_motor_angle = 0.05
r_pulses = 0 #0.25

# Outer measured-force PI.  The force error is normalized by
# lift_error_scaling.  These gains convert that normalized error to an angle.
force_kp_deg = 4
force_ki_deg_per_s = 8.0
integral_limit = 2.0

# Pulse and angle constraints.
max_pulses_per_decision = 10
motor_angle_limit = np.deg2rad(12.0)
pitch_soft_limit = np.deg2rad(12.0)
hard_pitch_limit_deg = 17.0
umin = -max_pulses_per_decision
umax = max_pulses_per_decision


# Reference used to expose the value of prediction.  "original" restores the
# reference imported from reference_lift.py without requiring any other edits.
reference_case = "original"

reference_lift_base = 50.0
reference_lift_low = 30.0
reference_lift_high = 58.0

reference_descent_start = 5.0
reference_descent_end = 5.25
reference_ascent_start = 6.2
reference_ascent_end = 6.5
reference_return_start = 10.0
reference_return_end = 10.8


def _smooth_step_np(t, t_start, t_end):
    """Vectorized cubic transition from zero to one."""
    t = np.asarray(t, dtype=float)
    x = np.clip((t - t_start) / (t_end - t_start), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _horizon_sensitive_reference_np(t):
    descent = _smooth_step_np(
        t, reference_descent_start, reference_descent_end
    )
    ascent = _smooth_step_np(
        t, reference_ascent_start, reference_ascent_end
    )
    return_to_base = _smooth_step_np(
        t, reference_return_start, reference_return_end
    )
    return (
        reference_lift_base
        + (reference_lift_low - reference_lift_base) * descent
        + (reference_lift_high - reference_lift_low) * ascent
        + (reference_lift_base - reference_lift_high) * return_to_base
    )


if reference_case == "short_valley_then_ascent":
    L_ref_np = _horizon_sensitive_reference_np
elif reference_case == "original":
    L_ref_np = _original_L_ref_np
else:
    raise ValueError(f"Unknown reference_case: {reference_case}")

sleep_after_control = False

control_steps_float = dT_sc_control / model_dt
control_steps = int(round(control_steps_float))
if not np.isclose(control_steps, control_steps_float):
    raise ValueError("dT_sc_control must be an integer multiple of model_dt")


def prescribed_fan_duty(time_s):
    """Known gust command sent to the fans, but hidden from the controller."""
    if time_s < 3.0:
        return 40.0
    if time_s < 6.0:
        return 40.0
    if time_s < 9.0:
        return 40.0
    if time_s < 12.0:
        return 40.0
    return 40.0


print(
    '============= \n T_f = {} s \n LQR control every {} s '
    '\n fan duty is prescribed and is not controller feedback \n ============= '.format(
        tf, dT_sc_control
    )
)

# Include the different paths
CALIBRATION_NUM_w = cal_nb
CALIBRATION_NUM_p = cal_nb
folder_out = str(HERE / 'output_data' / time.strftime('%Y%m%d_%H%M%S'))
path_config = SimpleNamespace(
    folder_polar=str(CODE_ROOT /  'CALIBRATION/data/polar/' / f'polar_{CALIBRATION_NUM_p}') + '/',
    folder_weight=str(CODE_ROOT / 'CALIBRATION/data' / 'weight_output' / f'CALIBRATION_{CALIBRATION_NUM_w}') + '/',
    zero_encoder=str(CODE_ROOT / 'TOOLBOX/ZERO_ENCODER'))
folder_polar  = path_config.folder_polar
folder_weight = path_config.folder_weight  + basis_type + '/'



# Polar
#duty_cycle_list = [0, 30, 32.5, 35,37.5, 40,42.5, 45, 47.5, 50]
duty_cycle_list = [0, 30, 35, 40, 45, 50]
#duty_cycle_list = [0, 30, 40, 50]
duty_cycle_list_noZero = np.array(duty_cycle_list[1:])

nrepeat_wind         = 2
remove_outlier_polar = True

basis_type = 'lc_reduced'

print(f'\n =========== \n Using {basis_type} \n=========== \n')

ridge_model     = joblib.load(folder_weight + "ridge_model.joblib")
scaler          = joblib.load(folder_weight + "x_scaler.joblib")
#ridge_model_mom = joblib.load(folder_weight + "ridge_model_mom.joblib")
# scaler_mom = joblib.load(folder_weight + "x_scaler_mom.joblib")

ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}

pitch_list, X_pitch_flow, Y_pitch_flow, L_interp_noFlow, D_interp_noFlow = loadPolarData(duty_cycle_list,nrepeat_wind,ridge_dict,removeOulier=remove_outlier_polar,folder_polar=folder_polar)

pitchAngle = pitch_list[0]
pitchAngle_rad = np.deg2rad(pitchAngle)

Lift_list_off = []
for j in range(len(duty_cycle_list_noZero)):
    Lift_list_off.append(Y_pitch_flow[j][0, :] - L_interp_noFlow(pitch_list[j]))

Lift_list_off = np.array(Lift_list_off, dtype=np.float64)
Lift_list_off = Lift_list_off.reshape(len(duty_cycle_list_noZero), len(pitchAngle))
duty_grid = np.asarray(duty_cycle_list_noZero, dtype=float)
alpha_grid = np.asarray(pitchAngle_rad, dtype=float)
lift_table = np.asarray(Lift_list_off, dtype=float)

########### Offline LQR design ############################

def lift_curve(duty, duty_grid, lift_table):
    """Interpolate the measured lift-vs-angle curve at one fixed duty."""
    duty = float(np.clip(duty, duty_grid[0], duty_grid[-1]))
    upper = int(np.searchsorted(duty_grid, duty, side="right"))
    lower = int(np.clip(upper - 1, 0, len(duty_grid) - 2))
    upper = lower + 1
    fraction = (
        (duty - duty_grid[lower])
        / (duty_grid[upper] - duty_grid[lower])
    )
    return (
        (1.0 - fraction) * lift_table[lower]
        + fraction * lift_table[upper]
    )


def aerodynamic_trim(
    duty,
    target_lift_g,
    duty_grid,
    alpha_grid,
    lift_table,
    preferred_alpha=0.0,
):
    """Invert the polar on a positive-slope, non-stalled branch."""
    curve = lift_curve(duty, duty_grid, lift_table)
    candidates = []
    for index in range(len(alpha_grid) - 1):
        alpha_1, alpha_2 = alpha_grid[index:index + 2]
        if alpha_2 < -motor_angle_limit or alpha_1 > motor_angle_limit:
            continue
        lift_1, lift_2 = curve[index:index + 2]
        if lift_2 == lift_1:
            continue
        fraction = (target_lift_g - lift_1) / (lift_2 - lift_1)
        if -1.0e-12 <= fraction <= 1.0 + 1.0e-12:
            trim = alpha_1 + fraction * (alpha_2 - alpha_1)
            if abs(trim) <= motor_angle_limit + 1.0e-12:
                slope = (lift_2 - lift_1) / (alpha_2 - alpha_1)
                candidates.append((float(trim), float(slope)))

    positive_slope = [item for item in candidates if item[1] > 0.0]
    usable = positive_slope or candidates
    if not usable:
        mask = np.abs(alpha_grid) <= motor_angle_limit + 1.0e-12
        raise ValueError(
            f"{target_lift_g:.2f} g is outside the lift range "
            f"[{curve[mask].min():.2f}, {curve[mask].max():.2f}] g at "
            f"the fixed {duty:.1f}% nominal calibration"
        )
    return min(usable, key=lambda item: abs(item[0] - preferred_alpha))


def control_interval_matrices(control_steps, dt=model_dt):
    """Explicit fine-step model, lifted to one LQR control interval."""
    a1 = 2.0 * zeta_opt * wn_opt
    a0 = wn_opt**2
    b1 = b1_opt
    b0 = wn_opt**2

    # Fine-step state: x = [wing angle, wing rate, motor angle].
    # Input p is a signed number of motor pulses.
    pulse_to_rate = b1 * delta_theta + b0 * dt * delta_theta
    A_f = np.asarray([
        [1.0 - a0 * dt**2, dt * (1.0 - a1 * dt), b0 * dt**2],
        [-a0 * dt, 1.0 - a1 * dt, b0 * dt],
        [0.0, 0.0, 1.0],
    ])
    B_f = np.asarray([
        [dt * pulse_to_rate],
        [pulse_to_rate],
        [delta_theta],
    ])

    # The pulse bundle is sent at the start of the control interval.
    A_p = np.linalg.matrix_power(A_f, control_steps)
    B_p = np.linalg.matrix_power(A_f, control_steps - 1) @ B_f
    return A_f, B_f, A_p, B_p


def solve_discrete_are(
    A,
    B,
    Q,
    R,
    tolerance=1.0e-10,
    maximum_iterations=10_000,
):
    """Dependency-free Riccati iteration used only before the experiment."""
    P = Q.copy()
    for _ in range(maximum_iterations):
        middle = R + B.T @ P @ B
        P_next = (
            Q
            + A.T @ P @ A
            - A.T @ P @ B @ np.linalg.solve(middle, B.T @ P @ A)
        )
        P_next = 0.5 * (P_next + P_next.T)
        if np.max(np.abs(P_next - P)) <= tolerance:
            return P_next
        P = P_next
    raise RuntimeError("Discrete Riccati iteration did not converge")


def design_inner_lqr():
    """Calculate the fixed mechanical LQR gain before hardware acquisition."""
    design_trim, lift_slope = aerodynamic_trim(
        fan_nominal,
        design_lift_g,
        duty_grid,
        alpha_grid,
        lift_table,
    )
    A_f, B_f, A_p, B_p = control_interval_matrices(control_steps)
    scales = np.asarray([
        wing_angle_scale,
        wing_rate_scale,
        motor_angle_scale,
    ])

    # x_s = S^-1 x, hence A_s = S^-1 A_p S and B_s = S^-1 B_p.
    A_s = A_p * scales[None, :] / scales[:, None]
    B_s = B_p / scales[:, None]
    C_L = np.asarray([[
        lift_slope * wing_angle_scale / lift_error_scaling,
        0.0,
        0.0,
    ]])
    Q = (
        q_lift * C_L.T @ C_L
        + np.diag([q_wing_angle, q_wing_rate, q_motor_angle])
    )
    R = np.asarray([[r_pulses]])

    controllability = np.hstack([
        np.linalg.matrix_power(A_s, index) @ B_s
        for index in range(3)
    ])
    if np.linalg.matrix_rank(controllability) != 3:
        raise ValueError("The identified mechanical model is not controllable")

    P = solve_discrete_are(A_s, B_s, Q, R)
    K_lqr = np.linalg.solve(
        R + B_s.T @ P @ B_s,
        B_s.T @ P @ A_s,
    )
    poles = np.linalg.eigvals(A_s - B_s @ K_lqr)
    if np.max(np.abs(poles)) >= 1.0:
        raise ValueError("The designed inner LQR is unstable")

    model = {
        "A_f": A_f,
        "B_f": B_f,
        "A_p": A_p,
        "B_p": B_p,
        "A_s": A_s,
        "B_s": B_s,
        "Q": Q,
        "R": R,
    }
    return K_lqr, scales, design_trim, poles, model


class CascadedForceLQR:
    """Outer measured-force PI and inner mechanical-state LQR."""

    def __init__(self, gain, scales, initial_trim):
        self.gain = np.asarray(gain, dtype=float)
        self.scales = np.asarray(scales, dtype=float)
        self.design_trim = float(initial_trim)
        self.force_kp_rad = np.deg2rad(force_kp_deg)
        self.force_ki_rad_per_s = np.deg2rad(force_ki_deg_per_s)
        self.reset()

    def reset(self):
        self.integral_error = 0.0
        self.previous_nominal_trim = self.design_trim

    def _force_corrected_trim(
        self,
        nominal_trim,
        normalized_force_error,
        integral_error,
    ):
        raw_trim = (
            nominal_trim
            - self.force_kp_rad * normalized_force_error
            - self.force_ki_rad_per_s * integral_error
        )
        corrected_trim = float(np.clip(
            raw_trim,
            -motor_angle_limit,
            motor_angle_limit,
        ))
        return corrected_trim, float(raw_trim)

    def _inner_feedback(self, wing_angle, wing_rate, motor_angle, trim):
        normalized_state = np.asarray([
            (wing_angle - trim) / self.scales[0],
            wing_rate / self.scales[1],
            (motor_angle - trim) / self.scales[2],
        ])
        return -float((self.gain @ normalized_state).item())

    def _limit_pulses(self, raw_pulses, wing_angle, motor_angle):
        requested = int(np.rint(raw_pulses))
        lower_angle = int(np.ceil(
            (-motor_angle_limit - motor_angle) / delta_theta - 1.0e-12
        ))
        upper_angle = int(np.floor(
            (motor_angle_limit - motor_angle) / delta_theta + 1.0e-12
        ))
        lower = max(-max_pulses_per_decision, lower_angle)
        upper = min(max_pulses_per_decision, upper_angle)
        limited = int(np.clip(requested, lower, upper))

        if wing_angle >= pitch_soft_limit and limited > 0:
            return 0
        if wing_angle <= -pitch_soft_limit and limited < 0:
            return 0
        return limited

    def command(
        self,
        measured_lift_g,
        wing_angle,
        wing_rate,
        motor_angle,
        reference_lift_g,
        integration_dt,
    ):
        """Return the signed pulse bundle; no fan signal enters this method."""
        signals = np.asarray([
            measured_lift_g,
            wing_angle,
            wing_rate,
            motor_angle,
            reference_lift_g,
            integration_dt,
        ])
        if not np.all(np.isfinite(signals)):
            raise ValueError("Non-finite controller input")
        if integration_dt <= 0.0:
            raise ValueError("integration_dt must be positive")

        nominal_trim, _ = aerodynamic_trim(
            fan_nominal,
            reference_lift_g,
            duty_grid,
            alpha_grid,
            lift_table,
            preferred_alpha=self.previous_nominal_trim,
        )
        self.previous_nominal_trim = nominal_trim

        normalized_error = (
            measured_lift_g - reference_lift_g
        ) / lift_error_scaling
        candidate_integral = float(np.clip(
            self.integral_error + integration_dt * normalized_error,
            -integral_limit,
            integral_limit,
        ))

        corrected_trim, raw_trim = self._force_corrected_trim(
            nominal_trim,
            normalized_error,
            candidate_integral,
        )
        raw_pulses = self._inner_feedback(
            wing_angle,
            wing_rate,
            motor_angle,
            corrected_trim,
        )
        pulses = self._limit_pulses(
            raw_pulses,
            wing_angle,
            motor_angle,
        )
        actuator_saturated = pulses != int(np.rint(raw_pulses))

        # Conditional integration: reject an update that pushes either the
        # corrected trim or the pulse command farther into saturation.
        old_trim, old_raw_trim = self._force_corrected_trim(
            nominal_trim,
            normalized_error,
            self.integral_error,
        )
        raw_without_update = self._inner_feedback(
            wing_angle,
            wing_rate,
            motor_angle,
            old_trim,
        )
        integral_worsens_trim_limit = (
            abs(raw_trim - corrected_trim)
            > abs(old_raw_trim - old_trim) + 1.0e-12
        )
        integral_worsens_actuator_limit = (
            actuator_saturated
            and abs(raw_pulses) > abs(raw_without_update)
        )

        if not (
            integral_worsens_trim_limit
            or integral_worsens_actuator_limit
        ):
            self.integral_error = candidate_integral
        else:
            corrected_trim = old_trim
            raw_trim = old_raw_trim
            raw_pulses = raw_without_update
            pulses = self._limit_pulses(
                raw_pulses,
                wing_angle,
                motor_angle,
            )
            actuator_saturated = pulses != int(np.rint(raw_pulses))

        trim_saturated = not np.isclose(corrected_trim, raw_trim)
        return (
            pulses,
            raw_pulses,
            corrected_trim,
            nominal_trim,
            normalized_error,
            actuator_saturated or trim_saturated,
        )


# Offline stage: this runs once, before the experiment loop.
lqr_gain, state_scales, design_trim, lqr_poles, lqr_model = (
    design_inner_lqr()
)
print("A_f =\n", lqr_model["A_f"])
print("B_f =\n", lqr_model["B_f"])
print("Inner LQR gain [wing angle, wing rate, motor angle] =\n", lqr_gain)
print("Closed-loop pole magnitudes =", np.abs(lqr_poles))
print(
    "Outer force PI: Kp={:.3f} deg/error, Ki={:.3f} deg/(error s)".format(
        force_kp_deg,
        force_ki_deg_per_s,
    )
)

#%% Hardware experiment
nameZero = 'zeroEncoder.npy'
zero_pitch = np.load(
    path_config.zero_encoder + '/' + nameZero,
    allow_pickle=True,
)

# Lift and pitch-rate filters.
L_filtered = 0.0
theta_w_dot_curr_filtered = 0.0
filter_initialized_orig = False
alpha = 1.0
remove_outlier_raw = True
remove_outlier_RT = True
alpha_theta_dot = 0.3

# Results from all repetitions.
L_list_list = []
Lmodel_list_list = []
L_noFilter_list_list = []
L_raw_list_list = []
angle_list_list = []
t_list_list = []
u_list_list = []
angle_dot_list_list = []
angle_mot_list_list = []
model_error_list_list = []
tracking_error_list_list = []
raw_control_list_list = []
nominal_trim_list_list = []
corrected_trim_list_list = []
integral_error_list_list = []
saturation_list_list = []


def read_one(hx):
    return hx.get_raw_data(times=times_per_sample)


lc_pool = None
U_cmd_curr = fan_initial

try:
    X_test_mat = np.empty((0, nlc))
    X_test_mat_noOutlier = np.empty((0, nlc))

    print("Init LC ...")
    hx_list = setup_and_reset_balance(
        channel=hardware_config.load_cell_channel,
        gain=hardware_config.load_cell_gain,
    )
    lc_pool = ThreadPoolExecutor(max_workers=nlc)

    # Encoder and motor initialization retained from the MPC experiment.
    get_positionDegree(ser_encoder)
    get_positionDegree(ser_encoder)

    print("Setting the pitch angle tolerance for the motor")
    setToleranceMotor_arduino(ser_encoder, tolerance_motor)

    print("Setting the delay between motor pulses")
    setDelayMotor_arduino(ser_encoder, 10000)

    print('We are at {} deg'.format(get_positionDegree(ser_encoder)))
    print('Going to zero deg', zero_pitch)
    time.sleep(1)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch)
    print(
        'We are now at {} deg'.format(
            get_positionDegree(ser_encoder) - zero_pitch
        )
    )
    time.sleep(1)
    setDelayMotor_arduino(ser_encoder, delay_motor)

    # Preparation for load-cell outlier filtering.
    thresold_outlier = np.ones(nlc) * 1.8
    thresold_outlier[3] = 50
    n_lookBefore_outlier = 10
    nmean_angle = 10

    for ii in range(nrepeat):
        print(
            '\n =============================================== '
            'Repetition {}/{} '
            '=============================================== \n'.format(
                ii + 1,
                nrepeat,
            )
        )

        U_cmd_curr = fan_initial
        set_allfans(ser_fan, U_cmd_curr, sleepTime=0.1)
        print('Fans are on at {}%'.format(U_cmd_curr))

        print(
            'We are at {} deg'.format(
                get_positionDegree(ser_encoder) - zero_pitch
            )
        )
        setDelayMotor_arduino(ser_encoder, 100000)
        gotoPitchAngle_arduino(ser_encoder, zero_pitch)
        setDelayMotor_arduino(ser_encoder, delay_motor)

        nsec = 2
        print('Sleep for {} s'.format(nsec))
        time.sleep(nsec)

        theta_deg = get_positionDegree(ser_encoder) - zero_pitch
        print("We'll restart from {} deg".format(theta_deg))

        # Plant state available to the deployed controller.
        theta_w_curr = np.deg2rad(theta_deg)
        theta_w_dot = 0.0
        theta_m_curr = np.deg2rad(theta_deg)

        # One fresh controller state per repetition; K_lqr stays fixed.
        controller = CascadedForceLQR(
            lqr_gain,
            state_scales,
            design_trim,
        )

        # Per-run bookkeeping.
        u_list = []
        t_list = []
        angle_list = []
        angle_dot_list = []
        angle_mot_list = []
        L_list = []
        Lmodel_list = []
        L_noFilter_list = []
        L_raw_list = []
        model_error_list = []
        tracking_error_list = []
        raw_control_list = []
        nominal_trim_list = []
        corrected_trim_list = []
        integral_error_list = []
        saturation_list = []

        L_filtered = 0.0
        theta_w_dot_curr_filtered = 0.0
        filter_initialized = filter_initialized_orig
        filter_thetaDot_initialized = filter_initialized_orig

        t0 = time.perf_counter()
        previous_angle_time = None
        previous_control_time = None

        while True:
            tcurr = time.perf_counter() - t0
            if tcurr >= tf:
                break

            print(tcurr)
            iteration_start = time.perf_counter()

            # Measure force: same load-cell acquisition and filtering as MPC.
            start_time_lc = time.perf_counter()
            results = list(lc_pool.map(read_one, hx_list))
            X_test = np.column_stack(results)
            X_test_mat = np.vstack((X_test_mat, X_test))

            if remove_outlier_raw:
                if X_test_mat_noOutlier.shape[0] > 0:
                    n_history = min(
                        n_lookBefore_outlier,
                        X_test_mat_noOutlier.shape[0],
                    )
                    X_ref = X_test_mat_noOutlier[-n_history:, :]
                else:
                    X_ref = X_test.copy()

                X_med = np.median(X_ref, axis=0)
                X_L_med = np.minimum(
                    X_med * thresold_outlier,
                    X_med / thresold_outlier,
                )
                X_U_med = np.maximum(
                    X_med * thresold_outlier,
                    X_med / thresold_outlier,
                )

                # Retain the sign-changing-channel treatment from the MPC file.
                channel_index = 3
                ind_neg = X_ref[:, channel_index] < 0
                ind_pos = X_ref[:, channel_index] > 0
                positive_scale = (
                    np.median(X_ref[ind_pos, channel_index])
                    if np.any(ind_pos)
                    else 0.0
                )
                negative_scale = (
                    np.median(np.abs(X_ref[ind_neg, channel_index]))
                    if np.any(ind_neg)
                    else 0.0
                )
                typical_abs = max(
                    positive_scale,
                    negative_scale,
                    np.finfo(float).eps,
                )
                half_width = (
                    typical_abs * thresold_outlier[channel_index] / 2.0
                )
                X_L_med[channel_index] = -half_width
                X_U_med[channel_index] = half_width

                valid = (
                    (X_test >= X_L_med[None, :])
                    & (X_test <= X_U_med[None, :])
                )
                for channel_index in range(nlc):
                    channel_valid = valid[:, channel_index]
                    replacement = (
                        np.median(X_test[channel_valid, channel_index])
                        if np.any(channel_valid)
                        else X_med[channel_index]
                    )
                    X_test[~channel_valid, channel_index] = replacement

            X_test_mat_noOutlier = np.vstack(
                (X_test_mat_noOutlier, X_test)
            )
            LD_i = rawToForce(
                np.atleast_2d(X_test).T,
                ridge_model,
                basis_type=basis_type,
                scaler=scaler,
            )
            L_meas_batch = (
                LD_i[0, :]
                - L_interp_noFlow(np.rad2deg(theta_w_curr))
            )
            t_lift_sample = time.perf_counter() - t0
            print('LC thread dt', time.perf_counter() - start_time_lc)

            L_raw_list.append(np.asarray(L_meas_batch).copy())
            if remove_outlier_RT:
                L_meas_k = float(np.median(L_meas_batch))
            else:
                L_meas_k = float(np.mean(L_meas_batch))
            L_noFilter_list.append(L_meas_k)

            if not filter_initialized:
                L_filtered = L_meas_k
                filter_initialized = True
            else:
                L_filtered += alpha * (L_meas_k - L_filtered)
            L_meas_k = float(L_filtered)

            L_ref_k = float(np.asarray(L_ref_np(tcurr)))
            integration_dt = (
                dT_sc_control
                if previous_control_time is None
                else tcurr - previous_control_time
            )
            previous_control_time = tcurr

            # Online stage: one matrix multiplication plus PI correction.
            # No fan command or effective fan estimate is supplied here.
            (
                pulse_command,
                raw_pulses,
                corrected_trim,
                nominal_trim,
                normalized_force_error,
                saturated,
            ) = controller.command(
                measured_lift_g=L_meas_k,
                wing_angle=theta_w_curr,
                wing_rate=theta_w_dot,
                motor_angle=theta_m_curr,
                reference_lift_g=L_ref_k,
                integration_dt=integration_dt,
            )

            # Apply the prescribed disturbance after computing the control.
            # It is deliberately not an argument of controller.command().
            U_cmd_new = float(np.clip(
                prescribed_fan_duty(tcurr),
                fan_min,
                fan_max,
            ))
            if not np.isclose(U_cmd_new, U_cmd_curr):
                set_allfans_fast(ser_fan, U_cmd_new)
            U_cmd_curr = U_cmd_new

            nominal_curve = lift_curve(
                fan_nominal,
                duty_grid,
                lift_table,
            )
            L_model = float(np.interp(
                np.clip(theta_w_curr, alpha_grid[0], alpha_grid[-1]),
                alpha_grid,
                nominal_curve,
            ))
            model_error = L_meas_k - L_model
            tracking_error = L_meas_k - L_ref_k

            print(
                'Meas:', L_meas_k,
                'Nominal model:', L_model,
                'Ref:', L_ref_k,
                'raw u:', raw_pulses,
                'pulse u:', pulse_command,
            )

            L_list.append(L_meas_k)
            Lmodel_list.append(L_model)
            model_error_list.append(model_error)
            tracking_error_list.append(tracking_error)
            raw_control_list.append(raw_pulses)
            nominal_trim_list.append(np.rad2deg(nominal_trim))
            corrected_trim_list.append(np.rad2deg(corrected_trim))
            integral_error_list.append(controller.integral_error)
            saturation_list.append(bool(saturated))

            direction = int(np.sign(pulse_command))
            npulses = abs(pulse_command)

            t_before_pulses = time.perf_counter()
            for _ in range(npulses):
                # Hardware direction is opposite to the model sign, as in MPC.
                moveOneStepWait_arduino(ser_encoder, -direction)
            theta_m_curr += pulse_command * delta_theta

            t_after_pulses = time.perf_counter()
            expected_move_time = npulses * delay_motor * 2 / 1.0e6
            if (
                sleep_after_control
                and t_after_pulses - t_before_pulses
                < 0.9 * expected_move_time
            ):
                time.sleep(
                    0.5
                    * (
                        expected_move_time
                        - (t_after_pulses - t_before_pulses)
                    )
                )

            # Preserve the signed pulse and prescribed fan command in the data.
            u_list.append([pulse_command, U_cmd_curr])

            a_tmp = np.zeros(nmean_angle)
            t_tmp = np.zeros_like(a_tmp)
            for i in range(nmean_angle):
                a_tmp[i] = substract_zeroPitch(
                    get_positionDegree(ser_encoder),
                    zero_pitch,
                )
                t_tmp[i] = time.perf_counter() - t0

            angle_deg = float(np.mean(a_tmp))
            angle_list.append(angle_deg)
            t_list.append(t_lift_sample)
            angle_mot_list.append(np.rad2deg(theta_m_curr))
            theta_w_curr = np.deg2rad(angle_deg)

            angle_measurement_time = float(np.mean(t_tmp))
            if len(angle_list) > 1 and previous_angle_time is not None:
                angle_dt = angle_measurement_time - previous_angle_time
                if angle_dt > 0.0:
                    theta_w_dot_unfiltered = (
                        np.deg2rad(angle_list[-1] - angle_list[-2])
                        / angle_dt
                    )
                else:
                    theta_w_dot_unfiltered = 0.0
            else:
                theta_w_dot_unfiltered = 0.0
            previous_angle_time = angle_measurement_time

            if not filter_thetaDot_initialized:
                theta_w_dot_curr_filtered = theta_w_dot_unfiltered
                filter_thetaDot_initialized = True
            else:
                theta_w_dot_curr_filtered += alpha_theta_dot * (
                    theta_w_dot_unfiltered
                    - theta_w_dot_curr_filtered
                )
            theta_w_dot = float(theta_w_dot_curr_filtered)
            angle_dot_list.append(np.rad2deg(theta_w_dot))

            if abs(angle_deg) > hard_pitch_limit_deg:
                print('STOPPING: pitch safety limit reached', angle_deg)
                break

            # A fixed period is required because K_lqr was designed at 0.2 s.
            iteration_elapsed = time.perf_counter() - iteration_start
            remaining = dT_sc_control - iteration_elapsed
            if remaining > 0.0:
                time.sleep(remaining)
            else:
                print(
                    'WARNING: control-period overrun by {:.4f} s'.format(
                        -remaining
                    )
                )

        L_list_list.append(L_list)
        Lmodel_list_list.append(Lmodel_list)
        L_noFilter_list_list.append(L_noFilter_list)
        L_raw_list_list.append(np.array(L_raw_list, dtype=object))
        angle_list_list.append(angle_list)
        angle_mot_list_list.append(angle_mot_list)
        angle_dot_list_list.append(angle_dot_list)
        t_list_list.append(t_list)
        u_list_list.append(u_list)
        model_error_list_list.append(model_error_list)
        tracking_error_list_list.append(tracking_error_list)
        raw_control_list_list.append(raw_control_list)
        nominal_trim_list_list.append(nominal_trim_list)
        corrected_trim_list_list.append(corrected_trim_list)
        integral_error_list_list.append(integral_error_list)
        saturation_list_list.append(saturation_list)
        print("--- {:.3f} seconds ---".format(time.perf_counter() - t0))

except KeyboardInterrupt:
    print("Interrupted by user (Ctrl+C). Saving what we have...")

except Exception as error:
    print("Exception occurred: {}. Saving what we have...".format(error))
    raise

finally:
    if lc_pool is not None:
        lc_pool.shutdown(wait=True)

    print('Switching off smoothly the fans')
    stop_smoothfan(ser_fan, U_cmd_curr)
    stop_fan(ser_fan)
    time.sleep(1)

    L_list_list = np.array(L_list_list, dtype=object)
    Lmodel_list_list = np.array(Lmodel_list_list, dtype=object)
    L_noFilter_list_list = np.array(L_noFilter_list_list, dtype=object)
    L_raw_list_list = np.array(L_raw_list_list, dtype=object)
    angle_list_list = np.array(angle_list_list, dtype=object)
    angle_dot_list_list = np.array(angle_dot_list_list, dtype=object)
    angle_mot_list_list = np.array(angle_mot_list_list, dtype=object)
    t_list_list = np.array(t_list_list, dtype=object)
    u_list_list = np.array(u_list_list, dtype=object)
    model_error_list_list = np.array(model_error_list_list, dtype=object)
    tracking_error_list_list = np.array(
        tracking_error_list_list,
        dtype=object,
    )
    raw_control_list_list = np.array(raw_control_list_list, dtype=object)
    nominal_trim_list_list = np.array(nominal_trim_list_list, dtype=object)
    corrected_trim_list_list = np.array(
        corrected_trim_list_list,
        dtype=object,
    )
    integral_error_list_list = np.array(
        integral_error_list_list,
        dtype=object,
    )
    saturation_list_list = np.array(saturation_list_list, dtype=object)

    print('the end')

    if save_var:
        save_folder = os.path.join(
            folder_out,
            (
                f"{reference_case}_dt{dT_sc_control}_"
                f"Kp{force_kp_deg}_Ki{force_ki_deg_per_s}_Q{q_lift}{q_wing_angle}{q_wing_rate}{q_motor_angle}R{r_pulses}_nogusts/"
            ),
        )
        os.makedirs(save_folder, exist_ok=True)
        print("Saving results to: {}".format(save_folder))

        np.save(
            save_folder + 'L_n{}_{}.npy'.format(nrepeat, test_name),
            L_list_list,
        )
        np.save(
            save_folder + 'LnoFilter_n{}_{}.npy'.format(nrepeat, test_name),
            L_noFilter_list_list,
        )
        np.save(
            save_folder + 'Lraw_n{}_{}.npy'.format(nrepeat, test_name),
            L_raw_list_list,
        )
        np.save(
            save_folder + 'Lmodel_n{}_{}.npy'.format(nrepeat, test_name),
            Lmodel_list_list,
        )
        np.save(
            save_folder + 'a_n{}_{}.npy'.format(nrepeat, test_name),
            angle_list_list,
        )
        np.save(
            save_folder + 'ad_n{}_{}.npy'.format(nrepeat, test_name),
            angle_dot_list_list,
        )
        np.save(
            save_folder + 'amot_n{}_{}.npy'.format(nrepeat, test_name),
            angle_mot_list_list,
        )
        np.save(
            save_folder + 't_n{}_{}.npy'.format(nrepeat, test_name),
            t_list_list,
        )
        np.save(
            save_folder + 'u_n{}_{}.npy'.format(nrepeat, test_name),
            u_list_list,
        )
        np.save(
            save_folder + 'model_error_n{}_{}.npy'.format(
                nrepeat,
                test_name,
            ),
            model_error_list_list,
        )
        np.save(
            save_folder + 'tracking_error_n{}_{}.npy'.format(
                nrepeat,
                test_name,
            ),
            tracking_error_list_list,
        )
        np.save(
            save_folder + 'raw_u_n{}_{}.npy'.format(nrepeat, test_name),
            raw_control_list_list,
        )
        np.save(
            save_folder + 'nominal_trim_n{}_{}.npy'.format(
                nrepeat,
                test_name,
            ),
            nominal_trim_list_list,
        )
        np.save(
            save_folder + 'corrected_trim_n{}_{}.npy'.format(
                nrepeat,
                test_name,
            ),
            corrected_trim_list_list,
        )
        np.save(
            save_folder + 'integral_n{}_{}.npy'.format(
                nrepeat,
                test_name,
            ),
            integral_error_list_list,
        )
        np.save(
            save_folder + 'saturation_n{}_{}.npy'.format(
                nrepeat,
                test_name,
            ),
            saturation_list_list,
        )
        np.save(
            save_folder + 'X_n{}_{}.npy'.format(nrepeat, test_name),
            X_test_mat.T,
        )
        np.save(
            save_folder + 'Xno_n{}_{}.npy'.format(nrepeat, test_name),
            X_test_mat_noOutlier.T,
        )
        np.save(save_folder + 'K_lqr.npy', lqr_gain)
        np.save(save_folder + 'A_f.npy', lqr_model["A_f"])
        np.save(save_folder + 'B_f.npy', lqr_model["B_f"])

    # Load-cell diagnostic plot retained from the MPC experiment.
    if X_test_mat.shape[0] > 0:
        fig, axs = plt.subplots(
            4,
            2,
            figsize=(6, 10),
            constrained_layout=True,
        )
        axs = axs.flatten()
        for i in range(nlc):
            axs[i].plot(
                X_test_mat.T[i, :],
                'o-k',
                label='raw data',
            )
            axs[i].plot(
                X_test_mat_noOutlier.T[i, :],
                'o-b',
                label='raw data w/o outlier',
            )
            axs[i].set_title("{}".format(hx_labels[i]))
            axs[i].set_ylabel("Raw LC signal")
            axs[i].set_xlabel("Sample number")
            axs[i].grid(True)
            axs[i].legend()

    fig_runs, ax_runs = plt.subplots(figsize=(11, 6))
    measured_label_added = False
    for t_run, L_run in zip(t_list_list, L_list_list):
        t_run = np.asarray(t_run, dtype=float)
        L_run = np.asarray(L_run, dtype=float)
        n_run = min(t_run.size, L_run.size)
        if n_run == 0:
            continue
        valid_run = (
            np.isfinite(t_run[:n_run])
            & np.isfinite(L_run[:n_run])
        )
        ax_runs.plot(
            t_run[:n_run][valid_run],
            L_run[:n_run][valid_run],
            linewidth=1.3,
            alpha=0.55,
            label=(
                'Measured runs'
                if not measured_label_added
                else None
            ),
        )
        measured_label_added = True

    t_ref_plot = np.linspace(0.0, tf, 1000)
    ax_runs.plot(
        t_ref_plot,
        L_ref_np(t_ref_plot),
        '--k',
        linewidth=2.5,
        label='Reference lift',
    )
    ax_runs.set_xlabel('Time (s)')
    ax_runs.set_ylabel('Lift (g)')
    ax_runs.set_title('Cascaded LQR lift tracking')
    ax_runs.grid(True)
    ax_runs.legend()
    fig_runs.tight_layout()

    fig_angles, ax_angles = plt.subplots(figsize=(11, 6))
    for run_index, (
        t_run,
        angle_run,
        nominal_run,
        corrected_run,
    ) in enumerate(zip(
        t_list_list,
        angle_list_list,
        nominal_trim_list_list,
        corrected_trim_list_list,
    )):
        t_run = np.asarray(t_run, dtype=float)
        angle_run = np.asarray(angle_run, dtype=float)
        nominal_run = np.asarray(nominal_run, dtype=float)
        corrected_run = np.asarray(corrected_run, dtype=float)
        n_run = min(
            t_run.size,
            angle_run.size,
            nominal_run.size,
            corrected_run.size,
        )
        if n_run == 0:
            continue
        ax_angles.plot(
            t_run[:n_run],
            angle_run[:n_run],
            linewidth=1.2,
            alpha=0.6,
            label='Measured pitch' if run_index == 0 else None,
        )
        ax_angles.plot(
            t_run[:n_run],
            nominal_run[:n_run],
            ':',
            alpha=0.6,
            label='Nominal trim' if run_index == 0 else None,
        )
        ax_angles.plot(
            t_run[:n_run],
            corrected_run[:n_run],
            '--',
            alpha=0.6,
            label='Force-corrected trim' if run_index == 0 else None,
        )
    ax_angles.axhline(
        hard_pitch_limit_deg,
        color='r',
        linestyle=':',
        linewidth=1.2,
        label='Safety limits',
    )
    ax_angles.axhline(
        -hard_pitch_limit_deg,
        color='r',
        linestyle=':',
        linewidth=1.2,
    )
    ax_angles.set_xlabel('Time (s)')
    ax_angles.set_ylabel('Pitch angle (deg)')
    ax_angles.set_title('Measured and commanded pitch')
    ax_angles.grid(True)
    ax_angles.legend()
    fig_angles.tight_layout()

    fig_actions, ax_actions = plt.subplots(figsize=(11, 6))
    for run_index, (t_run, u_run) in enumerate(
        zip(t_list_list, u_list_list)
    ):
        t_run = np.asarray(t_run, dtype=float)
        u_run = np.asarray(u_run, dtype=float)
        if u_run.ndim != 2 or u_run.shape[1] < 1:
            continue
        n_run = min(t_run.size, u_run.shape[0])
        if n_run == 0:
            continue
        ax_actions.step(
            t_run[:n_run],
            u_run[:n_run, 0],
            where='post',
            linewidth=1.2,
            alpha=0.6,
            label='Applied pulses' if run_index == 0 else None,
        )
    ax_actions.axhline(0.0, color='k', linewidth=0.8)
    ax_actions.set_ylim(umin - 0.5, umax + 0.5)
    ax_actions.set_yticks(np.arange(umin, umax + 1, 1))
    ax_actions.set_xlabel('Time (s)')
    ax_actions.set_ylabel('Signed motor pulses')
    ax_actions.set_title('LQR motor actions')
    ax_actions.grid(True)
    ax_actions.legend()
    fig_actions.tight_layout()

    if len(t_list_list) > 0 and len(t_list_list[-1]) > 0:
        t_last = np.asarray(t_list_list[-1], dtype=float)
        L_last = np.asarray(L_list_list[-1], dtype=float)
        u_last = np.asarray(u_list_list[-1], dtype=float)
        n_last = min(t_last.size, L_last.size, u_last.shape[0])
        t_last = t_last[:n_last]
        L_last = L_last[:n_last]
        u_last = u_last[:n_last]

        figure, axes = plt.subplots(
            4,
            1,
            figsize=(10, 8),
            sharex=True,
        )
        axes[0].plot(
            t_last,
            L_ref_np(t_last),
            label='L_ref',
        )
        axes[0].plot(t_last, L_last, label='L_meas')
        axes[0].set_ylabel('Lift (g)')
        axes[0].legend()
        axes[1].plot(t_last, L_ref_np(t_last) - L_last)
        axes[1].set_ylabel('Reference - lift (g)')
        axes[2].step(
            t_last,
            u_last[:, 0],
            where='post',
        )
        axes[2].set_ylabel('Pulses')
        axes[3].step(
            t_last,
            u_last[:, 1],
            where='post',
            label='Prescribed fan command',
        )
        axes[3].set_ylabel('Fan PWM (%)')
        axes[3].set_xlabel('Time (s)')
        axes[3].legend()
        for axis in axes:
            axis.grid(True)
        figure.tight_layout()

    plt.show()
