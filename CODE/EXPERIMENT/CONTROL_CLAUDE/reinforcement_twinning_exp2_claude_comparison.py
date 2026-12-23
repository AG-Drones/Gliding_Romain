"""Run continuous reinforcement twinning on the variable-pitch test bench."""
import sys
import time as clock
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import serial
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import Ridge

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
TWIN_DIR = EXPERIMENT_DIR.parent / 'SIMULATION' / 'TWIN2'
sys.path[:0] = [str(EXPERIMENT_DIR), str(TWIN_DIR)]
sys.path.append(str(HERE))  # Last, so the sandbox only adds gp_surrogate and never shadows TWIN2 or TOOLBOX.

from TOOLBOX.ENCODER.encoder import get_positionDegree
from TOOLBOX.FAN_ARRAY.fan import set_allfans, stop_fan, stop_smoothfan
from TOOLBOX.FUNCTIONS.functionBank import (
    gotoPitchAngle_arduino, moveOneStepWait_arduino, setDelayMotor_arduino,
    setToleranceMotor_arduino,
)
from TOOLBOX.LOAD_CELLS.calibration import setup_and_reset_balance
from TOOLBOX.UTILS.utils import loadPolarData, rawToForce
from controller import LiftPI, pulse_command, wing_model
from lift_reference import lift_reference
from gp_surrogate import fit_calibrated_gp  # TWIN2's return_surrogate with optional noise and length floors.
from validation_fan import fan_disturbance


# %% Settings
# METHOD COMPARISON. This script is reinforcement_twinning_exp2_claude.py with a choice of surrogate.
# Return surrogate compared in the article (Table 2). For one run_seed, all modes share the initial policies, candidate
# sets and gusts. They differ only in the surrogate and in the twin updates:
#   'rt'         reinforcement twinning:  T_k(theta) (affine or not) + GP discrepancy, twin updated (EI acquisition)
#   'gp'         model-free GP:           GP on the measured cost alone, no twin (EI acquisition)
#   'fixed_twin' fixed-twin-assisted GP:  same as 'rt' with the starting twin, never updated (EI acquisition)
#   'adaptive'   adaptive model-based:    T_k(theta) alone, twin updated; next policy = lowest twin cost
surrogate_mode = 'rt'
run_seed = 0
# Optional, from a terminal: python3 reinforcement_twinning_exp2_claude_comparison.py gp 1
if len(sys.argv) == 3 and sys.argv[2].isdigit():
    surrogate_mode, run_seed = sys.argv[1], int(sys.argv[2])
assert surrogate_mode in ('rt', 'gp', 'fixed_twin', 'adaptive'), surrogate_mode
print(f'Surrogate mode: {surrogate_mode}, seed {run_seed}', flush=True)
cal_nb, polar_nb = 1, 1
basis_type = 'lc_reduced'

best_section = 'posterior'  # 'greedy' selects the lowest measured objective.
dt, duration = 0.005, 15.
base_pi_dt, lqr_dt = 0.1, 0.01
use_pi_average = True  # Faster PI with a rolling mean instead of the exponential filter.
pi_fac = 3  # PI rate multiplier and number of fresh lift readings in the mean.
pi_multiplier = pi_fac if use_pi_average else 1
assert isinstance(pi_multiplier, int) and 1 <= pi_multiplier <= round(base_pi_dt / dt)
pi_dt = base_pi_dt / pi_multiplier
lqr_steps = round(lqr_dt / dt)
use_lift_filter   = True  # Exponential PI filter when use_pi_average is False.
lift_filter_alpha = 0.5  # Weight of the new measurement in the exponential average.
n_initial, n_trials = 6, 12
n_candidates, plot_points = 100, 15
baseline_gains   = np.array([0., 0.])
gain_bounds      = np.array([[0., 10.], [0., 70.]])
use_affine_feedforward = True  # True tunes kappa, zeta, Kp, Ki using the fixed initial inverse.
kappa_bounds = (0.8, 2.)  # Lower bound raised from 0: kappa<0.6 gave costs far above the rest and dominated the calibration slope.
zeta_bounds_deg = (-5., 5.)
baseline_kappa, baseline_zeta_deg = 1., 0.  # Unmodified inverse
optimize_r = False        # True adds R to either control law.
lqr_pulse_weight = 0.01
r_bounds         = (0.0001, 0.1)

use_ard              = False
initial_length_scale = 0.3
ard_length_bounds    = (0.03, 2.)
ard_width_multiplier = 2.
ard_max_half_width, ard_face_margin = 0.5, 0.2
gp_only             = surrogate_mode == 'gp'
use_gp_correction   = surrogate_mode != 'adaptive'
use_affine_calibration = surrogate_mode != 'adaptive'  # False fixes beta_0 = 0 and beta_1 = 1, independently of GP correction.
alpha_gp            = 0.5
gp_heteroscedastic  = False  # True fixes each trial's GP noise to its jackknife variance and bypasses the shared floor.
gp_noise_floor      = True   # Lower bound on the GP noise: the variance of the trial cost estimated from its n_per_trial
                             # repetitions (leave-one-episode-out jackknife), averaged over the tested trials.
gp_noise_floor_factor = 1.   # Multiplies that estimate. The repetitions share their gust, so it covers sensor noise only.
gp_length_bounds    = (0.5, 10.)  # Bounds of the GP length multiplier (TWIN2 uses (0.1, 10.)). The lower bound keeps the
                                  # cost smooth on the scale of the spacing between tested policies.
gp_likelihood_steps = 2  # Set above zero to fit the GP likelihood and affine trend.
rng = np.random.default_rng(7 + run_seed)
ard_active          = use_ard and not gp_only

use_fan_delay              = True
fan_delay_s                = 0.61 if use_fan_delay else 0.
initial_tau    = 0.67 if use_fan_delay else 1.3  # Prior guess, as in the simulated benchmark (identified on run 2: 0.45).
use_calibration_coeffs     = False  # True fits the initial lift polar to the calibration measurements.
default_coeffs             = np.array([0., 100., 0.3, 5.])  # Prior guess of the twin and the feedforward (identified on run 2: [-21.92, -207.44, 1.08, 10.04]).
twin_tau                   = initial_tau
tau_bounds, accept_margin  = (0.3, 5.), 1e-3
fit_tau_after_steps_only   = True  # Score tau only during the first 1.5 s after each fan step.
fit_fan_delay              = True  # With use_fan_delay, twin updates refit the airflow delay together with tau.
fan_delay_bounds           = (0.3, 1.)  # s. Range searched for the delay.
fan_delay_step             = 0.01       # s. Resolution of the delay search (rounded to the dt grid).
twin_delay                 = fan_delay_s  # Airflow delay of the prediction twin. Updated by accepted twin fits.
controller_delay           = fan_delay_s  # Delay of the controller's fan estimate. Follows the twin only with update_feedforward.
update_trials = (6, 12) if surrogate_mode in ('rt', 'adaptive') else ()  # The last update only serves the final choice of the policy.
feedforward        = True
ff_gust_preview    = False  # False: the feedforward ignores the fan (no gust sensor, as on a drone) and inverts the polar
ff_nominal_duty    = 40.    # at this fixed duty (%). The feedback alone then rejects the gust.
update_feedforward = True  # Deploy accepted twin updates in subsequent policies
if use_affine_feedforward:
    feedforward = True
    update_feedforward = False  # Only the prediction twin adapts.
assimilation_return_weight = 0.
polar_ridge_alpha          = 1.
polar_scaling              = 'minmax'
coefficient_scales         = np.array([40., 300., 2., 10.])

use_filtered_lift_cost = True  # True scores the PI filtered lift on both plant and twin. RMSE stays raw.
alpha_cost          = 2.
pulse_switch_weight = 1.
use_binned_cost = True  # Score the lift error averaged in cost_bin windows instead of the raw squared error.
cost_bin        = 0.2   # s. Low-pass on the error: hides sensor noise, but the cost no longer resolves responses faster than this.
pulse_weight    = 0.01  # gf^2 per motor pulse per episode. Prices the lift ripple that actuation adds to the reading (about 0.26 in the raw cost).
confirm_top, confirm_repeats = 0, 3  # Extra bench episodes on the best posterior candidates before validation. 0 disables.
validation_repeats = 3       # Bench episodes per validated policy and validation gust. Their lift is pooled like a trial.
validation_random_gusts = 2  # Fixed random step gusts added to the smooth validation profile (0: smooth profile only).
validation_gust_seed = 1000  # Independent of run_seed: every run and every method is validated on the same gusts.
n_per_trial = 3  # Bench episodes run for every tested policy. The trial cost is computed on their average.
pool_trial_lift = True  # Tracking term of the trial cost: the lift readings of all n_per_trial episodes are averaged in each cost_bin window before squaring (lower noise floor and scatter). False: mean of the per-episode costs. Needs use_binned_cost.
assert isinstance(n_per_trial, int) and n_per_trial >= 1
if gp_heteroscedastic and (gp_only or use_gp_correction):
    if n_per_trial < 2:
        raise ValueError('gp_heteroscedastic needs at least two episodes per trial for the jackknife.')
    gp_noise_floor = False
confirm_shuffle = True  # Repeats run in rounds (one episode per candidate per round). True: random order inside each round, never the same position twice in a row. False: fixed posterior-rank order.
gain_edge_weight    = 0.
gain_edge_widths    = np.array([1., 5.])
use_integral = True  # False removes the integral action: Ki is held at fixed_ki in every policy and is not optimised.
fixed_ki     = 0.    # Ki (deg/s) of every policy when use_integral is False.

theta, mu, sigma = 1, 0., 15*np.sqrt(2)  # Keep the measurement noise level of this test.
measurement_std  = sigma / np.sqrt(2. * theta)
use_twin_noise = True  # Simulated lift only. The bench already measures noisy lift.
N_MC = 5  # Monte Carlo trials per policy, each with n_per_trial episodes when pooling lift.
random_fan = True  # True: every trial runs its own random step disturbance (its n_per_trial episodes share it), and the search minimises the expected cost over such disturbances.
random_fan_range = (35, 50)     # Duty bounds (%) of every level.
random_fan_steps = (1, 6)       # Number of duty changes per episode, drawn uniformly in this range (inclusive).
random_fan_min_jump = 5         # Smallest duty change of a step (%), so every step is a real disturbance.
random_fan_min_dwell = 1.5      # s. Shortest plateau: smallest time between two steps, and between a step and the episode start or end.
random_fan_time_grid = 0.5      # s. Step times are multiples of this.
random_fan_bank = 10            # Fixed random profiles averaged by the twin to predict the expected cost of a policy.
use_twin_read_gaps = True  # The twin gets a fresh lift reading only on some PI slots, like the rig (about 64 % of them). False: a fresh reading at every slot.
# P(gap = 1, 2, ... PI slots between two fresh readings). Measured on data/1.npz (20 episodes, pi_fac 3, times_per_sample 3).
# A load-cell batch that is still running at the next slot delays the reading by a slot. Re-measure if pi_fac or times_per_sample change.
twin_read_gap_pmf = np.array([0.4517, 0.5457, 0.0019, 0.0005, 0.0002])
twin_read_gap_pmf = twin_read_gap_pmf / twin_read_gap_pmf.sum()

encoder_port, fan_port = '/dev/ttyUSB1', '/dev/ttyUSB0'
# Keep the raw sample rate per load cell close to the original 5 per 100 ms.
times_per_sample = 3 #max(1, round(5 / pi_multiplier))
nmean_angle = 10
motor_resolution, delay_motor = 1600, 1000
motor_step = np.deg2rad(360. / motor_resolution)
angle_limit = np.deg2rad(15.)
hard_pitch_limit = np.deg2rad(17.)
max_pulses = 1
use_rate_aware_pi = True  # The PI target also stops at the pitch motor's top speed, and the integrator freezes there like at angle_limit.
pi_rate_scale = 1.  # Target slew limit as a fraction of the motor's top speed, max_pulses * motor_step / lqr_dt (22.5 deg/s).
settling_time = 4.

time = np.arange(0., duration, dt)
# Schedule from the episode start so a 33.3 ms period never drifts on the 5 ms grid.
pi_slots = np.arange(len(time)) * pi_multiplier // round(base_pi_dt / dt)
pi_ticks = np.flatnonzero(np.diff(pi_slots, prepend=-1))
pi_end_ticks = np.r_[pi_ticks[1:] - 1, len(time) - 1]
pi_intervals = np.r_[pi_dt, np.diff(pi_ticks) * dt]
reference = lift_reference(time, test_nb=1)
fan = np.rint(fan_disturbance(time, test_nb=1)).astype(int)
fan[fan == 30] = 35
validation_profile = fan_disturbance(time, test_nb=3)
validation_fan = np.rint(validation_profile).astype(int)


def random_fan_profile(generator):
    """Random step disturbance: integer duties in random_fan_range, random_fan_steps changes of at least
    random_fan_min_jump, at least random_fan_min_dwell apart and from both ends of the episode."""
    low, high = random_fan_range
    grid = np.arange(random_fan_min_dwell, duration - random_fan_min_dwell + 1e-9, random_fan_time_grid)
    n_steps = int(generator.integers(random_fan_steps[0], random_fan_steps[1] + 1))
    while True:  # Redraw the times until the steps are far enough apart.
        step_times = np.sort(generator.choice(grid, size=n_steps, replace=False))
        if n_steps < 2 or np.diff(step_times).min() >= random_fan_min_dwell - 1e-9:
            break
    duties_ = np.arange(low, high + 1)
    levels = [int(generator.choice(duties_))]
    for _ in range(n_steps):
        levels.append(int(generator.choice(duties_[np.abs(duties_ - levels[-1]) >= random_fan_min_jump])))
    profile = np.full(len(time), levels[0], dtype=int)
    for step_time, level in zip(step_times, levels[1:]):
        profile[time >= step_time - 1e-9] = level
    return profile


if random_fan:
    assert random_fan_range[1] - random_fan_range[0] >= random_fan_min_jump
    assert (random_fan_steps[1] - 1) * random_fan_min_dwell <= duration - 2 * random_fan_min_dwell
    # Separate seeded streams: the trial, confirmation and prediction disturbances do not depend on each other.
    trial_fans = [random_fan_profile(np.random.default_rng([run_seed, 13, t])) for t in range(n_trials)]
    confirmation_fans = [random_fan_profile(np.random.default_rng([run_seed, 15, r]))
                         for r in range(confirm_repeats)]
    prediction_fans = [random_fan_profile(np.random.default_rng([run_seed, 14, b])) for b in range(random_fan_bank)]
else:
    trial_fans, confirmation_fans, prediction_fans = [fan] * n_trials, [fan] * confirm_repeats, [fan]

# Fixed validation benchmark: the smooth profile, then random step gusts drawn with the random_fan rules.
validation_profiles = [validation_profile] + [random_fan_profile(np.random.default_rng([validation_gust_seed, v]))
                                              for v in range(validation_random_gusts)]


class RateAwareLiftPI(LiftPI):
    """LiftPI whose target is also limited in speed, as the pitch motor is (one pulse per LQR step at most).

    LiftPI freezes its integrator only when the target would pass the pitch angle limit. After a fast change of the
    nominal pitch the target runs ahead of the motor for a few tenths of a second and the integrator winds up
    meanwhile. Here the target follows the motor's top speed and that speed limit counts as saturation in the same
    conditional-integration test.
    """

    def __init__(self, kp_deg, ki_deg_per_s, rate_limit, angle=None):
        self.rate_limit = rate_limit
        super().__init__(kp_deg, ki_deg_per_s)
        self.previous = angle  # The first target starts from the motor angle: it cannot jump either.

    def reset(self):
        super().reset()
        self.previous = None

    def command(self, lift_g, reference_g, dt, angle_limit, nominal_pitch):
        error = (reference_g - lift_g) / 40.
        candidate = np.clip(self.integral + dt * error, -2., 2.)
        proportional = nominal_pitch + self.kp * error
        raw = proportional + self.ki * candidate
        low, high = -angle_limit, angle_limit
        if self.previous is not None:
            step = self.rate_limit * dt
            low, high = max(low, self.previous - step), min(high, self.previous + step)
        limited = np.clip(raw, low, high)
        if (raw - limited) * self.ki * (candidate - self.integral) <= 0.:
            self.integral = candidate
        self.previous = np.clip(proportional + self.ki * self.integral, low, high)
        return self.previous


pi_rate_limit = pi_rate_scale * max_pulses * motor_step / lqr_dt  # rad/s


def make_pi(gains, angle=None):
    """Lift PI of one policy. angle is the pitch the target starts from (the plain LiftPI ignores it)."""
    if use_rate_aware_pi:
        return RateAwareLiftPI(*gains, rate_limit=pi_rate_limit, angle=angle)
    return LiftPI(*gains)


# %% Bench calibration and mechanical model
data_dir = EXPERIMENT_DIR / 'CALIBRATION' / 'data'
weight_dir = data_dir / 'weight_output' / f'CALIBRATION_{cal_nb}' / basis_type
polar_dir = data_dir / 'polar' / f'polar_{polar_nb}'
zero_path = EXPERIMENT_DIR / 'TOOLBOX' / 'ZERO_ENCODER' / 'zeroEncoder.npy'
zero_pitch = float(np.load(zero_path).item())
ridge_model = joblib.load(weight_dir / 'ridge_model.joblib')
scaler = joblib.load(weight_dir / 'x_scaler.joblib')

duties = np.array([30, 35, 40, 45, 50])
ridge_dict = {'model': ridge_model, 'scaler': scaler, 'basis_type': basis_type}
pitch_list, _, force_polars, lift_no_flow, _ = loadPolarData(
    [0, *duties], 2, ridge_dict, removeOulier=True, folder_polar=str(polar_dir) + '/')
angles = np.deg2rad(pitch_list[0])
table = np.array([
    np.interp(angles, np.deg2rad(pitch), forces[0] - lift_no_flow(pitch))
    for pitch, forces in zip(pitch_list, force_polars)
])


def calibration_lift(angle, duty):
    return np.interp(duty, duties, [np.interp(angle, angles, row) for row in table])


trim = np.clip(np.interp(reference[0], [calibration_lift(a, fan[0]) for a in angles], angles),
               -angle_limit, angle_limit)
initial_state = np.array([trim, 0., trim])


@lru_cache(maxsize=256)
def trim_state(duty):
    """Twin initial state for an episode that starts at another duty than the nominal profile."""
    angle = np.clip(np.interp(reference[0], [calibration_lift(a, duty) for a in angles], angles),
                    -angle_limit, angle_limit)
    return np.array([angle, 0., angle])
A, B = wing_model(dt, motor_step)
Ad = np.linalg.matrix_power(A, lqr_steps)
Bd = np.linalg.matrix_power(A, lqr_steps - 1) @ B
slope = (calibration_lift(trim + 1e-4, fan[0]) - calibration_lift(trim - 1e-4, fan[0])) / 2e-4
Q = np.diag([10. * (slope / 40.)**2, 0.05 / np.deg2rad(50.)**2,
             0.05 / np.deg2rad(12.)**2])


def twin_lift(alpha, duty, coefficients):
    a0, a1, a2, a3 = coefficients
    return a0 + a1 * alpha + a2 * duty + a3 * duty * alpha


@lru_cache(maxsize=2048)
def lqr_gain(weight):
    R = np.array([[weight]])
    P = solve_discrete_are(Ad, Bd, Q, R)
    return np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad).ravel()


pi_columns = slice(2, 4) if use_affine_feedforward else slice(0, 2)


def policy_r(policies):
    if not optimize_r:
        return np.full(policies.shape[:-1], lqr_pulse_weight)
    return 10. ** policies[..., -1]  # Optional log10(R) is always last.


def controller_model(policy):
    """Return the inverse model and its pitch correction for one policy or a batch."""
    if use_affine_feedforward:
        return initial_tau, initial_coeffs, policy[..., 0], np.deg2rad(policy[..., 1])
    return policy[..., 2], policy[..., 3:7].T, 1., 0.


def nominal_pitch_command(lift_ref, estimated_fan, coefficients, kappa, zeta):
    if not ff_gust_preview:
        estimated_fan = np.full_like(np.asarray(estimated_fan, dtype=float), ff_nominal_duty)
    a0, a1, a2, a3 = coefficients
    inverse_pitch = (lift_ref - a0 - a2 * estimated_fan) / (a1 + a3 * estimated_fan)
    return np.clip(kappa * inverse_pitch + zeta, -angle_limit, angle_limit)


def filter_lift_for_pi(lift, previous, recent_lifts):
    if use_pi_average:
        recent_lifts.append(lift)
        return np.mean(recent_lifts, axis=0)
    if not use_lift_filter or previous is None:
        return lift
    return previous + lift_filter_alpha * (lift - previous)


def twin_fresh_slots(rng, n_slots):
    """Boolean mask of the PI slots that bring a fresh lift reading, or None when every slot does.

    On the rig a load-cell batch that is still running at the next slot delays the reading, so the gaps between
    fresh readings are 1 or 2 slots (mean 1.55). The first slot always reads. Slots without a fresh reading keep
    the previous reading and leave the PI filter untouched, and they are left out of the tracking cost.
    """
    if not use_twin_read_gaps:
        return None
    gaps = rng.choice(len(twin_read_gap_pmf), size=n_slots, p=twin_read_gap_pmf) + 1
    slots = np.r_[0, np.cumsum(gaps)]
    fresh = np.zeros(n_slots, dtype=bool)
    fresh[slots[slots < n_slots]] = True
    return fresh


def delayed_fan_command(commands, delay=None):
    """Delay each model input on the dt grid, holding its initial duty before t=0. delay defaults to fan_delay_s."""
    if not use_fan_delay:
        return commands
    ticks = np.arange(np.shape(commands)[-1]) - round((fan_delay_s if delay is None else delay) / dt)
    return np.take(commands, np.maximum(ticks, 0), axis=-1)


def twin_episode(policies, response_tau, coefficients, fan_command, *, noise_seed=0, return_fresh=False,
                 response_delay=None):
    """response_tau, response_delay and coefficients describe the simulated airflow and lift (response_delay defaults
    to twin_delay). The controller's own fan estimate keeps controller_delay."""
    policies = np.atleast_2d(policies)
    count = len(policies)
    start = initial_state if fan_command[0] == fan[0] else trim_state(float(fan_command[0]))
    state = np.tile(start, (count, 1))
    actual_fan = float(fan_command[0])
    estimated_fan = np.full(count, actual_fan)
    fan_step = dt / response_tau
    fan_tau, inverse_coeffs, kappa, zeta = controller_model(policies)
    estimate_step = dt / fan_tau
    controllers = [make_pi(gains, start[0]) for gains in policies[:, pi_columns]]
    pi_lift = None
    recent_lifts = deque(maxlen=pi_multiplier)
    targets = state[:, 0].copy()
    history = np.zeros((count, len(fan_command), 9))
    rng = np.random.default_rng(noise_seed)
    if use_twin_noise:
        noise = rng.normal(mu, measurement_std, len(fan_command))
    fresh_slot = twin_fresh_slots(rng, len(pi_ticks))  # Drawn after the noise, which therefore does not change.
    zero = np.zeros(count)
    gains = np.array([lqr_gain(weight) for weight in policy_r(policies)])
    estimate_commands = delayed_fan_command(fan_command, controller_delay)
    plant_commands = delayed_fan_command(fan_command, twin_delay if response_delay is None else response_delay)
    for k, command in enumerate(plant_commands):
        if k == 0 or pi_slots[k] != pi_slots[k - 1]:
            # Like the rig, hold the last lift sample between PI updates and skip slots without a fresh reading.
            if fresh_slot is None or fresh_slot[pi_slots[k]]:
                lift = twin_lift(state[:, 0], actual_fan, coefficients)
                if use_twin_noise:
                    lift += noise[k]  # One shared sample, held until the next fresh reading.
                pi_lift = filter_lift_for_pi(lift, pi_lift, recent_lifts)
            pi_interval = pi_intervals[pi_slots[k]]
            nominal_pitch = zero
            if feedforward:
                nominal_pitch = nominal_pitch_command(
                    reference[k], estimated_fan, inverse_coeffs, kappa, zeta)
            targets = np.array([controller.command(pi_lift[j], reference[k],
                pi_interval, angle_limit, nominal_pitch[j]) for j, controller in enumerate(controllers)])

        pulses = zero
        if k % lqr_steps == 0:
            raw = -np.sum((state - np.column_stack([targets, zero, targets])) * gains, axis=1)
            lo = np.maximum(-max_pulses, np.ceil((-angle_limit - state[:, 2]) / motor_step - 1e-10))
            hi = np.minimum(max_pulses, np.floor((angle_limit - state[:, 2]) / motor_step + 1e-10))
            pulses = np.clip(np.clip(np.rint(raw), lo, hi), -max_pulses, max_pulses)
            pulses = np.where((np.abs(state[:, 0]) >= angle_limit) & (pulses * state[:, 0] > 0.), 0., pulses)
        history[:, k] = np.column_stack([lift, state, targets, pulses,
                                        np.full(count, actual_fan), estimated_fan, pi_lift])
        state = state @ A.T + pulses[:, None] * B.ravel()
        actual_fan += fan_step * (command - actual_fan)
        estimated_fan += estimate_step * (estimate_commands[k] - estimated_fan)
    return (history, fresh_slot) if return_fresh else history


# %% Real plant
def read_one(cell):
    return cell.get_raw_data(times=times_per_sample)


def read_lift(readings, wing_angle):
    samples = np.column_stack(readings)
    recent = np.asarray(load_history) if load_history else samples
    median = np.median(recent, axis=0)
    lower = np.minimum(median * outlier_threshold, median / outlier_threshold)
    upper = np.maximum(median * outlier_threshold, median / outlier_threshold)

    # The fourth channel changes sign. Use its separate positive and negative scales.
    signed = recent[:, 3]
    positive = signed[signed > 0.]
    negative = -signed[signed < 0.]
    typical = max(np.median(positive) if positive.size else 0.,
                  np.median(negative) if negative.size else 0., np.finfo(float).eps)
    half_width = typical * outlier_threshold[3] / 2.
    lower[3], upper[3] = -half_width, half_width
    valid = (samples >= lower) & (samples <= upper)
    for channel in range(samples.shape[1]):
        channel_valid = valid[:, channel]
        replacement = (np.median(samples[channel_valid, channel]) if channel_valid.any()
                       else median[channel])
        samples[~channel_valid, channel] = replacement
    load_history.extend(samples)

    forces = rawToForce(samples.T, ridge_model, basis_type=basis_type, scaler=scaler)
    lift_samples = forces[0] - lift_no_flow(np.rad2deg(wing_angle))
    return float(np.median(lift_samples))


# Allow transient lift up to twice the largest absolute lift in the calibration polars.
lift_limit_gpt = 2. * np.max(np.abs(table))  # gf, verify this margin on the bench


def read_lift_gpt(readings, wing_angle):
    """Return calibrated lift in gf, or None if the batch has no reliable majority."""
    if basis_type == 'lc_reduced':
        readings = readings[:4]  # Only these cells enter the calibration.
    if any(np.size(cell) != times_per_sample for cell in readings):
        return None
    samples = np.column_stack(readings).astype(float, copy=False)
    required = times_per_sample // 2 + 1
    samples = samples[np.isfinite(samples).all(axis=1)]
    if len(samples) < required:
        return None

    # Per-cell Hampel filter within this batch, independent of offset and sign.
    center = np.median(samples, axis=0)
    deviation = np.abs(samples - center)
    sigma = 1.4826 * np.median(deviation, axis=0)
    # A zero MAD means a majority agree exactly. Keep that common value.
    valid = deviation <= 3.5 * sigma
    if np.any(valid.sum(axis=0) < required):
        return None
    clean = np.where(valid, samples, center)

    forces = rawToForce(clean.T, ridge_model, basis_type=basis_type, scaler=scaler)
    lift_samples = forces[0] - lift_no_flow(np.rad2deg(wing_angle))
    # A faulty majority can fool the median even when the batch is tightly clustered.
    plausible = np.isfinite(lift_samples) & (np.abs(lift_samples) <= lift_limit_gpt)
    if plausible.sum() < required:
        return None
    return float(np.median(lift_samples[plausible]))


def read_pitch():
    pitch = np.deg2rad(get_positionDegree(ser_encoder) - zero_pitch)
    if abs(pitch) > hard_pitch_limit:
        stop_fan(ser_fan)
        raise RuntimeError(f'Pitch safety limit reached: {np.rad2deg(pitch):.2f} deg')
    return pitch


last_pi_integral = None


def plant_episode(policy, fan_command, *, smooth_fan=False):
    global last_pi_integral
    gain = lqr_gain(float(policy_r(policy)))
    setDelayMotor_arduino(ser_encoder, 10000)
    gotoPitchAngle_arduino(ser_encoder, zero_pitch)
    setDelayMotor_arduino(ser_encoder, delay_motor)
    duty = int(np.rint(fan_command[0]))
    set_allfans(ser_fan, duty, sleepTime=0.)
    clock.sleep(settling_time)

    pitch = np.mean([read_pitch() for _ in range(nmean_angle)])
    state = np.array([pitch, 0., pitch])
    for _ in range(3):
        lift = read_lift_gpt(list(lc_pool.map(read_one, hx_list)), pitch)
        if lift is not None:
            break
    else:
        stop_fan(ser_fan)
        raise RuntimeError('No valid initial lift after three batches')
    pi_lift = lift
    recent_lifts = deque([lift], maxlen=pi_multiplier)
    target = pitch
    controller = make_pi(policy[pi_columns], pitch)
    estimated_fan = float(duty)
    model_duty = duty
    pending_duties = deque()
    fan_tau, inverse_coeffs, kappa, zeta = controller_model(policy)
    # Keep the replay grid even when the Arduino takes longer than one tick.
    history = np.empty((len(time), 9))
    pi_integral = np.zeros(len(time))  # Integrator state of the PI at each tick.
    sample_times = np.full(len(time), np.nan)
    lift_ticks = np.empty(len(time), dtype=int)
    history[0] = [lift, *state, target, 0, duty, estimated_fan, pi_lift]
    sample_times[0] = 0.
    lift_ticks[0] = lift_tick = 0
    previous_k = -1
    lqr_starts = []
    last_pi = 0.
    pending_reads = []
    overruns = late_lift_reads = rejected_lift_reads = 0
    t0 = clock.perf_counter()
    deadline = t0 + duration
    while (tick_start := clock.perf_counter()) < deadline:
        pitch = read_pitch()
        elapsed = clock.perf_counter() - t0
        if elapsed >= duration:
            break
        k = time.searchsorted(elapsed, side='right') - 1
        if k == previous_k:
            # Encoder jitter can put two reads in the same slot.
            clock.sleep(max(0., (k + 1) * dt - elapsed))
            continue
        if previous_k >= 0:
            interval = elapsed - sample_times[previous_k]
            pitch_rate = (pitch - state[0]) / interval
            state[1] += 0.3 * (pitch_rate - state[1])
            # Split the actual elapsed interval if a delayed step falls inside it.
            start = sample_times[previous_k]
            while pending_duties and pending_duties[0][0] <= elapsed:
                change_time, next_duty = pending_duties.popleft()
                estimated_fan += (change_time - start) / fan_tau * (model_duty - estimated_fan)
                start, model_duty = change_time, next_duty
            estimated_fan += (elapsed - start) / fan_tau * (model_duty - estimated_fan)
        state[0] = pitch
        sample_times[k] = elapsed

        # Interpolate the smooth profile before rounding. Keep duty steps exact.
        command = (int(np.rint(np.interp(elapsed, time, fan_command))) if smooth_fan
                   else int(fan_command[k]))
        if previous_k < 0 or pi_slots[k] != pi_slots[previous_k]:
            if pending_reads:
                if all(read.done() for read in pending_reads):
                    new_lift = read_lift_gpt([read.result() for read in pending_reads], pitch)
                    if new_lift is not None:
                        lift = new_lift
                        pi_lift = filter_lift_for_pi(lift, pi_lift, recent_lifts)
                        lift_tick = k
                    else:
                        # Keep the previous reading and its tick so assimilation skips this batch.
                        rejected_lift_reads += 1
                    pending_reads = []
                else:
                    late_lift_reads += 1
            if not pending_reads and pi_slots[k] < pi_slots[-1]:
                # Start the next batch while the fast LQR loop keeps running.
                pending_reads = [lc_pool.submit(read_one, cell) for cell in hx_list]
            lift_ref = np.interp(elapsed, time, reference)
            nominal_pitch = 0.
            if feedforward:
                nominal_pitch = nominal_pitch_command(
                    lift_ref, estimated_fan, inverse_coeffs, kappa, zeta)
            pi_interval = pi_dt if previous_k < 0 else elapsed - last_pi
            target = controller.command(pi_lift, lift_ref, pi_interval, angle_limit, nominal_pitch)
            last_pi = elapsed
        lift_ticks[k] = lift_tick

        pulse = 0
        if k // lqr_steps > previous_k // lqr_steps:
            # Include the encoder read and PI work for this LQR cycle, even with no pulse.
            lqr_starts.append(tick_start - t0)
            requested = pulse_command(state, target, gain, motor_step, angle_limit, max_pulses)
            pulse = int(np.sign(requested))

        if command != duty:
            duty = int(command)
            set_allfans(ser_fan, duty, sleepTime=0.)
            # Only the estimator waits. The physical fans receive the command immediately.
            if use_fan_delay:
                pending_duties.append((elapsed + controller_delay, duty))
            else:
                model_duty = duty
        history[k] = [lift, *state, target, pulse, duty, estimated_fan, pi_lift]
        pi_integral[k] = controller.integral
        if pulse:
            # The hardware direction is opposite to the model pulse sign.
            moveOneStepWait_arduino(ser_encoder, -pulse)
            state[2] += motor_step * pulse
        previous_k = k

        remaining = min(tick_start + dt, deadline) - clock.perf_counter()
        if remaining > 0.:
            clock.sleep(remaining)
        else:
            overruns += 1

    read_pitch()
    stop_smoothfan(ser_fan, duty)
    stop_fan(ser_fan)
    for read in pending_reads:
        read.result()
    if overruns:
        print(f'{overruns} control intervals exceeded {dt:.3f} s', flush=True)
    if late_lift_reads:
        print(f'{late_lift_reads} PI updates reused the previous lift sample', flush=True)
    if rejected_lift_reads:
        print(f'{rejected_lift_reads} lift batches rejected by the filter', flush=True)
    # Hold the last reading across missed slots, including its original timestamp.
    # A pulse changes the motor position once and must never be repeated in replay.
    missed = np.isnan(sample_times)
    source = np.maximum.accumulate(np.where(missed, 0, np.arange(len(time))))
    history[missed] = history[source[missed]]
    history[missed, 3] += motor_step * history[missed, 5]
    history[missed, 5] = 0.
    pi_integral[missed] = pi_integral[source[missed]]
    last_pi_integral = pi_integral  # The episode's integrator trace, picked up by the callers that save it.
    mean_dt_lqr = np.mean(np.diff(lqr_starts)) if len(lqr_starts) > 1 else np.nan
    return history, sample_times[source], lift_ticks[source], mean_dt_lqr


def replay_angles(recorded_pulses, start_state):
    """Free mechanical replay from the known initial state and recorded pulses."""
    state = start_state.copy()
    free_angles = np.zeros(len(recorded_pulses))
    for k in range(len(recorded_pulses)):
        free_angles[k] = state[0]
        state = A @ state + B.ravel() * recorded_pulses[k]
    return free_angles


def polar_matrix(alpha, duty):
    return np.column_stack([np.ones(alpha.size), alpha, duty, duty * alpha])


def replay_matrix(tau, fan_command, free_angles, lift_ticks, delay=None):
    """Polar features using predicted airflow, never the plant's hidden fan state."""
    b = dt / tau
    # A missed slot can delay a step. Replay the duty actually sent in each trial.
    fan_command = delayed_fan_command(fan_command, delay)
    initial_duty = fan_command[:, :1]
    airflow = initial_duty + lfilter([0., b], [1., -(1. - b)], fan_command - initial_duty, axis=1)
    # Keep the initial reading and each new lift sample once, even if its value repeats.
    fresh = lift_ticks == np.arange(fan_command.shape[1])
    alpha = np.asarray(free_angles)[fresh]
    duty = airflow[fresh]
    return polar_matrix(alpha, duty), fresh


def assimilation_terms(prediction, measured_lift, return_scale, fresh):
    measured = measured_lift[fresh]
    lift_mse = float(np.mean((prediction - measured)**2))
    if not assimilation_return_weight:
        return lift_mse, 0.
    # Recorded pitch commands and pulses are shared, so their costs cancel.
    episode, tick = np.nonzero(fresh)
    gap = (prediction - reference[tick])**2 - (measured - reference[tick])**2
    cost_gap = np.bincount(episode, weights=gap) / fresh.sum(axis=1)
    return lift_mse, float(np.mean((cost_gap / return_scale)**2))


def refine_polar(design, coefficients, measured_lift, return_scale, fresh, ridge_alpha):
    """Minimize lift error, ridge regularization and the per-episode return error."""
    counts = fresh.sum(axis=1)
    basis = np.zeros((*measured_lift.shape, design.shape[1]))
    basis[fresh] = design
    mean_basis_t = basis.swapaxes(1, 2) / counts[:, None, None]
    gram = mean_basis_t @ basis
    initial_error = basis @ coefficients - reference
    cost_gap = np.mean(initial_error**2 - (measured_lift - reference)**2, axis=1, where=fresh)
    cost_slope = (mean_basis_t @ initial_error[..., None])[..., 0]

    # Around the ridge optimum, the lift-plus-ridge loss grows quadratically.
    lift_curvature = np.average(gram, axis=0, weights=counts)
    lift_curvature[1:, 1:] += np.eye(3) * ridge_alpha / counts.sum()
    weight = assimilation_return_weight / return_scale**2

    def objective(change):
        lift_gradient = lift_curvature @ change
        gram_change = gram @ change
        gap = cost_gap + (gram_change + 2. * cost_slope) @ change
        loss = change @ lift_gradient + weight * np.mean(gap**2)
        gradient = 2. * lift_gradient + 4. * weight * (gap @ (gram_change + cost_slope)) / len(gap)
        return loss, gradient

    result = minimize(objective, np.zeros_like(coefficients), method='BFGS', jac=True)
    return coefficients + result.x


def fit_polar_ridge(matrix, measured_lift, fresh=None, return_scale=None):
    """Use the same feature scaling and Ridge penalty for calibration and replay."""
    features = matrix[:, 1:]
    ranges = np.ptp(features, axis=0)
    if polar_scaling == 'minmax':
        offset, scale = features.min(axis=0), ranges
    elif polar_scaling == 'mean':
        offset, scale = features.mean(axis=0), features.std(axis=0)
    else:
        offset, scale = np.zeros(3), np.ones(3)
    scale = np.where(ranges == 0., 1., scale)

    scaled_features = (features - offset) / scale
    ridge = Ridge(alpha=polar_ridge_alpha)
    ridge.fit(scaled_features, measured_lift if fresh is None else measured_lift[fresh])
    scaled_coefficients = np.r_[ridge.intercept_, ridge.coef_]
    if fresh is not None and assimilation_return_weight:
        design = np.column_stack([matrix[:, 0], scaled_features])
        scaled_coefficients = refine_polar(design, scaled_coefficients, measured_lift,
                                           return_scale, fresh, ridge.alpha)
    # Undo feature scaling so the twin can use alpha and duty directly.
    slopes = scaled_coefficients[1:] / scale
    return np.r_[scaled_coefficients[0] - offset @ slopes, slopes]


def fit_polar(tau, free_angles, lift_ticks, records, return_scale, tau_fresh=None, delay=None):
    measured_lift = records[..., 0]
    matrix, fresh = replay_matrix(tau, records[..., 6], free_angles, lift_ticks, delay)
    coefficients = fit_polar_ridge(matrix, measured_lift, fresh, return_scale)
    prediction = matrix @ coefficients
    if tau_fresh is not None:
        # Restrict only the tau objective. Ridge above uses every fresh measurement.
        prediction = prediction[tau_fresh[fresh]]
        keep = tau_fresh.any(axis=1)
        measured_lift, fresh = measured_lift[keep], tau_fresh[keep]
    lift_mse, return_mse = assimilation_terms(prediction, measured_lift, return_scale, fresh)
    return coefficients, lift_mse + assimilation_return_weight * return_mse


def replay_losses(tau, coefficients, free_angles, lift_ticks, records, return_scale, delay=None):
    matrix, fresh = replay_matrix(tau, records[..., 6], free_angles, lift_ticks, delay)
    return assimilation_terms(matrix @ coefficients, records[..., 0], return_scale, fresh)


def fit_airflow(free_angles, lift_ticks, records, return_scale, tau_fresh, delay):
    """Fit tau for a fixed delay, or the delay and tau together when fit_fan_delay is on.

    The delay only moves on the dt grid, so it is searched on a grid: first every 5 fan_delay_step, then every
    fan_delay_step around the best coarse value. Each delay gets its own bounded fit of tau.
    """
    def best_tau(delay_):
        result = minimize_scalar(
            lambda tau: fit_polar(tau, free_angles, lift_ticks, records, return_scale, tau_fresh, delay_)[1],
            bounds=tau_bounds, method='bounded')
        return float(result.fun), float(result.x)

    if not (use_fan_delay and fit_fan_delay):
        return delay, best_tau(delay)[1]
    on_grid = lambda values: np.unique(np.round(np.asarray(values) / dt) * dt)
    low, high = fan_delay_bounds
    tried = {}
    for values in (np.arange(low, high + 1e-9, 5 * fan_delay_step), None):
        if values is None:  # Refine around the best coarse delay.
            center = min(tried, key=lambda key: tried[key][0])
            values = np.arange(max(low, center - 5 * fan_delay_step), min(high, center + 5 * fan_delay_step) + 1e-9,
                               fan_delay_step)
        for value in on_grid(values):
            if value not in tried:
                tried[value] = best_tau(value)
    best_delay = min(tried, key=lambda key: tried[key][0])
    return float(best_delay), tried[best_delay][1]


def lift_mse(history, lift_ticks=None, sample_times=None, *, lift_col=0, twin_fresh=None):
    if lift_ticks is None:
        # The twin generates a new reading at the PI updates flagged in twin_fresh (all of them when None).
        error = history[..., pi_ticks, lift_col] - reference[pi_ticks]
        if twin_fresh is None:
            return np.mean(error**2, axis=-1)
        return np.mean(error**2, axis=-1, where=twin_fresh)
    # On the bench, count the initial reading and each accepted batch once.
    fresh = np.asarray(lift_ticks) == np.arange(len(reference))
    lift_ref = reference if sample_times is None else np.interp(sample_times, time, reference)
    return np.mean((history[..., lift_col] - lift_ref)**2, axis=-1, where=fresh)


def tracking_mse(history, lift_ticks=None, sample_times=None, twin_fresh=None):
    """Mean squared lift error. With use_binned_cost the error is averaged in cost_bin windows first."""
    if not use_binned_cost:
        return lift_mse(history, lift_ticks, sample_times, lift_col=8 if use_filtered_lift_cost else 0,
                        twin_fresh=twin_fresh)
    if lift_ticks is None:
        # Twin: the same PI reading times for every policy.
        t = time[pi_ticks]
        error = history[..., pi_ticks, 0] - reference[pi_ticks]
        start = np.flatnonzero(np.diff(np.floor(t / cost_bin).astype(int), prepend=-1))
        if twin_fresh is None:
            means = np.add.reduceat(error, start, axis=-1) / np.diff(np.r_[start, len(t)])
            return np.mean(means**2, axis=-1)
        # Only fresh readings enter each window, and a window without one is skipped, as on the bench.
        weight = np.asarray(twin_fresh, dtype=float)
        counts = np.add.reduceat(weight, start)
        used = counts > 0
        sums = np.add.reduceat(error * weight, start, axis=-1)
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=used)
        return np.mean(means**2, axis=-1, where=used)

    def one(h, ticks, times):
        # Bench: only fresh readings, at the times they were actually taken.
        fresh = np.asarray(ticks) == np.arange(len(reference))
        t = times[fresh]
        error = h[fresh, 0] - np.interp(t, time, reference)
        bins = np.floor(t / cost_bin).astype(int)
        total, count = np.bincount(bins, weights=error), np.bincount(bins)
        used = count > 0
        return np.mean((total[used] / count[used])**2)

    if history.ndim == 2:
        return one(history, lift_ticks, sample_times)
    return np.array([one(h, k, t) for h, k, t in zip(history, lift_ticks, sample_times)])


def score(history, lift_ticks=None, sample_times=None, twin_fresh=None):
    # The bench may apply a PI target a few milliseconds into its period.
    target_ticks = pi_ticks if lift_ticks is None else pi_end_ticks
    angle_changes = np.diff(np.rad2deg(history[..., target_ticks, 4]), axis=-1)
    pulse_changes = np.diff(history[..., ::lqr_steps, 5], axis=-1)
    pulse_count = np.sum(np.abs(history[..., 5]), axis=-1)
    return (tracking_mse(history, lift_ticks, sample_times, twin_fresh)
            + np.mean(alpha_cost * angle_changes**2, axis=-1)
            + np.mean(pulse_switch_weight * pulse_changes**2, axis=-1)
            + pulse_weight * pulse_count)


def pooled_tracking_mse(histories, lift_ticks, sample_times):
    """Binned tracking error of the bench episodes of one policy, with all their fresh readings averaged per cost_bin window."""
    errors, bins = [], []
    for history, ticks, times in zip(histories, lift_ticks, sample_times):
        fresh = np.asarray(ticks) == np.arange(len(reference))
        t = np.asarray(times)[fresh]
        errors.append(history[fresh, 0] - np.interp(t, time, reference))
        bins.append(np.floor(t / cost_bin).astype(int))
    errors, bins = np.concatenate(errors), np.concatenate(bins)
    total, count = np.bincount(bins, weights=errors), np.bincount(bins)
    used = count > 0
    return np.mean((total[used] / count[used])**2)


def trial_cost(histories, lift_ticks, sample_times):
    """Cost of one policy from its bench episodes.

    The actuation terms are the mean over the episodes. The tracking term is computed on the lift readings of all the
    episodes averaged per window (pool_trial_lift), or is the mean of the per-episode tracking terms.
    """
    cost = float(np.mean([score(h, k, t) for h, k, t in zip(histories, lift_ticks, sample_times)]))
    if pool_trial_lift and use_binned_cost:
        cost += float(pooled_tracking_mse(histories, lift_ticks, sample_times)
                      - np.mean([tracking_mse(h, k, t) for h, k, t in zip(histories, lift_ticks, sample_times)]))
    return cost


def gain_penalty(policies):
    gains = np.asarray(policies)[..., pi_columns]
    proximity = np.maximum(1. - gains / gain_edge_widths, 0.)
    if not use_integral:
        proximity[..., 1] = 0.  # A fixed Ki is not a choice of the search.
    return gain_edge_weight * np.sum(proximity**2, axis=-1)


# %% Initial aerodynamic coefficients for the twin and controller inverse
if use_calibration_coeffs:
    # Each duty has its own measured pitch angles. Use them before interpolation.
    alpha_cal = np.deg2rad(np.concatenate(pitch_list))
    duty_cal = np.repeat(duties, [len(pitch) for pitch in pitch_list])
    lift_cal = np.concatenate([forces[0] - lift_no_flow(pitch)
                               for pitch, forces in zip(pitch_list, force_polars)])
    initial_coeffs = fit_polar_ridge(polar_matrix(alpha_cal, duty_cal), lift_cal)
    print('Calibration polar [a0,a1,a2,a3]:', np.round(initial_coeffs, 4), flush=True)
else:
    initial_coeffs = default_coeffs.copy()
twin_coeffs = initial_coeffs.copy()


# %% Continuous candidates and twin predictions
search_bounds = gain_bounds
control_names = ['Kp', 'Ki']
if use_affine_feedforward:
    search_bounds = np.vstack([kappa_bounds, zeta_bounds_deg, gain_bounds])
    control_names = ['kappa', 'zeta_deg'] + control_names
if optimize_r:
    search_bounds = np.vstack([search_bounds, np.log10(r_bounds)])
    control_names.append('log10_R')
lower, upper = search_bounds.T
control_span = upper - lower
n_controls = len(search_bounds)
if use_affine_feedforward:
    # The fixed inverse needs no extra columns in the GP input.
    control_columns = list(range(n_controls))
    policy_offset, policy_scale = lower, control_span
else:
    control_columns = [0, 1, 7] if optimize_r else [0, 1]
    policy_offset = np.r_[lower[:2], initial_tau, initial_coeffs, lower[2:]]
    policy_scale = np.r_[control_span[:2], tau_bounds[1] - tau_bounds[0],
                         coefficient_scales, control_span[2:]]


ki_column = pi_columns.start + 1  # Column of Ki in both the control and the policy vectors.
if not use_integral:
    print(f'Integral action removed: Ki = {fixed_ki:g} in every policy, the search optimises '
          f'{", ".join(name for j, name in enumerate(control_names) if j != ki_column)} only.', flush=True)


def fix_integral(controls):
    """Hold Ki at fixed_ki when the integral action is removed. Returns a copy."""
    controls = np.array(controls, dtype=float)
    if not use_integral:
        controls[..., ki_column] = fixed_ki
    return controls


def pack_policies(controls, controller_tau, controller_coeffs):
    """Include the controller model in the archive only for the original law."""
    controls = np.atleast_2d(controls)
    if use_affine_feedforward:
        return controls
    return np.column_stack([controls[:, :2], np.full(len(controls), controller_tau),
                            np.tile(controller_coeffs, (len(controls), 1)), controls[:, 2:]])


def new_candidates(lo, hi, generator):
    points = generator.uniform(lo, hi, size=(n_candidates, n_controls))
    kp_lo, ki_lo = lo[pi_columns]
    kp_hi, ki_hi = hi[pi_columns]
    points[:4, pi_columns] = [(kp_lo, ki_lo), (kp_lo, ki_hi),
                              (kp_hi, ki_lo), (kp_hi, ki_hi)]
    # Sample both boundaries of each control, including kappa, zeta and optional R.
    for j in range(n_controls):
        start = 4 + 8 * j
        points[start:start + 4, j] = lo[j]
        points[start + 4:start + 8, j] = hi[j]
    return fix_integral(points)


def twin_trial_costs(policies, profile, noise_seed):
    """Score one simulated trial per policy, pooling fresh lift errors as in trial_cost."""
    episodes = n_per_trial if pool_trial_lift and use_binned_cost else 1
    errors, bins, actuation = [], [], []
    for episode in range(episodes):
        # Independent episodes on the same fan profile, with shared noise across policies.
        seed = noise_seed if episode == 0 else [*noise_seed, 0, episode]
        history, fresh = twin_episode(policies, twin_tau, twin_coeffs, profile,
                                      noise_seed=seed, return_fresh=True)
        cost = score(history, twin_fresh=fresh)
        if episodes == 1:
            return cost

        actuation.append(cost - tracking_mse(history, twin_fresh=fresh))
        ticks = pi_ticks if fresh is None else pi_ticks[fresh]
        errors.append(history[:, ticks, 0] - reference[ticks])
        bins.append(np.floor(time[ticks] / cost_bin).astype(int))

    # Count each fresh reading once, even when episodes have different numbers of readings.
    bins = np.concatenate(bins)
    counts = np.bincount(bins)
    used = counts > 0
    totals = np.array([np.bincount(bins, weights=e) for e in np.concatenate(errors, axis=1)])
    tracking = np.mean((totals[:, used] / counts[used])**2, axis=1)
    return tracking + np.mean(actuation, axis=0)


def twin_costs(policies, fan_profiles=None):
    """Twin cost of each policy. By default the mean over prediction_fans (the nominal profile unless random_fan)."""
    if gp_only:
        return np.zeros(len(policies))
    profiles = prediction_fans if fan_profiles is None else fan_profiles
    if len(profiles) > 1:
        # Split the Monte Carlo trials over profiles. Never pool lift across different disturbances.
        repeats = max(1, -(-N_MC // len(profiles))) if use_twin_noise else 1
        costs = []
        for b, profile in enumerate(profiles):
            for repeat in range(repeats):
                costs.append(twin_trial_costs(policies, profile, [run_seed, 4, repeat, b]))
        return np.mean(costs, axis=0)
    fan = profiles[0]
    if not use_twin_noise:
        return twin_trial_costs(policies, fan, [0])
    # Reuse the same traces and reading slots for every policy, including after twin updates.
    costs = []
    for repeat in range(N_MC):
        costs.append(twin_trial_costs(policies, fan, [run_seed, 4, repeat]))
    return np.mean(costs, axis=0)


def own_twin_scores(policies, trials):
    """Twin cost of each tested policy under the disturbance its own trial ran with (the GP training input)."""
    if not random_fan:
        return twin_costs(policies)
    return np.array([twin_costs([policy], [trial_fans[t]])[0] for policy, t in zip(policies, trials)])


def learn_ard(controller_tau, controller_coeffs):
    # Reuse the same full-domain design at each refit.
    controls = new_candidates(lower, upper, np.random.default_rng(8))
    policies = pack_policies(controls, controller_tau, controller_coeffs)
    virtual_scores = twin_costs(policies)
    unit_controls = (controls - lower) / control_span
    gp = GaussianProcessRegressor(
        kernel=Matern(np.full(n_controls, initial_length_scale), length_scale_bounds=ard_length_bounds, nu=2.5),
        alpha=alpha_gp, normalize_y=True)
    gp.fit(unit_controls, virtual_scores)
    center = unit_controls[np.argmin(virtual_scores + gain_penalty(policies))]
    return center, gp.kernel_.length_scale


def ard_region(center, length_scales, expansion, incumbent):
    base_width = np.minimum(ard_width_multiplier * length_scales, ard_max_half_width)
    width = np.minimum(expansion * base_width, 1.)
    lower_face, upper_face = center - width, center + width
    near_lower = (lower_face > 0.) & (incumbent <= lower_face + ard_face_margin * width)
    near_upper = (upper_face < 1.) & (incumbent >= upper_face - ard_face_margin * width)
    expansion = np.where(near_lower | near_upper, 2. * expansion, expansion)
    width = np.minimum(expansion * base_width, 1.)
    lo = lower + np.maximum(center - width, 0.) * control_span
    hi = lower + np.minimum(center + width, 1.) * control_span
    return lo, hi, expansion


def trial_noise_variance(histories, lift_ticks, sample_times):
    """Variance of the trial cost of one policy, from its repeated episodes (jackknife). NaN with one episode."""
    n = len(histories)
    if n < 2:
        return np.nan
    left_out = np.array([trial_cost([h for j, h in enumerate(histories) if j != i],
                                    [k for j, k in enumerate(lift_ticks) if j != i],
                                    [t for j, t in enumerate(sample_times) if j != i]) for i in range(n)])
    return float((n - 1) / n * np.sum((left_out - left_out.mean())**2))


def current_noise_floor():
    """GP noise floor in cost units, or None when it is off or no trial has repetitions yet."""
    values = np.asarray(trial_noise_vars, dtype=float)
    if not gp_noise_floor or not np.isfinite(values).any():
        return None
    return gp_noise_floor_factor * float(np.nanmean(values))


def fit_surrogate(policies, measured_scores, training_twin_scores, ard_lengths):
    training_inputs = (policies - policy_offset) / policy_scale
    # Each jackknife variance already describes the pooled trial cost.
    variances = trial_noise_vars if gp_heteroscedastic else None
    if gp_only:
        # A zero twin column leaves only the constant mean in the shared GP fitter.
        predict_components, hyperparameters = fit_calibrated_gp(
            training_inputs[:, control_columns], measured_scores, np.zeros(len(policies)),
            ard_lengths, alpha_gp, gp_likelihood_steps,
            noise_floor=current_noise_floor(), length_bounds=gp_length_bounds, noise_variances=variances)

        def predict(points, _virtual_scores):
            inputs = (points - policy_offset) / policy_scale
            mean, correction, std = predict_components(inputs[:, control_columns], np.zeros(len(points)))
            return mean + correction, std

        return predict, hyperparameters

    if not use_gp_correction:
        if not use_affine_calibration:
            def predict(_points, virtual_scores):
                return np.asarray(virtual_scores), np.zeros(len(virtual_scores))

            return predict, np.full(3, np.nan)

        trend = np.column_stack([np.ones(len(policies)), training_twin_scores])
        beta = np.linalg.lstsq(trend, measured_scores, rcond=None)[0]

        def predict(_points, virtual_scores):
            return beta[0] + beta[1] * np.asarray(virtual_scores), np.zeros(len(virtual_scores))

        return predict, np.full(3, np.nan)

    length_scales = np.full(len(policy_scale), initial_length_scale)
    length_scales[control_columns] = ard_lengths
    predict_components, hyperparameters = fit_calibrated_gp(
        training_inputs, measured_scores, training_twin_scores,
        length_scales, alpha_gp, gp_likelihood_steps,
        use_affine_calibration=use_affine_calibration,
        noise_floor=current_noise_floor(), length_bounds=gp_length_bounds, noise_variances=variances)

    def predict(points, virtual_scores):
        inputs = (points - policy_offset) / policy_scale
        twin_trend, correction, std = predict_components(inputs, virtual_scores)
        return twin_trend + correction, std

    return predict, hyperparameters


# %% Baseline and random initial policies
baseline_controls = baseline_gains
if use_affine_feedforward:
    baseline_controls = np.r_[baseline_kappa, baseline_zeta_deg, baseline_controls]
if optimize_r:
    baseline_controls = np.r_[baseline_controls, np.log10(np.clip(lqr_pulse_weight, *r_bounds))]
initial_unit = qmc.LatinHypercube(d=n_controls, seed=7 + run_seed).random(n_initial - 1)
initial_controls = fix_integral(np.vstack([baseline_controls, lower + initial_unit * control_span]))

# %% Hardware setup and plant trials
ser_encoder = serial.Serial(encoder_port, 115200, timeout=1)
ser_fan = serial.Serial(fan_port, 115200, timeout=1)
hx_list = setup_and_reset_balance(channel='A', gain=128)
lc_pool = ThreadPoolExecutor(max_workers=len(hx_list))
load_history = deque(maxlen=10)
outlier_threshold = np.full(len(hx_list), 1.8)
outlier_threshold[3] = 50.
get_positionDegree(ser_encoder)
get_positionDegree(ser_encoder)
setToleranceMotor_arduino(ser_encoder, np.rad2deg(motor_step))

twin_bank_scores = []  # Twin prediction (expected cost) of each tested policy. Equals twin_scores unless random_fan.
selected_policies, measured_scores, episodes, twin_scores = [], [], [], []  # One entry per trial. episodes holds its first episode.
all_episodes, all_episode_times, all_episode_lift_ticks = [], [], []  # One entry per bench episode, n_per_trial per trial.
all_plant_dt_lqr, all_episode_trial = [], []
all_episode_integral = []  # PI integrator trace of each bench episode (multiply by Ki for the integral term).
objective_scores, episode_times, episode_lift_ticks = [], [], []
plant_dt_lqr = []  # Mean start-to-start LQR interval in seconds for each training episode.
free_angle_records = []  # One entry per bench episode.
tau_trials, tau_history = [0], [twin_tau]
delay_history, delay_fits = [twin_delay], []  # Twin airflow delay after each update, and the fitted value.
coefficient_history, coefficient_fits = [twin_coeffs.copy()], []
candidate_pools = np.full((n_trials, n_candidates, n_controls), np.nan)
proposal_lower = np.full((n_trials, n_controls), np.nan)
proposal_upper = np.full_like(proposal_lower, np.nan)
candidate_twin_scores = np.full((n_trials, n_candidates), np.nan)
ei_history = np.full((n_trials, n_candidates), np.nan)
gp_hyperparameter_history = np.full((n_trials, 3), np.nan)
trial_noise_vars = []  # Jackknife variance of each trial cost (NaN with one episode per trial).
gp_noise_floor_history = np.full(n_trials, np.nan)  # Noise floor (cost units, as a std) of the GP fitted at each trial.
tracking_rmse = np.empty(n_trials)
trial_episode_costs = np.empty((n_trials, n_per_trial))
trial_taus = np.zeros(n_trials)
trial_coeffs = np.zeros((n_trials, 4))
controller_tau, controller_coeffs = initial_tau, initial_coeffs
updates = []
assimilation_validation_losses, assimilation_accepted = [], []
assimilation_return_scale = 1.
ard_center = None  # The first ARD fit sets the center after the initial trials.
ard_lengths = np.full(n_controls, initial_length_scale)
ard_expansion = np.ones(n_controls)
ard_fit_trials, ard_length_history, ard_reference_history = [], [], []
for trial in range(n_trials):
    trial_taus[trial] = twin_tau
    trial_coeffs[trial] = twin_coeffs
    if trial < n_initial:
        policy = pack_policies(initial_controls[trial], controller_tau, controller_coeffs)[0]
        virtual_score = twin_costs([policy])[0]
    else:
        archive = np.asarray(selected_policies)
        predict, hyperparameters = fit_surrogate(archive, np.asarray(measured_scores), twin_scores, ard_lengths)
        gp_hyperparameter_history[trial] = hyperparameters
        floor = current_noise_floor()
        gp_noise_floor_history[trial] = np.nan if floor is None else np.sqrt(floor)
        archive_mean, _ = predict(archive, twin_bank_scores)
        archive_objective = archive_mean + gain_penalty(archive)
        incumbent = int(np.argmin(archive_objective))

        lo, hi = lower, upper
        if ard_active and ard_center is not None:
            unit_incumbent = (archive[incumbent, control_columns] - lower) / control_span
            lo, hi, ard_expansion = ard_region(ard_center, ard_lengths, ard_expansion, unit_incumbent)
        candidates = new_candidates(lo, hi, rng)
        proposals = pack_policies(candidates, controller_tau, controller_coeffs)
        virtual_scores = twin_costs(proposals)
        mean, std = predict(proposals, virtual_scores)
        predicted_objective = mean + gain_penalty(proposals)
        acquisition = -predicted_objective
        if gp_only or use_gp_correction:
            improvement = archive_objective[incumbent] - predicted_objective
            std = np.maximum(std, 1e-12)
            z = improvement / std
            acquisition = improvement * norm.cdf(z) + std * norm.pdf(z)
        already_tested = np.any(np.all(np.isclose(proposals[:, None, :],
            archive[None, :, :], rtol=0., atol=1e-10), axis=2), axis=1)
        acquisition[already_tested] = -np.inf
        index = int(np.argmax(acquisition))
        policy = proposals[index]
        virtual_score = virtual_scores[index]
        candidate_pools[trial] = candidates
        proposal_lower[trial], proposal_upper[trial] = lo, hi
        candidate_twin_scores[trial] = virtual_scores
        if gp_only or use_gp_correction:
            ei_history[trial] = acquisition

    trial_records, trial_times, trial_ticks, trial_dt_lqr = [], [], [], []
    for repeat in range(n_per_trial):
        print(f'Running plant trial {trial + 1}/{n_trials}'
              + (f', episode {repeat + 1}/{n_per_trial}' if n_per_trial > 1 else '')
              + (f', random disturbance with {np.count_nonzero(np.diff(trial_fans[trial]))} steps' if random_fan else ''),
              flush=True)
        record, sample_times, lift_ticks, mean_dt_lqr = plant_episode(policy, trial_fans[trial])
        trial_records.append(record)
        trial_times.append(sample_times)
        trial_ticks.append(lift_ticks)
        trial_dt_lqr.append(mean_dt_lqr)
        all_episodes.append(record)
        all_episode_times.append(sample_times)
        all_episode_lift_ticks.append(lift_ticks)
        all_plant_dt_lqr.append(mean_dt_lqr)
        all_episode_integral.append(last_pi_integral)
        all_episode_trial.append(trial)
        if not gp_only and update_trials:
            free_angle_records.append(replay_angles(record[:, 5], record[0, 1:4]))
    # The first episode stands for the trial in the per-trial arrays that the plots read.
    record, sample_times, lift_ticks = trial_records[0], trial_times[0], trial_ticks[0]
    plant_dt_lqr.append(float(np.mean(trial_dt_lqr)))
    episode_times.append(sample_times)
    episode_lift_ticks.append(lift_ticks)
    selected_policies.append(policy.copy())
    episodes.append(record)
    trial_episode_costs[trial] = [score(r, k, t) for r, k, t in zip(trial_records, trial_ticks, trial_times)]
    trial_noise_vars.append(trial_noise_variance(trial_records, trial_ticks, trial_times))
    measured_scores.append(trial_cost(trial_records, trial_ticks, trial_times))
    tracking_rmse[trial] = np.sqrt(np.mean([lift_mse(r, k, t)
                                            for r, k, t in zip(trial_records, trial_ticks, trial_times)]))
    objective_scores.append(measured_scores[-1] + gain_penalty(policy))
    twin_bank_scores.append(virtual_score)
    twin_scores.append(float(own_twin_scores([policy], [trial])[0]) if random_fan else virtual_score)
    kp, ki = policy[pi_columns]
    affine_info = f'kappa={policy[0]:.4f}  zeta={policy[1]:.4f} deg  ' if use_affine_feedforward else ''
    score_fit = 'best' if objective_scores[-1] == min(objective_scores) else 'worse'
    print(f'Trial {trial + 1:2d}  {affine_info}Kp={kp:.4f}  Ki={ki:.4f}  R={float(policy_r(policy)):.5g}  '
          f'cost={measured_scores[-1]:.3f}  objective={objective_scores[-1]:.3f}  '
          f'RMSE={tracking_rmse[trial]:.3f} gf: {score_fit}'
          + (f'  (episodes {", ".join(f"{c:.1f}" for c in trial_episode_costs[trial])})' if n_per_trial > 1 else ''),
          flush=True)

    twin_updated = False
    if not gp_only and trial + 1 in update_trials:
        # Every episode enters the fit. The split is by trial, so validation uses policies the fit has not seen.
        training_ids = [i for i, owner in enumerate(all_episode_trial) if owner % 2 == 0]
        validation_ids = [i for i, owner in enumerate(all_episode_trial) if owner % 2 == 1]
        training = np.stack([all_episodes[i] for i in training_ids])
        validation = np.stack([all_episodes[i] for i in validation_ids])
        training_angles = [free_angle_records[i] for i in training_ids]
        validation_angles = [free_angle_records[i] for i in validation_ids]
        training_ticks = np.stack([all_episode_lift_ticks[i] for i in training_ids])
        validation_ticks = np.stack([all_episode_lift_ticks[i] for i in validation_ids])
        if assimilation_return_weight and not updates:
            # Use the first assimilation buffer's RMS episode cost as a fixed return scale.
            assimilation_return_scale = max(float(np.sqrt(np.mean(np.square(measured_scores)))), 1e-6)
        tau_fresh = None
        if fit_tau_after_steps_only:
            times = np.stack([all_episode_times[i] for i in training_ids])
            duty = training[..., 6]
            steps = np.diff(duty, axis=1, prepend=duty[:, :1]) != 0
            last_step = np.maximum.accumulate(np.where(steps, times, -np.inf), axis=1)
            tau_fresh = (training_ticks == np.arange(len(time))) & (times < last_step + 1.5)

        fitted_tau, fitted_delay = twin_tau, twin_delay  # Keep them if no fresh reading follows a step.
        if tau_fresh is None or tau_fresh.any():
            fitted_delay, fitted_tau = fit_airflow(training_angles, training_ticks, training,
                                                   assimilation_return_scale, tau_fresh, twin_delay)
        fitted_coeffs, _ = fit_polar(fitted_tau, training_angles, training_ticks, training,
                                     assimilation_return_scale, delay=fitted_delay)
        old_mse, old_return = replay_losses(
            twin_tau, twin_coeffs, validation_angles, validation_ticks, validation,
            assimilation_return_scale, twin_delay)
        new_mse, new_return = replay_losses(
            fitted_tau, fitted_coeffs, validation_angles, validation_ticks, validation,
            assimilation_return_scale, fitted_delay)
        old_loss = old_mse + assimilation_return_weight * old_return
        new_loss = new_mse + assimilation_return_weight * new_return
        previous_tau, previous_delay = twin_tau, twin_delay
        # A positive lift slope keeps the analytical polar inversion well defined.
        positive_slope = np.all(fitted_coeffs[1] + fitted_coeffs[3] * duties[[0, -1]] > 0.)
        if new_loss < old_loss - accept_margin and positive_slope:
            twin_tau = float(fitted_tau)
            twin_delay = float(fitted_delay)
            twin_coeffs = fitted_coeffs.copy()
            if update_feedforward:
                controller_tau, controller_coeffs = twin_tau, twin_coeffs
                controller_delay = twin_delay
            # Re-score the original controllers on the updated prediction model.
            twin_bank_scores = twin_costs(selected_policies).tolist()
            twin_scores = (own_twin_scores(selected_policies, range(len(selected_policies))).tolist()
                           if random_fan else list(twin_bank_scores))
            twin_updated = True
        print(f'Twin update after trial {trial + 1}: tau={previous_tau:.3f} -> {twin_tau:.3f} s'
              + (f', delay={previous_delay:.3f} -> {twin_delay:.3f} s (fit {fitted_delay:.3f})'
                 if use_fan_delay and fit_fan_delay else ''), flush=True)
        print(f'Validation replay RMSE {np.sqrt(old_mse):.4f} -> {np.sqrt(new_mse):.4f} gf',
              flush=True)
        if assimilation_return_weight:
            print(f'Validation assimilation cost {old_loss:.4f} -> {new_loss:.4f}', flush=True)
        print('Accepted polar [a0,a1,a2,a3]:', np.round(twin_coeffs, 4), flush=True)
        tau_trials.append(trial + 1)
        tau_history.append(twin_tau)
        delay_history.append(twin_delay)
        delay_fits.append(fitted_delay)
        coefficient_history.append(twin_coeffs.copy())
        coefficient_fits.append(fitted_coeffs.copy())
        updates.append([trial + 1, previous_tau, fitted_tau, twin_tau,
                        np.sqrt(old_mse), np.sqrt(new_mse)])
        assimilation_validation_losses.append([old_loss, new_loss])
        assimilation_accepted.append(twin_updated)

    if ard_active and (trial + 1 == n_initial or (trial + 1 > n_initial and twin_updated)):
        ard_center, ard_lengths = learn_ard(controller_tau, controller_coeffs)
        ard_fit_trials.append(trial + 1)
        ard_length_history.append(ard_lengths)
        ard_reference_history.append(lower + ard_center * control_span)
        print(f'ARD after trial {trial + 1}: length scales {np.round(ard_lengths, 3)}, '
              f'twin reference {np.round(ard_reference_history[-1], 3)}', flush=True)

# %% Best policy and validation on the rig
selected_policies = np.asarray(selected_policies)
predict, final_gp_hyperparameters = fit_surrogate(
    selected_policies, np.asarray(measured_scores), twin_scores, ard_lengths)
archive_mean, _ = predict(selected_policies, twin_bank_scores)
posterior_objectives = archive_mean + gain_penalty(selected_policies)
if best_section == 'greedy':
    best_trial = int(np.argmin(objective_scores))
elif best_section == 'posterior':
    best_trial = int(np.argmin(posterior_objectives))
else:
    raise ValueError(f'Unknown policy selection method {best_section!r}')

# Re-run the best candidates, because 20 noisy episodes cannot separate policies that differ by less than the noise.
# The repeats are interleaved in rounds, so a slow drift of the rig hits every candidate equally. The order inside a round
# is shuffled, so an effect of the position in the round (for example the first run after a policy switch) does not always
# hit the same candidate. A candidate never keeps its position from one round to the next.
confirmation_trials, confirmation_costs, confirmation_order, confirmation_scores = [], [], [], []
if confirm_top:
    candidates = [int(j) for j in np.argsort(posterior_objectives)[:confirm_top]]
    n_cand = len(candidates)
    order_rng = np.random.default_rng([run_seed, 11])  # Separate stream: the search itself is not affected.
    candidate_costs = np.full((n_cand, confirm_repeats), np.nan)
    candidate_runs = [([], [], []) for _ in candidates]  # Records, lift ticks and sample times of each candidate.
    previous_order = None
    for repeat in range(confirm_repeats):
        order = np.arange(n_cand)
        if confirm_shuffle and n_cand > 1:
            while True:
                order = order_rng.permutation(n_cand)
                if previous_order is None or not np.any(order == previous_order):
                    break
        previous_order = order
        confirmation_order.append([candidates[i] for i in order])
        print(f'Confirmation round {repeat + 1}/{confirm_repeats}: trials {[candidates[i] + 1 for i in order]}'
              + (' (one random disturbance for the whole round)' if random_fan else ''), flush=True)
        for i in order:
            j = candidates[i]
            repeat_record, repeat_times, repeat_ticks, _ = plant_episode(selected_policies[j], confirmation_fans[repeat])
            candidate_costs[i, repeat] = float(score(repeat_record, repeat_ticks, repeat_times))
            for store, item in zip(candidate_runs[i], (repeat_record, repeat_ticks, repeat_times)):
                store.append(item)
            print(f'  trial {j + 1}: cost {candidate_costs[i, repeat]:.1f}', flush=True)
    for i, j in enumerate(candidates):
        costs = candidate_costs[i]
        confirmation_trials.append(j)
        confirmation_costs.append(costs.tolist())
        # Same estimator as the search: the confirmation episodes are one more n-episode trial of this policy.
        confirmation_scores.append(trial_cost(*candidate_runs[i]))
        spread = np.std(costs, ddof=1) if len(costs) > 1 else np.nan
        print(f'  trial {j + 1}: posterior {posterior_objectives[j]:.1f}, search cost {measured_scores[j]:.1f}, '
              f'confirmation cost {confirmation_scores[-1]:.1f} (episodes {np.mean(costs):.1f} +- {spread:.1f})',
              flush=True)
    best_trial = confirmation_trials[int(np.argmin(confirmation_scores))]
    print(f'Selected trial {best_trial + 1} after confirmation (posterior pick was trial '
          f'{int(np.argmin(posterior_objectives)) + 1})', flush=True)

selected = selected_policies[:, pi_columns]
selected_r = policy_r(selected_policies)
best_policy = selected_policies[best_trial]
best_gains = selected[best_trial]
best_r = selected_r[best_trial]
baseline, best = episodes[0], episodes[best_trial]

# Report the tuned parameters in physical units, including R rather than log10(R).
parameter_names = control_names.copy()
selected_parameters = selected_policies[:, control_columns].copy()
if optimize_r:
    parameter_names[-1] = 'R'
    selected_parameters[:, -1] = selected_r
best_parameters = selected_parameters[best_trial]
if use_affine_feedforward:
    controller_tau_history = np.full(n_trials, initial_tau)
    controller_coeff_history = np.tile(initial_coeffs, (n_trials, 1))
else:
    controller_tau_history = selected_policies[:, 2]
    controller_coeff_history = selected_policies[:, 3:7]

print(f'Validating the baseline and {best_section}-selected policy on {len(validation_profiles)} gusts, '
      f'{validation_repeats} episodes each', flush=True)
# Every gust is run validation_repeats times per policy. Within each repeat the two policies run back to back in a
# random order, so a slow drift of the bench affects both alike.
validation_policies = [selected_policies[0], best_policy]
validation_rng = np.random.default_rng([run_seed, 12])
validation_runs = [[[None] * validation_repeats for _ in validation_profiles] for _ in validation_policies]
validation_order = []
for v, profile in enumerate(validation_profiles):
    for repeat in range(validation_repeats):
        order = validation_rng.permutation(len(validation_policies))
        validation_order.append([v, repeat, *order])
        for p in order:
            record, record_time, record_ticks, record_dt_lqr = plant_episode(validation_policies[p], profile,
                                                                             smooth_fan=v == 0)
            validation_runs[p][v][repeat] = (record, record_time, record_ticks, record_dt_lqr, last_pi_integral)
# Legacy names: the first episode of each policy on the smooth profile.
(baseline_validation, baseline_validation_time, baseline_validation_lift_ticks,
 baseline_validation_dt_lqr, baseline_validation_integral) = validation_runs[0][0][0]
(best_validation, best_validation_time, best_validation_lift_ticks,
 best_validation_dt_lqr, best_validation_integral) = validation_runs[1][0][0]
lc_pool.shutdown()
ser_encoder.close()
ser_fan.close()

# Hold all other controls at their selected values on the Kp–Ki surrogate map.
kp_plot = np.linspace(*gain_bounds[0], plot_points)
ki_plot = np.linspace(*gain_bounds[1], plot_points)
plot_gains = np.array([(kp, ki) for kp in kp_plot for ki in ki_plot])
plot_controls = np.tile(best_policy[control_columns], (len(plot_gains), 1))
plot_controls[:, pi_columns] = plot_gains
plot_policies = pack_policies(plot_controls, controller_tau, controller_coeffs)
plot_twin_scores = twin_costs(plot_policies)
mean, std = predict(plot_policies, plot_twin_scores)
plot_objective_mean = mean + gain_penalty(plot_policies)

if gp_likelihood_steps and not gp_only and use_gp_correction:
    signal_std, length_multiplier, noise_std = final_gp_hyperparameters
    noise_label = 'RMS trial noise std' if gp_heteroscedastic else 'episode noise std'
    print(f'Final GP: signal std={signal_std:.3g}, length multiplier={length_multiplier:.3g}, '
          f'{noise_label}={noise_std:.3g}', flush=True)


best_affine = f'kappa={best_policy[0]:.4f}, zeta={best_policy[1]:.4f} deg, ' if use_affine_feedforward else ''
print(f'Best policy {best_affine}Kp={best_gains[0]:.4f}, Ki={best_gains[1]:.4f}, R={best_r:.5g}')
print(f'Training objective {objective_scores[0]:.3f} -> {objective_scores[best_trial]:.3f}')
print(f'Training cost {measured_scores[0]:.3f} -> {measured_scores[best_trial]:.3f}')
validation_records = np.stack([baseline_validation, best_validation])
validation_lift_ticks = np.stack([baseline_validation_lift_ticks, best_validation_lift_ticks])
validation_times = np.stack([baseline_validation_time, best_validation_time])
validation_rmse = np.sqrt(lift_mse(validation_records, validation_lift_ticks, validation_times))
# Benchmark costs, per policy and gust: the trial cost of its repeats (pooled lift), and the tracking term alone.
validation_all_records = np.array([[[run[0] for run in gust] for gust in policy] for policy in validation_runs])
validation_all_times = np.array([[[run[1] for run in gust] for gust in policy] for policy in validation_runs])
validation_all_ticks = np.array([[[run[2] for run in gust] for gust in policy] for policy in validation_runs])
validation_all_integrals = np.array([[[run[4] for run in gust] for gust in policy] for policy in validation_runs])
validation_all_dt_lqr = np.array([[[run[3] for run in gust] for gust in policy] for policy in validation_runs])
validation_costs = np.array([[trial_cost(records, ticks, times) for records, ticks, times
                              in zip(validation_all_records[p], validation_all_ticks[p], validation_all_times[p])]
                             for p in range(len(validation_policies))])
validation_tracking = np.array([[pooled_tracking_mse(records, ticks, times) if pool_trial_lift
                                 else np.mean(tracking_mse(records, ticks, times))
                                 for records, ticks, times
                                 in zip(validation_all_records[p], validation_all_ticks[p], validation_all_times[p])]
                                for p in range(len(validation_policies))])
validation_episode_costs = score(validation_all_records.reshape(-1, *validation_all_records.shape[-2:]),
                                 validation_all_ticks.reshape(-1, validation_all_ticks.shape[-1]),
                                 validation_all_times.reshape(-1, validation_all_times.shape[-1])
                                 ).reshape(validation_all_records.shape[:3])
validation_pulses = np.abs(validation_all_records[..., 5]).sum(axis=-1).mean(axis=-1)
for v in range(len(validation_profiles)):
    name = 'smooth profile' if v == 0 else f'random gust {v}'
    print(f'Validation {name}: cost {validation_costs[0, v]:.2f} -> {validation_costs[1, v]:.2f}, '
          f'tracking {validation_tracking[0, v]:.2f} -> {validation_tracking[1, v]:.2f}, '
          f'pulses/episode {validation_pulses[0, v]:.0f} -> {validation_pulses[1, v]:.0f}')
print(f'Validation cost (mean over gusts) {validation_costs[0].mean():.3f} -> {validation_costs[1].mean():.3f}')
print(f'Tracking RMSE: training {tracking_rmse[0]:.3f} -> {tracking_rmse[best_trial]:.3f} gf; '
      f'validation {validation_rmse[0]:.3f} -> {validation_rmse[1]:.3f} gf')

output_dir = HERE / 'output_data'
output_dir.mkdir(exist_ok=True)
result_path = output_dir / f'reinforcement_twinning_exp2_{surrogate_mode}_seed{run_seed}_{clock.strftime("%Y%m%d_%H%M%S")}.npz'
np.savez_compressed(
    result_path, time=time, reference=reference, fan_command=fan, validation_fan=validation_fan,
    history_columns=['lift_gf', 'wing_rad', 'wing_rad_s', 'motor_rad', 'target_rad',
                     'pulses', 'fan_command_pct', 'estimated_fan_pct', 'filtered_lift_gf'],
    use_lift_filter=use_pi_average or use_lift_filter, lift_filter_alpha=lift_filter_alpha,
    use_pi_average=use_pi_average, pi_fac=pi_fac, base_pi_dt=base_pi_dt,
    pi_ticks=pi_ticks, times_per_sample=times_per_sample,
    episodes=episodes, episode_times=episode_times, episode_lift_ticks=episode_lift_ticks,
    plant_dt_lqr=plant_dt_lqr, validation_plant_dt_lqr=[baseline_validation_dt_lqr, best_validation_dt_lqr],
    gain_bounds=gain_bounds, initial_gains=initial_controls[:, pi_columns],
    use_affine_feedforward=use_affine_feedforward, control_names=control_names, control_columns=control_columns,
    parameter_names=parameter_names, selected_parameters=selected_parameters, best_parameters=best_parameters,
    selected_policies=selected_policies, selected_r=selected_r, best_policy=best_policy,
    selected_gains=selected, best_gains=best_gains, best_r=best_r,
    policy_offset=policy_offset, policy_scale=policy_scale,
    gain_edge_weight=gain_edge_weight, gain_edge_widths=gain_edge_widths,
    use_integral=use_integral, fixed_ki=fixed_ki,
    random_fan=random_fan, random_fan_range=random_fan_range, random_fan_steps=random_fan_steps,
    random_fan_min_jump=random_fan_min_jump, random_fan_min_dwell=random_fan_min_dwell,
    random_fan_time_grid=random_fan_time_grid, random_fan_bank=random_fan_bank,
    trial_fans=np.asarray(trial_fans), confirmation_fans=np.asarray(confirmation_fans),
    prediction_fans=np.asarray(prediction_fans), twin_bank_scores=np.asarray(twin_bank_scores),
    fresh_lift_cost=True, use_filtered_lift_cost=use_filtered_lift_cost,
    use_binned_cost=use_binned_cost, cost_bin=cost_bin, pulse_weight=pulse_weight,
    n_per_trial=n_per_trial, pool_trial_lift=pool_trial_lift, trial_episode_costs=trial_episode_costs,
    all_episodes=np.stack(all_episodes), all_episode_times=np.stack(all_episode_times),
    all_episode_lift_ticks=np.stack(all_episode_lift_ticks), all_plant_dt_lqr=np.asarray(all_plant_dt_lqr),
    all_episode_trial=np.asarray(all_episode_trial, dtype=int),
    all_episode_integral=np.asarray(all_episode_integral),
    baseline_validation_integral=baseline_validation_integral, best_validation_integral=best_validation_integral,
    use_rate_aware_pi=use_rate_aware_pi, pi_rate_scale=pi_rate_scale, pi_rate_limit=pi_rate_limit,
    confirm_top=confirm_top, confirm_repeats=confirm_repeats, confirm_shuffle=confirm_shuffle,
    confirmation_scores=np.asarray(confirmation_scores, dtype=float).reshape(len(confirmation_trials)),
    confirmation_trials=np.asarray(confirmation_trials, dtype=int),
    confirmation_costs=np.asarray(confirmation_costs, dtype=float).reshape(len(confirmation_trials), confirm_repeats if confirm_top else 0),
    confirmation_order=np.asarray(confirmation_order, dtype=int).reshape(confirm_repeats if confirm_top else 0, len(confirmation_trials)),
    tracking_rmse=tracking_rmse, validation_rmse=validation_rmse,
    validation_repeats=validation_repeats, validation_random_gusts=validation_random_gusts,
    validation_gust_seed=validation_gust_seed, validation_profiles=np.asarray(validation_profiles, dtype=float),
    validation_costs=validation_costs, validation_tracking=validation_tracking,
    validation_episode_costs=validation_episode_costs, validation_pulses=validation_pulses,
    validation_order=np.asarray(validation_order, dtype=int),
    validation_all_records=validation_all_records, validation_all_times=validation_all_times,
    validation_all_ticks=validation_all_ticks, validation_all_integrals=validation_all_integrals,
    validation_all_dt_lqr=validation_all_dt_lqr,
    best_trial=best_trial, best_section=best_section, measured_scores=measured_scores,
    posterior_objectives=posterior_objectives,
    objective_scores=objective_scores, twin_scores=twin_scores,
    baseline_validation=baseline_validation, best_validation=best_validation,
    baseline_validation_time=baseline_validation_time, best_validation_time=best_validation_time,
    baseline_validation_lift_ticks=baseline_validation_lift_ticks,
    best_validation_lift_ticks=best_validation_lift_ticks,
    candidate_pools=candidate_pools, candidate_twin_scores=candidate_twin_scores,
    proposal_lower=proposal_lower, proposal_upper=proposal_upper, expected_improvement=ei_history,
    use_fan_delay=use_fan_delay, fan_delay_s=fan_delay_s,
    fit_fan_delay=fit_fan_delay, fan_delay_bounds=fan_delay_bounds, fan_delay_step=fan_delay_step,
    twin_delay=twin_delay, controller_delay=controller_delay, delay_history=delay_history, delay_fits=delay_fits,
    initial_tau=initial_tau, initial_coeffs=initial_coeffs, twin_tau=twin_tau, twin_coeffs=twin_coeffs,
    controller_tau=controller_tau, controller_coeffs=controller_coeffs,
    controller_tau_history=controller_tau_history, controller_coeff_history=controller_coeff_history,
    tau_trials=tau_trials, tau_history=tau_history, tau_updates=np.asarray(updates).reshape(-1, 6),
    coefficient_history=coefficient_history, coefficient_fits=np.asarray(coefficient_fits).reshape(-1, 4),
    assimilation_validation_losses=np.asarray(assimilation_validation_losses).reshape(-1, 2),
    assimilation_accepted=np.asarray(assimilation_accepted, dtype=bool), initial_controls=initial_controls,
    assimilation_return_scale=assimilation_return_scale,
    use_calibration_coeffs=use_calibration_coeffs, cal_nb=cal_nb, polar_nb=polar_nb,
    polar_ridge_alpha=polar_ridge_alpha, polar_scaling=polar_scaling,
    polar_alpha_unit='rad', polar_duty_unit='percent',
    use_ard=use_ard, ard_active=ard_active, initial_length_scale=initial_length_scale,
    ard_length_bounds=ard_length_bounds, ard_width_multiplier=ard_width_multiplier,
    ard_max_half_width=ard_max_half_width, ard_face_margin=ard_face_margin,
    ard_fit_trials=ard_fit_trials, ard_length_history=np.asarray(ard_length_history).reshape(-1, n_controls),
    ard_reference_history=np.asarray(ard_reference_history).reshape(-1, n_controls),
    trial_taus=trial_taus, trial_coeffs=trial_coeffs, initial_state=initial_state,
    dt=dt, model_dt=dt, pi_dt=pi_dt, lqr_dt=lqr_dt,
    n_candidates=n_candidates, n_initial=n_initial, n_trials=n_trials, run_seed=run_seed,
    theta=theta, mu=mu, sigma=sigma, measurement_std=measurement_std, use_twin_noise=use_twin_noise, N_MC=N_MC,
    use_twin_read_gaps=use_twin_read_gaps, twin_read_gap_pmf=twin_read_gap_pmf,
    lqr_pulse_weight=lqr_pulse_weight, optimize_r=optimize_r, r_bounds=r_bounds,
    alpha_cost=alpha_cost, pulse_switch_weight=pulse_switch_weight, search_bounds=search_bounds,
    gp_only=gp_only, use_gp_correction=use_gp_correction, update_feedforward=update_feedforward,
    alpha_gp=alpha_gp, gp_likelihood_steps=gp_likelihood_steps,
    feedforward=feedforward, assimilation_return_weight=assimilation_return_weight,
    gp_hyperparameter_history=gp_hyperparameter_history, final_gp_hyperparameters=final_gp_hyperparameters,
    gp_heteroscedastic=gp_heteroscedastic,
    surrogate_mode=surrogate_mode, ff_gust_preview=ff_gust_preview, ff_nominal_duty=ff_nominal_duty,
    use_affine_calibration=use_affine_calibration,
    gp_noise_floor=gp_noise_floor, gp_noise_floor_factor=gp_noise_floor_factor, gp_length_bounds=gp_length_bounds,
    trial_noise_vars=np.asarray(trial_noise_vars, dtype=float), gp_noise_floor_history=gp_noise_floor_history,
    gp_hyperparameter_names=['signal_std', 'length_multiplier',
                             'rms_trial_noise_std' if gp_heteroscedastic else 'episode_noise_std'],
    plot_gains=plot_gains, plot_policies=plot_policies, plot_twin_scores=plot_twin_scores,
    surrogate_mean=mean, surrogate_objective_mean=plot_objective_mean, surrogate_std=std,
)
print(f'Saved {result_path}')
print(f'{surrogate_mode} seed {run_seed}: validation cost {validation_costs[0].mean():.1f} (baseline) -> {validation_costs[1].mean():.1f}, '
      f'per gust {np.round(validation_costs[1], 1).tolist()}', flush=True)

# %% Plots
fig, ax = plt.subplots(4, 1, figsize=(9, 10))
trials = np.arange(1, n_trials + 1)
mode_name = {'rt': 'Reinforcement twinning', 'gp': 'Model-free GP', 'fixed_twin': 'GP + fixed twin',
             'adaptive': 'Adaptive twin only'}[surrogate_mode]
ax[0].plot(trials, objective_scores, 'o', label='Tested policy')
ax[0].plot(trials, np.minimum.accumulate(objective_scores), label='Best so far')
ax[0].set_xlabel('Plant trial')
ax[0].set_ylabel('Search objective')
slice_label = f'R={best_r:.4g}'
if use_affine_feedforward:
    slice_label = f'κ={best_policy[0]:.3f}, ζ={best_policy[1]:.3f}°, {slice_label}'
ax[0].set_title(f'{mode_name}, best Kp={best_gains[0]:.3f}, Ki={best_gains[1]:.3f}, {slice_label}')
if gp_only:
    ax[1].plot(trials, tracking_rmse, label='Tested policy')
    ax[1].set_ylabel('Lift RMSE (gf)')
else:
    ax[1].step(tau_trials + [n_trials], tau_history + [twin_tau], where='post', label='Twin estimate')
    ax[1].set_ylabel('Fan time constant (s)')
ax[1].set_xlabel('Plant trial')
for axis, old, new, title in (
    (ax[2], baseline, best, 'Training fan profile'),
    (ax[3], baseline_validation, best_validation, 'Validation fan profile'),
):
    axis.plot(time, old[:, 0], label='Baseline')
    axis.plot(time, new[:, 0], label=f'Selected policy ({best_section})')
    axis.plot(time, reference, 'k--', label='Reference')
    axis.set(xlabel='Time (s)', ylabel='Lift (gf)', title=title)
for axis in ax:
    axis.grid(alpha=0.3)
    axis.legend()
fig.tight_layout()

# %% Final surrogate over the display grid
fig_surrogate, ax_surrogate = plt.subplots(figsize=(8, 6))
image = ax_surrogate.pcolormesh(kp_plot, ki_plot,
    plot_objective_mean.reshape(plot_points, plot_points).T, shading='nearest', cmap='viridis')
tested_label = 'Tested gains (all R)' if optimize_r else 'Tested gains'
if use_affine_feedforward:
    tested_label = 'Tested gains (all κ, ζ and R)' if optimize_r else 'Tested gains (all κ and ζ)'
ax_surrogate.scatter(selected[:, 0], selected[:, 1],
    c='white', edgecolors='black', s=40, label=tested_label)
for i, (x, y) in enumerate(selected[:, :2], start=1):
    ax_surrogate.annotate(
        str(i), (x, y),
        xytext=(5, 5),
        textcoords='offset points',
        fontsize=9,
        color='white'
    )
predicted_best = plot_gains[int(np.argmin(plot_objective_mean))]
ax_surrogate.scatter(*predicted_best, c='red', edgecolors='black', marker='*', s=160,
    label='Lowest predicted objective on display grid')
ax_surrogate.scatter(*best_gains, c='yellow', edgecolors='black', marker='*', s=160,
    label=f'Selected policy ({best_section})')
ax_surrogate.set_xlabel('Kp')
ax_surrogate.set_ylabel('Ki')
ax_surrogate.set_title(f'Final surrogate ({mode_name}) at {slice_label}')
ax_surrogate.legend()
cost_label = 'Predicted cost with gain penalty' if gain_edge_weight else 'Predicted episode cost'
fig_surrogate.colorbar(image, ax=ax_surrogate, label=cost_label)
fig_surrogate.tight_layout()
fig_surrogate.savefig(result_path.with_suffix('.png'), dpi=150)

plt.show()
