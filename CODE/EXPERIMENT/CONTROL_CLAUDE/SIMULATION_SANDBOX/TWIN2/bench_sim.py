"""Simulated bench and policy search shared by test_policy_searchcontinuous.py and test_benchmark.py.

The controller, PI timing, reading gaps, cost, twin fit, GP and search loop follow
reinforcement_twinning_exp2_claude_comparison.py. Only plant_episode is replaced, by a plant identified on the bench
(data/7_lowpulsepenalty.npz):
    lift = plant_scale * calibration table(pitch, airflow) + plant_offset
The table is nonlinear, so the bilinear twin keeps a structural error whatever its coefficients.

Every rollout is vectorised: one row per (policy, gust, noise) triple. Lift in gf, angles in rad, time in s, duty in %.
"""
from pathlib import Path
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from scipy.stats import norm, qmc
from controller import wing_model
from gp_surrogate import fit_calibrated_gp
from lift_reference import lift_reference

folder = Path(__file__).resolve().parent

# %% Bench timing, actuator and cost (same values as the bench script, run 7)
dt, duration = 0.005, 15.
base_pi_dt, pi_fac, lqr_dt = 0.1, 3, 0.01
lqr_steps = round(lqr_dt / dt)
motor_step, angle_limit, max_pulses = np.deg2rad(360. / 1600), np.deg2rad(15.), 1
pi_rate_limit = max_pulses * motor_step / lqr_dt   # rad/s, rate-aware anti-windup
lqr_pulse_weight = 0.01
cost_bin, pulse_weight, alpha_cost, pulse_switch_weight = 0.2, 0.01, 2., 1.
n_per_trial = 3                                    # Episodes per trial, lift pooled per window before squaring
read_gap_pmf = np.array([0.4517, 0.5457, 0.0019, 0.0005, 0.0002])
read_gap_pmf = read_gap_pmf / read_gap_pmf.sum()

# %% Random gusts (random_fan rules of the bench script)
random_fan_range, random_fan_steps = (35, 50), (1, 6)
random_fan_min_jump, random_fan_min_dwell, random_fan_time_grid = 5, 1.5, 0.5
random_fan_bank = 10

# %% Plant identified on run 7 (90 training episodes)
plant_scale, plant_offset = 0.84, 5.5
plant_tau, plant_delay = 0.40, 0.57               # Delay to the reading; the PI sees it one slot (33 ms) later
plant_reading_latency = True                       # The bench uses each load-cell batch one PI slot after it was taken
plant_rate_filter = 0.3                            # Low-pass weight of the wing rate that the bench gives to the LQR
# Slow lift disturbance that the lift model does not explain. It repeats when the same gust is run again.
slow_lift_std, slow_lift_time = 3.5, 1.5           # gf, s (0 disables)
# Reading noise: variance = noise_var0 + noise_var_pulse * (pulses per 15 s at the current pulse rate).
noise_var0, noise_var_pulse = 135., 0.17
pulse_rate_memory = 1.                             # s, averaging time of the current pulse rate

# %% Controller feedforward and starting twin
prior_coeffs, prior_tau, prior_delay = np.array([0., 100., 0.3, 5.]), 0.67, 0.61
bench_coeffs = np.array([-21.92, -207.44, 1.08, 10.04])   # Identified on run 2, used by the bench in runs 6 and 7
ff_coeffs, ff_tau, ff_delay = prior_coeffs.copy(), prior_tau, prior_delay
ff_gust_preview, ff_nominal_duty = False, 40.
twin_noise_std = 15.                               # Reading noise assumed by the twin

# %% Policies [kappa, zeta_deg, Kp, Ki]
fixed_kappa, fixed_zeta = 1., 0.
search_bounds = np.array([[0., 10.], [0., 70.]])   # Kp, Ki. Set search_feedforward to add kappa and zeta.
search_feedforward = False
feedforward_bounds = np.array([[0.8, 2.], [-5., 5.]])

# %% Search
n_initial, n_trials, n_candidates = 6, 30, 100
update_trials = (6, 12, 18)
tau_bounds, accept_margin = (0.3, 5.), 1e-3
fan_delay_bounds, fan_delay_step = (0.3, 1.), 0.01
polar_ridge_alpha = 1.
initial_length_scale, alpha_gp, gp_likelihood_steps, gp_length_bounds = 0.3, 0.5, 2, (0.5, 10.)
# True: every GP is fitted on log(cost), with log(T) as the twin trend. The open-loop baseline costs about four times
# the others and otherwise dictates the length scale. False: raw cost, as in the bench script.
gp_log_cost = False
# False: the twin scores single episodes, as on the bench. True: it pools n_per_trial episodes, like the measured cost.
twin_pooled = False

time = np.arange(0., duration, dt)
reference = lift_reference(time, test_nb=1)
_slots = np.arange(time.size) * pi_fac // round(base_pi_dt / dt)
pi_ticks = np.flatnonzero(np.diff(_slots, prepend=-1))
n_slots = pi_ticks.size
pi_intervals = np.r_[base_pi_dt / pi_fac, np.diff(pi_ticks) * dt]
slot_ref = reference[pi_ticks]
slot_bin = np.floor(time[pi_ticks] / cost_bin + 1e-9).astype(int)
_window = (slot_bin[:, None] == np.arange(slot_bin[-1] + 1)).astype(float)   # slots x windows

polar = np.load(folder / 'polar.npz')
duties, angles, table = polar['duty_grid'].astype(float), polar['angle_grid'], polar['lift_table']


def table_lift(alpha, duty):
    """Bilinear interpolation of the calibration table for arrays of pitch and duty."""
    i = np.clip(np.searchsorted(duties, duty, side='right') - 1, 0, len(duties) - 2)
    j = np.clip(np.searchsorted(angles, alpha, side='right') - 1, 0, len(angles) - 2)
    u = np.clip((duty - duties[i]) / (duties[i + 1] - duties[i]), 0., 1.)
    v = np.clip((alpha - angles[j]) / (angles[j + 1] - angles[j]), 0., 1.)
    return ((1 - u) * ((1 - v) * table[i, j] + v * table[i, j + 1])
            + u * ((1 - v) * table[i + 1, j] + v * table[i + 1, j + 1]))


def plant_lift(alpha, duty):
    return plant_scale * table_lift(alpha, duty) + plant_offset


def twin_lift(alpha, duty, coefficients):
    a0, a1, a2, a3 = coefficients
    return a0 + a1 * alpha + a2 * duty + a3 * duty * alpha


# %% Mechanics and LQR
A, B = wing_model(dt, motor_step)
Ad, Bd = np.linalg.matrix_power(A, lqr_steps), np.linalg.matrix_power(A, lqr_steps - 1) @ B


def trim_angle(duty):
    return float(np.clip(np.interp(reference[0], table_lift(angles, np.full(angles.size, float(duty))), angles),
                         -angle_limit, angle_limit))


_trim = trim_angle(40.)
_slope = float(np.diff(table_lift(np.array([_trim - 1e-4, _trim + 1e-4]), np.full(2, 40.)))[0] / 2e-4)
_Q = np.diag([10. * (_slope / 40.)**2, 0.05 / np.deg2rad(50.)**2, 0.05 / np.deg2rad(12.)**2])
_R = np.array([[lqr_pulse_weight]])
_P = solve_discrete_are(Ad, Bd, _Q, _R)
lqr_gain = np.linalg.solve(_R + Bd.T @ _P @ Bd, Bd.T @ _P @ Ad).ravel()


# %% Gusts and random draws
def random_fan_profile(generator):
    """Random step gust, identical to the bench script."""
    low, high = random_fan_range
    grid = np.arange(random_fan_min_dwell, duration - random_fan_min_dwell + 1e-9, random_fan_time_grid)
    n_steps = int(generator.integers(random_fan_steps[0], random_fan_steps[1] + 1))
    while True:
        step_times = np.sort(generator.choice(grid, size=n_steps, replace=False))
        if n_steps < 2 or np.diff(step_times).min() >= random_fan_min_dwell - 1e-9:
            break
    levels_ = np.arange(low, high + 1)
    levels = [int(generator.choice(levels_))]
    for _ in range(n_steps):
        levels.append(int(generator.choice(levels_[np.abs(levels_ - levels[-1]) >= random_fan_min_jump])))
    profile = np.full(time.size, levels[0], dtype=int)
    for step_time, level in zip(step_times, levels[1:]):
        profile[time >= step_time - 1e-9] = level
    return profile


def reading_draws(seed):
    """Unit noise and fresh-reading mask of one episode at the PI slots (same draws as the bench twin)."""
    generator = np.random.default_rng(seed)
    noise = generator.normal(0., 1., time.size)[pi_ticks]
    gaps = generator.choice(len(read_gap_pmf), size=n_slots, p=read_gap_pmf) + 1
    slots = np.r_[0, np.cumsum(gaps)]
    fresh = np.zeros(n_slots, dtype=bool)
    fresh[slots[slots < n_slots]] = True
    return noise, fresh


def slow_lift(seed):
    """Slow lift disturbance of one trial at the PI slots, shared by its repetitions."""
    z = np.random.default_rng(seed).normal(size=n_slots)
    a = np.exp(-(base_pi_dt / pi_fac) / slow_lift_time)
    return slow_lift_std * lfilter([np.sqrt(1. - a**2)], [1., -a], z, zi=[a * z[0]])[0] if slow_lift_std else 0. * z


def delayed(commands, delay):
    return np.take(commands, np.maximum(np.arange(time.size) - round(delay / dt), 0), axis=-1)


# %% Rollout
def rollout(policies, gusts, draws, *, slow=None, coefficients=None, tau=None, delay=None, full=False):
    """Simulate one episode per row. coefficients=None runs the plant, otherwise a twin with that polar.

    policies (n, 4), gusts (n, ticks), draws = (noise, fresh), each (n, slots).
    slow (n, slots) is the slow lift disturbance of the plant.
    Returns the readings, fresh mask, pitch and targets at the PI slots and the pulses at the LQR steps.
    full=True adds the 5 ms traces used by the plots.
    """
    plant = coefficients is None
    tau, delay = (plant_tau if tau is None else tau), (plant_delay if delay is None else delay)
    policies, gusts = np.atleast_2d(policies).astype(float), np.atleast_2d(gusts)
    noise, fresh = draws
    count = len(policies)
    kappa, zeta = policies[:, 0], np.deg2rad(policies[:, 1])
    kp, ki = np.deg2rad(policies[:, 2]), np.deg2rad(policies[:, 3])
    first, start_index = np.unique(gusts[:, 0], return_inverse=True)
    angle = np.array([trim_angle(duty) for duty in first])[start_index]
    wing, speed, motor = angle.copy(), np.zeros(count), angle.copy()
    air = delayed(gusts, delay).astype(float).T
    fan_state, estimate = air[0].copy(), gusts[:, 0].astype(float)
    if ff_gust_preview:
        seen = delayed(gusts, ff_delay).astype(float).T
    a0, a1, a2, a3 = ff_coeffs
    target, integral = angle.copy(), np.zeros(count)
    lift, pi_lift, recent, held = np.zeros(count), np.zeros(count), np.zeros((pi_fac, count)), np.zeros(count, int)
    rate = np.zeros(count)
    rate_seen, previous_wing, waiting = speed.copy(), wing.copy(), None
    out = {name: np.empty((n_slots, count)) for name in ('lift', 'alpha', 'target', 'pi_lift')}
    pulses_out = np.zeros((time.size // lqr_steps, count))
    if full:
        trace = {name: np.empty((time.size, count)) for name in ('wing', 'target', 'air', 'true_lift')}
    g0, g1, g2 = lqr_gain
    b0, b1, b2 = B.ravel()
    slot = -1
    for k in range(time.size):
        if slot + 1 < n_slots and pi_ticks[slot + 1] == k:
            slot += 1
            new = fresh[:, slot]
            true = plant_lift(wing, fan_state) if plant else twin_lift(wing, fan_state, coefficients)
            if plant and slow is not None:
                true = true + slow[:, slot]
            if plant and plant_reading_latency:
                true, waiting = (true if waiting is None else waiting), true
            std = np.sqrt(noise_var0 + noise_var_pulse * rate * duration) if plant else twin_noise_std
            lift = np.where(new, true + std * noise[:, slot], lift)
            # Mean of the last pi_fac fresh readings.
            position = held % pi_fac
            index = np.flatnonzero(new)
            recent[position[index], index] = lift[index]
            held += new
            pi_lift = recent.sum(axis=0) / np.minimum(held, pi_fac)
            duty = estimate if ff_gust_preview else ff_nominal_duty
            nominal = np.clip(kappa * (reference[k] - a0 - a2 * duty) / (a1 + a3 * duty) + zeta,
                              -angle_limit, angle_limit)
            # Rate-aware PI with conditional integration.
            error = (reference[k] - pi_lift) / 40.
            candidate = np.clip(integral + pi_intervals[slot] * error, -2., 2.)
            proportional = nominal + kp * error
            raw = proportional + ki * candidate
            step = pi_rate_limit * pi_intervals[slot]
            low, high = np.maximum(-angle_limit, target - step), np.minimum(angle_limit, target + step)
            keep = (raw - np.clip(raw, low, high)) * ki * (candidate - integral) <= 0.
            integral = np.where(keep, candidate, integral)
            target = np.clip(proportional + ki * integral, low, high)
            out['lift'][slot], out['alpha'][slot] = lift, wing
            out['target'][slot], out['pi_lift'][slot] = target, pi_lift
        if full:
            trace['wing'][k], trace['target'][k], trace['air'][k] = wing, target, fan_state
            trace['true_lift'][k] = plant_lift(wing, fan_state) if plant else twin_lift(wing, fan_state, coefficients)
        acceleration = A[1, 0] * wing + A[1, 1] * speed + A[1, 2] * motor
        next_wing = A[0, 0] * wing + A[0, 1] * speed + A[0, 2] * motor
        if plant and k:
            rate_seen = rate_seen + plant_rate_filter * ((wing - previous_wing) / dt - rate_seen)
        elif not plant:
            rate_seen = speed
        previous_wing = wing
        if k % lqr_steps == 0:
            pulse = np.rint(-(g0 * (wing - target) + g1 * rate_seen + g2 * (motor - target)))
            low = np.maximum(-max_pulses, np.ceil((-angle_limit - motor) / motor_step - 1e-10))
            high = np.minimum(max_pulses, np.floor((angle_limit - motor) / motor_step + 1e-10))
            pulse = np.clip(np.clip(pulse, low, high), -max_pulses, max_pulses)
            pulse = np.where((np.abs(wing) >= angle_limit) & (pulse * wing > 0.), 0., pulse)
            pulses_out[k // lqr_steps] = pulse
            next_wing = next_wing + b0 * pulse
            acceleration = acceleration + b1 * pulse
            motor = motor + b2 * pulse
            rate += lqr_dt / pulse_rate_memory * (np.abs(pulse) / lqr_dt - rate)
        wing, speed = next_wing, acceleration
        fan_state = fan_state + dt / tau * (air[k] - fan_state)
        if ff_gust_preview:
            estimate = estimate + dt / ff_tau * (seen[k] - estimate)
    result = {name: value.T for name, value in out.items()}
    result.update(pulses=pulses_out.T, fresh=fresh, gusts=gusts)
    if full:
        result.update({name + '_trace': value.T for name, value in trace.items()})
    return result


# %% Cost
def window_sums(run):
    return (np.where(run['fresh'], run['lift'] - slot_ref, 0.)) @ _window, run['fresh'].astype(float) @ _window


def _mean_square(sums, counts):
    used = counts > 0
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=used)
    return np.sum(means**2, axis=-1) / used.sum(axis=-1)


def tracking_mse(run):
    return _mean_square(*window_sums(run))


def actuation_cost(run):
    return (alpha_cost * np.mean(np.diff(np.rad2deg(run['target']), axis=-1)**2, axis=-1)
            + pulse_switch_weight * np.mean(np.diff(run['pulses'], axis=-1)**2, axis=-1)
            + pulse_weight * np.abs(run['pulses']).sum(axis=-1))


def episode_cost(run):
    return tracking_mse(run) + actuation_cost(run)


def trial_cost(run, repeats=n_per_trial):
    """Pooled cost of consecutive groups of `repeats` rows (same policy and gust), as measured on the bench."""
    sums, counts = window_sums(run)
    group = lambda value: value.reshape(-1, repeats, *value.shape[1:])
    return _mean_square(group(sums).sum(axis=1), group(counts).sum(axis=1)) + group(actuation_cost(run)).mean(axis=1)


def jackknife_variance(run):
    """Variance of one pooled trial cost, leaving out one episode at a time."""
    sums, counts = window_sums(run)
    act, n = actuation_cost(run), len(sums)
    left = np.array([_mean_square(np.delete(sums, i, 0).sum(0), np.delete(counts, i, 0).sum(0))
                     + np.delete(act, i).mean() for i in range(n)])
    return float((n - 1) / n * np.sum((left - left.mean())**2))


def stack_draws(seeds):
    pairs = [reading_draws(seed) for seed in seeds]
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])


# %% Benchmark of a policy on the plant
test_gusts = np.array([random_fan_profile(np.random.default_rng([2000, j])) for j in range(30)])
_test_draws = stack_draws([[2001, j, r] for j in range(len(test_gusts)) for r in range(n_per_trial)])
_test_slow = np.repeat([slow_lift([2002, j]) for j in range(len(test_gusts))], n_per_trial, axis=0)


def true_cost(policies, chunk=12, per_gust=False):
    """Expected trial cost on the plant: mean pooled cost over 30 test gusts that no search ever sees."""
    policies = np.atleast_2d(policies)
    n_rows = len(test_gusts) * n_per_trial
    gusts = np.repeat(test_gusts, n_per_trial, axis=0)
    costs = []
    for start in range(0, len(policies), chunk):
        block = policies[start:start + chunk]
        run = rollout(np.repeat(block, n_rows, axis=0), np.tile(gusts, (len(block), 1)),
                      tuple(np.tile(d, (len(block), 1)) for d in _test_draws), slow=np.tile(_test_slow, (len(block), 1)))
        costs.append(trial_cost(run).reshape(len(block), -1))
    costs = np.vstack(costs)
    return costs if per_gust else costs.mean(axis=1)


# %% Twin
class Twin:
    """Bilinear polar with first-order delayed airflow, refitted on the recorded episodes."""

    def __init__(self, seed, coefficients=prior_coeffs, tau=prior_tau, delay=prior_delay):
        self.coefficients, self.tau, self.delay = np.array(coefficients, float), float(tau), float(delay)
        self.bank = np.array([random_fan_profile(np.random.default_rng([seed, 14, b])) for b in range(random_fan_bank)])
        self.repeats = n_per_trial if twin_pooled else 1
        self.draws = stack_draws([[seed, 4, r, b] for b in range(random_fan_bank) for r in range(self.repeats)])

    def costs(self, policies, gusts=None):
        """Twin cost of each policy: mean over the gust bank, or under one gust per policy if gusts is given."""
        policies = np.atleast_2d(policies)
        if gusts is None:
            n, m = len(policies), random_fan_bank * self.repeats
            rows = np.repeat(policies, m, axis=0)
            gust_rows = np.tile(np.repeat(self.bank, self.repeats, axis=0), (n, 1))
            draws = tuple(np.tile(d, (n, 1)) for d in self.draws)
        else:
            n, m = len(policies), self.repeats
            if not twin_pooled:                     # Five noise draws per gust, as N_MC on the bench
                m = 5
            rows, gust_rows = np.repeat(policies, m, axis=0), np.repeat(np.atleast_2d(gusts), m, axis=0)
            draws = tuple(np.tile(d[:m], (n, 1)) for d in self.draws)
        run = rollout(rows, gust_rows, draws, coefficients=self.coefficients, tau=self.tau, delay=self.delay)
        cost = trial_cost(run, self.repeats) if twin_pooled else episode_cost(run)
        return cost.reshape(n, -1).mean(axis=1)

    def update(self, runs):
        """Refit on the trials with an even index, accept if the replay of the others improves. runs: one per trial."""
        train, valid = _replay_data(runs[::2]), _replay_data(runs[1::2])
        delay, tau = _fit_airflow(train)
        coefficients, _ = _fit_polar(train, tau, delay)
        old, new = _replay_mse(valid, self.tau, self.delay, self.coefficients), _replay_mse(valid, tau, delay, coefficients)
        positive = np.all(coefficients[1] + coefficients[3] * duties[[0, -1]] > 0.)
        accepted = bool(new < old - accept_margin and positive)
        if accepted:
            self.coefficients, self.tau, self.delay = coefficients, tau, delay
        return dict(accepted=accepted, old_rmse=np.sqrt(old), new_rmse=np.sqrt(new), tau=tau, delay=delay,
                    coefficients=coefficients)


def _replay_data(runs):
    gusts = np.concatenate([run['gusts'] for run in runs]).astype(float)
    fresh = np.concatenate([run['fresh'] for run in runs])
    steps = np.diff(gusts, axis=1, prepend=gusts[:, :1]) != 0
    last = np.maximum.accumulate(np.where(steps, time, -np.inf), axis=1)[:, pi_ticks]
    return dict(gusts=gusts, fresh=fresh, alpha=np.concatenate([run['alpha'] for run in runs])[fresh],
                lift=np.concatenate([run['lift'] for run in runs])[fresh],
                after=(time[pi_ticks] < last + 1.5)[fresh])


def _features(data, tau, delay):
    b = dt / tau
    command = delayed(data['gusts'], delay)
    start = command[:, :1]
    air = (start + lfilter([0., b], [1., -(1. - b)], command - start, axis=1))[:, pi_ticks][data['fresh']]
    return np.column_stack([data['alpha'], air, air * data['alpha']])


def _fit_polar(data, tau, delay):
    """Ridge on min-max scaled features (bench settings). Second output: mean square error after the fan steps."""
    features = _features(data, tau, delay)
    offset, ranges = features.min(axis=0), np.ptp(features, axis=0)
    scale = np.where(ranges == 0., 1., ranges)
    z = (features - offset) / scale
    centre, lift_mean = z.mean(axis=0), data['lift'].mean()
    zc = z - centre
    beta = np.linalg.solve(zc.T @ zc + polar_ridge_alpha * np.eye(3), zc.T @ (data['lift'] - lift_mean))
    slopes = beta / scale
    coefficients = np.r_[lift_mean - centre @ beta - offset @ slopes, slopes]
    residual = data['lift'] - coefficients[0] - features @ slopes
    mask = data['after'] if data['after'].any() else slice(None)
    return coefficients, float(np.mean(residual[mask]**2))


def _fit_airflow(data):
    tried = {}

    def best_tau(delay):
        result = minimize_scalar(lambda tau: _fit_polar(data, tau, delay)[1], bounds=tau_bounds, method='bounded',
                                 options={'xatol': 1e-3})
        return float(result.fun), float(result.x)

    low, high = fan_delay_bounds
    grid = np.arange(low, high + 1e-9, 5 * fan_delay_step)
    for _ in range(2):
        for delay in np.unique(np.round(grid / dt) * dt):
            if delay not in tried:
                tried[delay] = best_tau(delay)
        centre = min(tried, key=lambda key: tried[key][0])
        grid = np.arange(max(low, centre - 5 * fan_delay_step), min(high, centre + 5 * fan_delay_step) + 1e-9, fan_delay_step)
    delay = min(tried, key=lambda key: tried[key][0])
    return float(delay), tried[delay][1]


def _replay_mse(data, tau, delay, coefficients):
    return float(np.mean((data['lift'] - coefficients[0] - _features(data, tau, delay) @ coefficients[1:])**2))


# %% Search
MODES = {'rt': 'Reinforcement twinning', 'gp': 'Model-free GP', 'fixed_twin': 'GP + fixed twin',
         'adaptive': 'Adaptive twin only', 'random': 'Random search'}


def bounds():
    return np.vstack([feedforward_bounds, search_bounds]) if search_feedforward else search_bounds


def pack(controls):
    controls = np.atleast_2d(controls)
    if search_feedforward:
        return controls
    return np.column_stack([np.full(len(controls), fixed_kappa), np.full(len(controls), fixed_zeta), controls])


def new_candidates(generator):
    lower, upper = bounds().T
    points = generator.uniform(lower, upper, size=(n_candidates, len(lower)))
    points[:4, -2:] = [(lower[-2], lower[-1]), (lower[-2], upper[-1]), (upper[-2], lower[-1]), (upper[-2], upper[-1])]
    for j in range(len(lower)):
        points[4 + 8 * j:8 + 8 * j, j], points[8 + 8 * j:12 + 8 * j, j] = lower[j], upper[j]
    return points


def run_search(mode, seed, verbose=False, trials=None):
    """One search on the simulated bench. All modes share, for a given seed, the initial policies, the candidate sets,
    the gust and sensor noise of every trial, and the twin's gust bank. They differ in the surrogate and twin updates:
        'rt'          b0 + b1 T_k + GP, twin updated, EI          'gp'        GP alone, no twin, EI
        'fixed_twin'  b0 + b1 T_0 + GP, never updated, EI         'adaptive'  T_k alone, updated, lowest T_k
        'random'      uniform random policies, lowest measured cost (reference)
    """
    assert mode in MODES, mode
    trials = n_trials if trials is None else trials
    lower, upper = bounds().T
    uses_twin, updates_twin = mode in ('rt', 'fixed_twin', 'adaptive'), mode in ('rt', 'adaptive')
    generator = np.random.default_rng(7 + seed)
    unit = qmc.LatinHypercube(d=len(lower), seed=7 + seed).random(n_initial - 1)
    baseline = np.r_[fixed_kappa, fixed_zeta, 0., 0.][-len(lower):]
    initial = np.vstack([baseline, lower + unit * (upper - lower)])
    gusts = np.array([random_fan_profile(np.random.default_rng([seed, 13, t])) for t in range(trials)])
    pools = [new_candidates(generator) for _ in range(trials)]
    twin = Twin(seed) if uses_twin else None
    controls, runs, measured, noise_vars, own, bank = [], [], [], [], [], []
    log = dict(recommended=np.zeros(trials, int), twin_history=[], updates=[], ei=np.full(trials, np.nan),
               gp=np.full((trials + 1, 3), np.nan), episode_costs=[])

    def predictor():
        x, y = (np.array(controls) - lower) / (upper - lower), np.array(measured)
        if mode == 'adaptive':
            return lambda points, twin_cost: (np.asarray(twin_cost), np.zeros(len(points))), np.full(3, np.nan)
        noise = np.array(noise_vars)
        scale = np.log if gp_log_cost else np.asarray
        if gp_log_cost:
            y, noise = np.log(y), noise / y**2
        trend = scale(np.array(own)) if uses_twin else np.zeros(len(y))
        predict, hyper = fit_calibrated_gp(x, y, trend, np.full(x.shape[1], initial_length_scale), alpha_gp,
                                           gp_likelihood_steps, noise_floor=float(np.mean(noise)),
                                           length_bounds=gp_length_bounds)

        def mean_std(points, twin_cost):
            a, b, std = predict((points - lower) / (upper - lower),
                                scale(np.asarray(twin_cost)) if uses_twin else np.zeros(len(points)))
            return a + b, std
        return mean_std, hyper

    for trial in range(trials):
        bank_cost = 0.
        if trial < n_initial:
            control = initial[trial]
            if uses_twin:
                bank_cost = twin.costs(pack(control))[0]
        elif mode == 'random':
            control = pools[trial][-1]                  # Uniform draw: the first points of a pool lie on the edges
        else:
            predict, log['gp'][trial] = predictor()
            archive, pool = np.array(controls), pools[trial]
            pool_cost = twin.costs(pack(pool)) if uses_twin else np.zeros(len(pool))
            mean, std = predict(pool, pool_cost)
            if mode == 'adaptive':
                acquisition = -mean
            else:
                improvement = predict(archive, bank)[0].min() - mean
                std = np.maximum(std, 1e-12)
                acquisition = improvement * norm.cdf(improvement / std) + std * norm.pdf(improvement / std)
            tested = np.any(np.all(np.isclose(pool[:, None], archive[None], rtol=0., atol=1e-10), axis=2), axis=1)
            acquisition[tested] = -np.inf
            best = int(np.argmax(acquisition))
            control, bank_cost = pool[best], pool_cost[best]
            log['ei'][trial] = acquisition[best]
        run = rollout(np.repeat(pack(control), n_per_trial, axis=0), np.repeat(gusts[trial:trial + 1], n_per_trial, axis=0),
                      stack_draws([[seed, 20, trial, r] for r in range(n_per_trial)]),
                      slow=np.tile(slow_lift([seed, 21, trial]), (n_per_trial, 1)))
        controls.append(np.array(control)); runs.append(run)
        measured.append(float(trial_cost(run)[0])); noise_vars.append(jackknife_variance(run))
        log['episode_costs'].append(episode_cost(run))
        bank.append(float(bank_cost))
        own.append(float(twin.costs(pack(control), gusts[trial:trial + 1])[0]) if uses_twin else 0.)
        if updates_twin and trial + 1 in update_trials:
            update = twin.update(runs)
            log['updates'].append(dict(trial=trial + 1, **update))
            if update['accepted']:
                bank = twin.costs(pack(controls)).tolist()
                own = twin.costs(pack(controls), gusts[:trial + 1]).tolist()
        if uses_twin:
            log['twin_history'].append(np.r_[twin.coefficients, twin.tau, twin.delay])
        # Policy that the method would deploy if the search stopped here.
        if mode == 'random' or trial == 0:
            log['recommended'][trial] = int(np.argmin(measured))
        else:
            predict, log['gp'][trial + 1] = predictor()
            log['recommended'][trial] = int(np.argmin(predict(np.array(controls), bank)[0]))
        if verbose:
            print(f'Trial {trial + 1:2d}  Kp={control[-2]:6.3f}  Ki={control[-1]:6.2f}  cost={measured[-1]:7.2f}  '
                  f'recommended: trial {log["recommended"][trial] + 1}', flush=True)
            if log['updates'] and log['updates'][-1]['trial'] == trial + 1:
                u = log['updates'][-1]
                print(f'   Twin update: replay RMSE {u["old_rmse"]:.2f} -> {u["new_rmse"]:.2f} gf, tau {u["tau"]:.2f} s, '
                      f'delay {u["delay"]:.2f} s, polar {np.round(u["coefficients"], 2)}, '
                      f'{"accepted" if u["accepted"] else "rejected"}', flush=True)
    log.update(mode=mode, seed=seed, policies=pack(controls), measured=np.array(measured), own=np.array(own),
               bank=np.array(bank), noise_vars=np.array(noise_vars), gusts=gusts, runs=runs, twin=twin)
    log['twin_history'] = np.array(log['twin_history'])
    return log


def configure(**settings):
    """Overwrite module settings, e.g. configure(search_feedforward=True). Used by the worker processes too."""
    for name, value in settings.items():
        assert name in globals(), name
        globals()[name] = value


def best_known(n_samples=600, seed=3):
    """Lowest true cost found by a dense search on the plant itself: the reference line of the plots."""
    lower, upper = bounds().T
    generator = np.random.default_rng(seed)
    points = lower + qmc.LatinHypercube(len(lower), seed=seed).random(n_samples) * (upper - lower)
    costs = true_cost(pack(points), chunk=40)
    for spread in (0.1, 0.04, 0.02):
        best = points[np.argsort(costs)[:10]]
        points = np.vstack([best, np.clip(np.repeat(best, 12, axis=0)
                                          + generator.normal(size=(120, len(lower))) * spread * (upper - lower), lower, upper)])
        costs = true_cost(pack(points), chunk=40)
    return pack(points[np.argmin(costs)])[0], float(costs.min())
