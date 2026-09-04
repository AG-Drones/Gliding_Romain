# Lift tracking with observation history

`DQN_gliding.py` runs the physical experiment using the existing calibration,
load-cell acquisition, lift reference and stepper interface. It does not call
an MPC solver. The components are split by responsibility:

| File | Responsibility |
| --- | --- |
| `DQN_gliding.py` | Episode loop, actions/rewards, training orchestration and entry point |
| `config.py` | Observation, experiment, agent and hardware settings |
| `gusts.py` | Fixed or randomly generated fan schedules for each episode |
| `observations.py` | Per-frame normalization, history padding and stacking |
| `replay.py` | Complete observation transitions and Bellman target |
| `agent.py` | Q-network, DQN updates and checkpoint loading/saving |
| `hardware.py` | Calibration, serial ports, parallel acquisition, motor and fan commands |
| `results.py` | Per-run logs, summaries, saving and plots |

Copy the entire `gliding_rl` directory into the original rig project and run
from that project's root, using its existing Python environment:

```bash
python -m gliding_rl.DQN_gliding
```

Direct execution with `python gliding_rl/DQN_gliding.py` also works from that
root. The original `ENCODER`, `STEP_MOTOR`, `LOAD_CELLS`, `FAN_ARRAY`,
`FUNCTIONS`, `MPC.UTILS.utils` and `MPC.reference_lift` modules are still needed,
as are their calibration files. Relative data paths remain relative to the
working directory; edit them in `RigConfig` if necessary. Importing the runner,
observation, replay or hardware modules does not open serial ports. PyTorch is
required only for the agent; the existing rig drivers also need their original
dependencies (including pyserial, JAX, joblib and matplotlib).

## Observation history

Edit these switches at the top of `config.py` before starting a run:

```python
H = 8
INCLUDE_FAN_DUTY = False
NB_CONTROL_ACTIONS = 1
```

Each frame is `[lift error, reference lift, pitch, pitch rate]`. There is no
previous motor command, pulse count or motor-angle estimate in the observation.
`H` includes the current frame, and the input order is
`[current frame, previous frame, ..., oldest frame]`. The default network and
replay input dimension is `4 * H = 32`; it is derived automatically. `H = 1`
disables history without changing any other code.

History restarts independently for every episode and physical repetition.
Until enough samples are available, the first frame is repeated to fill the
window. Policy inputs and both sides of replay transitions use independent
copies of the complete stack, so later measurements cannot modify stored data.
Invalid lift/observation samples are excluded and reset history rather than
creating transitions across a measurement gap. Pitch-limit checks use the
current physical pitch, independently of historical frames and normalization.

Set `INCLUDE_FAN_DUTY = True` to append applied fan PWM to each frame, giving
`5 * H` network inputs. PWM is a known command, not measured airspeed. These
observations are available with either one or two controlled actuators.

Scaling bounds are in `ObservationConfig`: lift error -70 to 70, reference lift
0 to 250 (in the calibration's lift units), pitch -15 to 15 degrees, and pitch
rate -50 to 50 degrees/s. Optional PWM uses 40 to 50%. Values are normalized to
these ranges without clipping excursions. Angles are supplied in radians.

## Experiment settings

- `NB_CONTROL_ACTIONS = 1` is the default. The agent chooses one of seven
  signed pulse counts: `-10, -7, -5, 0, +5, +7, +10`. The existing Arduino
  direction convention is preserved.
- With `FAN_GUST_MODE = "profile"` (the default in `config.py`), fan duty comes
  from `ControlConfig.fan_reference + fan_profile`, independently of policy
  actions and random exploration. The existing profile is:

  | Episode time (s) | Fan PWM (%) |
  | --- | --- |
  | 0–3 | 40 |
  | 3–6 | 45 |
  | 6–9 | 40 |
  | 9–12 | 50 |
  | 12–15 | 40 |

  Profile entries are `(start_time_seconds, offset_percentage_points)` in
  increasing time order. Commands are rounded and clipped to `fan_min, fan_max`.
  The same profile restarts each repetition. Changes take effect on the first
  loop iteration after each threshold; blocking sensor reads or motor commands
  can delay them. Fan duty stays fixed during each load-cell acquisition.
- For a constant-flow baseline, keep `FAN_GUST_MODE = "profile"` and set
  `ControlConfig.fan_profile = ((0.0, 0.0),)`
  in the dataclass definition (or pass that value when constructing it).
- `L_ref_jax` / `L_ref_np` continue to provide the lift reference.
- Set `NB_CONTROL_ACTIONS = 2` to restore joint pitch/fan control. This bypasses
  both gust modes and restores the original 35 actions, including fan
  levels 40, 42, 44, 46 and 48%. Create a fresh agent/replay buffer when changing
  modes; checkpoints from the other mode have a different output size.

The reward penalises lift error, changes in motor direction, and proximity to pitch bounds.
The motor-direction penalty is symmetric and belongs to the action whose
response is being measured. In pitch-only mode the fan-change penalty is zero.
The `rew2` and `rew3` logs contain the actual weighted action-change costs.
The fan history remains in column 1 of `ucontrol_RL.npy`.

The loop acquires a final observation to close the last action's replay
transition. A duration cutoff is treated as truncation of continuing tracking
(it still bootstraps); a measured pitch-limit stop is terminal. Repetitions
replay the first run's actions but measure and stack their own observations.

## Random fan gusts

Select the new option at the top of `config.py`:

```python
FAN_GUST_MODE = "random"  # Change back to "profile" for the existing step sequence
```

Random mode generates a piecewise-constant fan command schedule once per episode.
It starts at `fan_reference`, waits a random interval, then samples a random
offset and holds it for another random interval. Both draws use uniform
distributions. These settings are in `ControlConfig`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `random_fan_offset_bounds` | `(0.0, 10.0)` | Offset from `fan_reference`, in PWM percentage points |
| `random_fan_hold_s` | `(1.0, 3.0)` | Initial waiting time and subsequent hold durations, in seconds |
| `random_fan_seed` | `None` | Fresh randomness each experiment; use an integer to reproduce a sequence |

With the defaults, commands range from 40 to 50% PWM. Commands are rounded to
integer PWM and clipped to `fan_min, fan_max`; consecutive draws can therefore
give the same duty. To allow positive and negative offsets, choose a suitable
reference within those bounds and change the offset range, for example 45%
with `(-5.0, 5.0)`.

Every episode gets a new realization, while repetitions within that episode
share the same schedule. An integer seed reproduces the sequence of distinct
episode schedules, independently of policy exploration and early stops. The
schedule uses its own random-number generator and is never resampled by the
control loop. After the scheduled episode duration, its last value is held if
a repetition needs extra time to finish. Sensor and motor blocking can delay
when scheduled changes are actually applied, as with the fixed profile.

## Checkpoints and results

`AgentConfig` controls training, loading, saving and the checkpoint path. The
default checkpoint is `dqn_checkpoint.pt`. It records both networks together
with H, feature names, scaling and the action table. Loading rejects mismatched
settings, even when two configurations happen to have the same input dimension.
Old single-frame weight files are incompatible; start a fresh agent for this
observation definition. Checkpoints contain weights, not replay or optimizer
state. The best checkpoint is saved before training on the episode so it
contains the policy that produced that episode's score.

The original measurement/control/reward filenames are retained under
`ExperimentConfig.output_folder`. `observations_RL.npy` additionally records the
actual stacked inputs of the first run of each episode, and `config_RL.json`
records the experiment settings, feature order and the generated schedule for
each episode under `episode_fan_profiles` (times in seconds, offsets in PWM
percentage points). This also preserves random schedules when no seed was set.
Applied fan duty remains logged in `ucontrol_RL.npy`. `dqncontrol_RL.npy` now holds
dictionaries of network weights and metadata, rather than pickled agent objects.
Results average repeated measurement logs over their common sample prefix;
replay transitions always remain separate physical trajectories.

## Algorithm choice

Keep the current DQN as a first baseline because there are only seven discrete
motor commands. A useful next comparison is
[Double DQN](https://arxiv.org/abs/1509.06461), which separates action selection
from target evaluation to reduce Q-value overestimation. This change retains
the existing replay data format and motor interface; it is not implemented here.

If the policy instead requests a continuous pitch setpoint or angular rate,
compare [SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html) and
[TD3](https://spinningup.openai.com/en/latest/algorithms/td3.html), with a lower
level controller converting that request to bounded integer motor pulses.
Both reuse replay data. Neither is automatically better for the current small
discrete action table, and simply rounding a continuous policy to seven commands
introduces action quantisation that its critic must learn.

For a first comparison, use the same lift reference and fan profile for each
policy, and compare tracking error and pitch-limit stops on greedy episodes.
The current exploration schedule and DQN optimiser are retained. The Bellman
target now honours terminal flags from pitch-limit stops.

## Software verification

From the workspace root, with NumPy available:

```powershell
python -B -m unittest discover -s tests -p test_rl_pitch_control.py -v
```

These checks import the components normally and run the real episode loop
against a mock rig and clock. They cover H=1/3/8, feature selection, frame order,
padding, reset between episodes/repetitions, replay alignment, both gust modes,
random-seed reproducibility, sharing gusts between repetitions, fan bounds,
pitch-limit stops, filtering and saving. The network/training/checkpoint test
runs when PyTorch is installed and is explicitly skipped otherwise. No test
opens a physical rig or verifies its acquisition timing.
