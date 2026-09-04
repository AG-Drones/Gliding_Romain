# Pitch-only lift-tracking experiment

`DQN_gliding.py` controls the physical rig using the existing calibration,
load-cell acquisition, lift reference and stepper interface. It does not call
an MPC solver. Run it in the original rig environment: its `ENCODER`,
`STEP_MOTOR`, `LOAD_CELLS`, `FAN_ARRAY`, `FUNCTIONS` and `MPC.reference_lift`
imports and relative calibration paths still refer to that environment.

## Experiment settings

- `NB_CONTROL_ACTIONS = 1` is the default. The agent chooses one of seven
  signed pulse counts: `-10, -7, -5, 0, +5, +7, +10`. The existing Arduino
  direction convention is preserved.
- Fan duty comes from `U_ref + FAN_DISTURBANCE_PROFILE`, independently of
  policy actions and random exploration. The default profile is:

  | Episode time (s) | Fan PWM (%) |
  | --- | --- |
  | 0–3 | 40 |
  | 3–6 | 45 |
  | 6–9 | 40 |
  | 9–12 | 50 |
  | 12–15 | 40 |

  Profile entries are `(start_time_seconds, offset_percentage_points)` in
  increasing time order. Commands are rounded and clipped to `U_min, U_max`.
  The same profile restarts each repetition. Changes take effect on the first
  loop iteration after each threshold; blocking sensor reads or motor commands
  can delay them. Fan duty stays fixed during each load-cell acquisition.
- For a constant-flow baseline, set `FAN_DISTURBANCE_PROFILE = ((0.0, 0.0),)`.
- `L_ref_jax` / `L_ref_np` continue to provide the lift reference.
- Set `NB_CONTROL_ACTIONS = 2` to restore joint pitch/fan control. This bypasses
  the disturbance profile and restores the original 35 actions, including fan
  levels 40, 42, 44, 46 and 48%. Create a fresh agent/replay buffer when changing
  modes; checkpoints from the other mode have a different output size.

The observation remains `[lift error, applied fan PWM, pitch, pitch rate]`.
Fan PWM is a known command, not a measurement of instantaneous flow. The reward
penalises lift error, changes in motor direction, and proximity to pitch bounds.
The motor-direction penalty is symmetric and belongs to the action whose
response is being measured. In pitch-only mode the fan-change penalty is zero.
The `rew2` and `rew3` logs contain the actual weighted action-change costs.
The fan history remains in column 1 of `ucontrol_RL.npy`.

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
python -m unittest discover -s tests -p test_rl_pitch_control.py -v
```

These checks execute configuration, action decoding, reward/replay bookkeeping
and the target expression without importing the hardware runner. They do not
exercise PyTorch optimisation, acquisition timing or the physical rig.
