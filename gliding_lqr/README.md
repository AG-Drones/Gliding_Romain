# LQR pitch control under fan gusts

This package runs the same lift-tracking controller in nonlinear simulation or
on the physical testbench, with the fan as a prescribed disturbance and motor
pulses as the only control input. It reuses:

- `gliding_mpc.actuators.WingActuatorDynamics` for the identified flexible-wing
  state `[wing angle, wing rate, motor angle]`;
- `gliding_mpc.actuators.FanArrayDynamics` to estimate the effective airflow
  after a fan-command change;
- `gliding_mpc.aerodynamics.AerodynamicModel` for the calibrated lift table;
- `gliding_lqr.hardware.Rig` for acquisition, homing, pulses and cleanup using
  the original `ENCODER`, `FUNCTIONS`, `LOAD_CELLS`, and `FAN_ARRAY` folders;
- `gliding_lqr.gusts` for fixed or reproducible random fan profiles.

The controller finds the pitch producing the requested lift at the currently
estimated fan duty. The calibrated nonlinear polar therefore supplies gust
feedforward. A discrete LQR regulates the identified wing state around that
trim. One integral-of-measured-lift-error state removes residual steady error;
the complete controller is consequently an LQI.

## Nonlinear simulation

The same controller can be run without opening the hardware. This replaces the
MPC optimizer in `MPCJAX_updated_multiActions.py` while retaining its nonlinear
polar, identified wing dynamics, fan lag, and sequential multi-pulse plant:

```powershell
python run_gliding_lqr_sim.py --repository . --synthetic-polar
python run_gliding_lqr_sim.py --repository . --no-plot --output data_control/lqr_sim.npz
```

Remove `--synthetic-polar` to load the experimental calibration. The default
simulation uses the same 4 Hz LQI, zero initial pitch, 30 g reference, and
`40 -> 45 -> 40 -> 50 -> 40%` testbench gust. The fan is deliberately a
prescribed disturbance; pitch pulses remain the only LQI input. The fan starts
at its first effective duty because the physical `prepare_episode` step lets it
settle before acquisition. Useful overrides are `--duration`, `--frequency`,
`--reference-lift-g`, `--fan-mode random`, `--random-seed`, and
`--initial-pitch-deg`.

## Before opening the hardware

Install the repository requirements in the testbench Python environment. Then
load the calibration, linearize the model and inspect the gain without opening
serial ports:

```powershell
python -m gliding_lqr --repository . --design-only
```

For a dependency/model smoke test that does not load calibration files:

```powershell
python -m gliding_lqr --repository . --synthetic-polar --design-only
```

The design command prints the gain, aerodynamic trim and closed-loop pole
magnitudes. It fails before touching the rig if the requested design lift is
outside the calibrated pitch range or if the linearized system is not
controllable/stable.

## Physical launch

From the repository root:

```powershell
python -m gliding_lqr --repository .
```

The defaults are a 15 s run, 4 Hz decisions, the existing
`40 -> 45 -> 40 -> 50 -> 40%` fan profile, and the existing lift reference.
During the current 15 s experiment that reference remains 30 g. Hardware ports
come from `gliding_lqr.config.RigConfig` and can be overridden:

```powershell
python -m gliding_lqr --repository . --encoder-port /dev/ttyUSB0 --fan-port /dev/ttyUSB1
```

Useful alternatives:

```powershell
# Reproducible random fan gusts
python -m gliding_lqr --repository . --fan-mode random --random-seed 4

# Constant 35 g reference
python -m gliding_lqr --repository . --reference-lift-g 35

# Save without opening plots
python -m gliding_lqr --repository . --no-plot
```

The runner retains the rig's 15 degree normal abort and 19 degree hard stop.
Motor-angle commands are additionally restricted to +/-12 degrees and to 10
pulses per decision. Integration is bounded and conditionally frozen during
saturation. `Rig.close()` is attempted after completion, interruption or an
exception.

Results are written by default to `data_control/lqr`. Every run gets an `.npz`
file containing measurements, references, fan command/effective duty, trim,
pulses and integral state. `config_LQR.json` records the full configuration,
gain, linear model and closed-loop poles.

## Tuning

Settings live in `gliding_lqr/config.py`. Because actuator states are scaled,
the weights are reasonably interpretable:

- increase `lift_error` or `integral_error` for more aggressive rejection;
- increase `pulse_effort` if commands chatter or saturate;
- increase `wing_rate` if the flexible-wing transient is too oscillatory;
- lower `maximum_pulses_per_decision` for a more conservative first bench run.

Run the hardware-free checks with NumPy available:

```powershell
python -B -m unittest discover -s tests -p test_lqr_control.py -v
```
