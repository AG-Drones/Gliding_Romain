# Gliding MPC refactor

This directory contains a small refactor of
`MPCJAX_updated_multiActions.py`. The original script is not modified.

The code is split by responsibility:

- `gliding_mpc/aerodynamics.py`: calibrated lift/drag table and interpolation;
- `gliding_mpc/actuators.py`: identified wing dynamics and fan-array lag;
- `gliding_mpc/drone_dynamics.py`: 2-D point-mass glider equations;
- `gliding_mpc/mpc.py`: JAX MPC rollout and bounded solver;
- `gliding_mpc/config.py`: parameters and weights;
- `run_gliding_mpc.py`: closed-loop wiring, wind disturbance and plotting.

The main change from lift tracking is deliberate: the MPC optimizes only the
wing pulse counts. Fan duty is computed from the total predicted air-relative
speed, including its vertical component. The fan remains horizontal because
the rig reproduces equivalent speed and angle of attack rather than the two
velocity components independently.

The default conversion between airspeed and duty is the linear endpoint map
`5-15 m/s -> 30-50%` inferred from the operating ranges in the draft. Replace
it with the measured inverse fan calibration before using the physical rig.

The virtual drone state is

```text
[horizontal position, height, horizontal velocity, vertical velocity]
```

and is advanced from measured or interpolated lift and drag. Lift and drag
loaded from the original calibration are converted from gram-force to newtons.

## Running

Install the packages listed in `requirements.txt` in the same environment used
for the existing JAX MPC, then run with the experimental calibration:

```powershell
python run_gliding_mpc.py --repository "C:\Users\poletti\VKI_VARIABLE_PITCH_AIRFOIL_main\VKI_VARIABLE_PITCH_AIRFOIL"
```

For a quick software-only check that does not load the calibration files:

```powershell
python run_gliding_mpc.py --synthetic-polar
```

The default virtual mass, initial condition, target and MPC weights are
starting values, not identified experimental parameters. They are isolated in
`gliding_mpc/config.py` and `run_gliding_mpc.py` so they can be replaced without
changing the models or controller.
