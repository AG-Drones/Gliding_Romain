# Gliding control experiments

The physical fan-gust/lift-tracking LQR baseline is in `gliding_lqr`. It reuses
the identified wing and calibrated aerodynamic models from `gliding_mpc`, plus
a self-contained adapter for the original flat testbench drivers. See
`gliding_lqr/README.md` for
the hardware-free nonlinear simulation, design-only check, physical launch
command, safety limits and saved data. The simulation entry point is:

```powershell
python run_gliding_lqr_sim.py --repository . --synthetic-polar
```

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

## Scenarios

The original landing scenario remains the default, with its existing target
`(x=15 m, height=7 m)`, initial state `(0, 10, 8, 0)`, cost, and speed-linked fan.
Its stopping event is crossing the target height, not guaranteed target arrival.

The optional **obstacle course** uses the same wing actuator, aerodynamic polar,
point-mass dynamics, JAX scan, and L-BFGS-B solver:

```powershell
python run_gliding_mpc.py --scenario obstacles
python run_gliding_mpc.py --scenario landing
```

For a standalone demonstration without calibration files:

```powershell
python run_gliding_mpc.py --scenario obstacles --synthetic-polar
```

Course settings are in `gliding_mpc/scenarios.py`, in `ObstacleCourse`:

- Initial height 10 m, initial horizontal speed 6 m/s (previously 8 m/s).
- Altitude corridor from 8 to 12 m: +/-2 m relative to the start.
- Four known circular obstacles; a 15 m finish line, not a landing event.
- Smooth, spatially indexed reference waypoints determine which side of each
  obstacle to pass. The MPC tracks the local reference throughout its existing
  1.5 s horizon, including the horizon endpoint. It does not try to reach the
  distant finish at every update. Reference vertical speed is `dh_ref/dx * vx`.
- The path descends gently overall to accommodate drag: this is a finite
  force-driven course, not constant-speed or powered flight.
- Independent, pre-settled fan command of 35%; no velocity-to-duty feedback.
  The wing starts at an AoA giving lift approximately equal to weight. An
  infeasible initial trim produces an explicit error instead of an initial fall.
- Soft penalties for obstacles, corridor walls, vertical speed (1.2 m/s), AoA
  (15 degrees), air-relative flow angle (15 degrees), and implied virtual pitch
  (15 degrees). Limiting height alone would not bound these angles.

```powershell
# Different initial speed; this may require a shorter/easier course.
python run_gliding_mpc.py --scenario obstacles --initial-speed 5.5
# Override independent fan duty.
python run_gliding_mpc.py --scenario obstacles --fixed-fan-duty 40
# Retain the original speed-to-duty coupling explicitly.
python run_gliding_mpc.py --scenario obstacles --relative-fan --synthetic-polar
```

Python configuration also works without changing the old function signatures:

```python
from gliding_mpc import ObstacleCourse
from run_gliding_mpc import run_simulation, plot_history

course = ObstacleCourse(initial_height_m=20.0, initial_speed_m_s=6.0)
history, target = run_simulation(".", scenario="obstacles", course=course)
plot_history(history, target)
```

`reference_points` and obstacle heights are offsets from the initial height.
When changing the obstacle layout, change the reference waypoints too: this is
local trajectory tracking with obstacle penalties, not a global route planner.
Obstacle radii are inflated by the vehicle radius and a safety margin in the MPC.
The simulator checks swept line segments against physical obstacles (including
vehicle radius), terminates on collision/corridor exit/angle or vertical-speed
violation/loss of forward motion, and records `history["outcome"]`. The default
soft-constrained optimizer does **not** guarantee safety for arbitrary courses
or disturbances. A timeout is not reported as a finish.

The obstacle experiment retains the **direct-AoA point-mass approximation**:
`wing_state[0]` is physical rig AoA, not inertial aircraft pitch. The plotted
virtual pitch is inferred as `alpha + gamma_air`; no pitch rigid-body dynamics
have been added. Fixing fan duty fixes the force-table speed input only. Virtual
force directions still follow the air-relative velocity; this is NOT a fully
velocity-independent aerodynamic model or a full free-flight equivalence.

Small spatial/time-dependent wind-vector disturbances are enabled in course
mode. The controller is given the current wind sample (ideal sensing) and holds
it constant over its horizon; it is not given future wind samples. With fixed
fan duty these disturbances change virtual force directions, not the imposed
force-table speed. Fan-command gusts/real airflow measurements can be added
separately for the physical experiment.

Plots show obstacles and clearance margins, the local reference, actual
trajectory, rig AoA/flow angle/implied pitch, velocities, and fan duty. Use
`--no-plot` for headless runs and `--verbose` for per-MPC timings (the first call
includes JAX compilation; later solves are synchronized before timing).

Tests:

```powershell
python -m pytest tests/test_models.py tests/test_obstacle_course.py
```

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
