## Wind behavior update

The lift MPC solve now always predicts zero wind. Measured drone state and
previous achieved lift still provide feedback, but no gust sample is supplied
as a future disturbance. The LQR plant continues to receive the actual wind.

`forces_in_wind` now changes the polar lookup duty using the facility's linear
speed calibration:

    effective_duty = nominal_duty + 2 * (relative_speed - nominal_fan_speed)

The coefficient is computed from FanParameters (2 percentage points per m/s
with the defaults). Thus a 1 m/s horizontal tailwind maps 35% to 33%, and a
1 m/s headwind maps it to 37%. Actual fan command and lag state are unchanged.
Lift and drag are both read at this effective duty. No additional speed-squared
scaling is applied. Lookup duty is clipped to measured table coverage (30–50%
for the current polar); the model does not extrapolate to zero-flow physics.

In LQR mode, `effective_polar_duty` is logged and shown alongside nominal duty.
The LQR still receives only measured force and mechanical state, not wind.

The course results below predate this change. With the unchanged LQR gains and
the current gusts, the updated model stops at `infeasible_plan` at x=4.66 m,
h=9.79 m (0.85 s). Nominal fan duty stays 35%, while effective lookup duty falls
to approximately 32.57%. Lift tracking RMSE is 0.0605 N. Completion of the
previous course is therefore not validated with the new unmeasured force gusts.

# Lift-input MPC experiment

Run `run_gliding_mpc_lift.py` directly, or execute its `# %%` cells in an IDE.
Edit its settings at the top: repository, synthetic/calibrated polar, scenario,
course, fixed fan duty, simulation timing, solver parameters, plotting and JIT.
`DISABLE_JIT = True` supports stepping into model computations but is slow.
There is no argument parser or main guard in either launch script. Command-line
flags have been replaced by these editable settings. Import reusable functions
from `gliding_mpc_simulation` (pitch) or `gliding_mpc_lift_simulation` (lift),
not from the launch scripts, which run immediately when executed/imported.

## Prediction and control

`gliding_mpc_lib/mpc_lift.py` implements a separate `GlidingLiftMPC`. Its decision
vector contains lift references in **newtons**, held over each control interval.
It predicts the virtual point-mass drone directly from lift and drag. There are
no wing actuator states or motor pulse decisions. The independent fan is assumed
settled at its specified duty throughout the run.

Drag is obtained from the polar at the equivalent angle of attack for the chosen
lift. A connected, strictly increasing lift-versus-angle branch is selected at
initialization, preferring one that contains level-flight lift at low absolute
angle. Post-stall/reversing branches are not sorted together. Lift is bounded by
that branch, and the equivalent angle also enters the existing safety costs.
The branch endpoints can be inspected through `controller.alpha_branch`.

The current inner controller is **ideal and instantaneous**: it delivers the
requested lift whenever feasible, otherwise saturating at the current bounds.
This is an outer-controller baseline, not an RL controller or a simulation of
pitch-actuator tracking. Replacing that ideal step with an RL-controlled wing
requires feeding achieved/measured forces to the virtual drone and accounting
for tracking limitations in prediction.

The code uses the current shared `forces_in_wind` implementation. In the present
working tree its dynamic-pressure scaling is commented out, so wind affects
force direction but does not change the force magnitudes at a fixed angle. This
user change is preserved in both versions. Restoring scaling in the shared model
will also change the new controller's wind-dependent bounds and force mapping.

## Target-based constrained solver

The lift controller uses the scalar `course.target_cost(state, target)` for both
stage and terminal objectives. Intermediate waypoints do not enter its costs;
they still define the course finish and the reference drawn on legacy plots.

The lift solver is now SciPy SLSQP with JAX derivatives, locally enabled double
precision, lift divided by vehicle weight, and a constant objective scaling.
The original pitch MPC keeps its existing solver and model.

Predicted constraints enforce corridor clearance, swept segment-to-obstacle
clearance, effective angle of attack, implied pitch, flow angle and vertical
speed. The existing safety costs are retained, but are no longer the only
mechanism limiting these quantities. Default planning buffers are 0.2 m/s in
vertical speed and 2 degrees in angle. These buffers protect against modest
changes in the measured wind during a held command; they are not a formal
robustness guarantee for arbitrary gusts.

If the warm start gives an infeasible solution, alternative level/climb/descent
initial guesses are tried. No intermediate reference path is supplied. A
remaining infeasible result produces `infeasible_plan` and is not applied.
Feasible iteration-limited solutions may still be used, with convergence flagged
separately. No physical stopping threshold has been disabled.

The launch script explicitly sets the original 1.2 m/s vertical-speed limit.
The planner therefore limits predicted speed to 1.0 m/s. Increasing the physical
limit to 12 m/s permits aggressive maneuvers that can consume the unpowered
vehicle's forward speed before the finish.

## Results and diagnostics

The script retains `simulation_history`, `simulation_target` and `controller`.
Force histories and references remain in newtons. The equivalent angle is
inferred from the polar, not a simulated actuator motion.

`mpc_converged` reports SLSQP success. The legacy `mpc_error` field now reports
maximum normalized constraint violation, not the old projected-gradient norm.
Iteration count and line-search failure are also recorded. The solver tolerance
is SLSQP's stopping tolerance on the scaled problem.

Validation with the calibrated polar, current gusts, no intermediate path
tracking, zero target-velocity weight and a 0.2 s control interval:

- Reaches x=15.0008 m, height 8.7240 m at 3.36 s.
- All 17 selected MPC solutions converge.
- Maximum actual vertical-speed magnitude is 0.9996 m/s.
- With 0.01 s replanning and the same 0.2 s prediction-control spacing, the
  vehicle reaches x=15.0008 m, height 8.7421 m at 3.205 s. All 321 solves
  converge; maximum vertical-speed magnitude is 0.9506 m/s. The run takes about
  90 s wall time, so this verifies simulated behavior, not real-time execution.
- With a 12 m/s speed limit, a separate trial loses forward motion at x=14.63 m;
  merely increasing limits does not solve the flight-planning problem.

The simulator's `finished` event still means crossing the finish x-coordinate,
not matching every component of the target state. The tested final horizontal
speed is about 3.28 m/s, rather than the nominal target's 6 m/s.

Replanning and prediction-control spacing are now independent.
`SimulationParameters.control_interval_s` sets how often MPC runs.
`LiftMPCParameters.planning_interval_s` defaults to 0.2 s and sets the minimum
spacing of the predicted lift commands. The actual spacing is the larger of
these two intervals. Both must align with the model time step. Thus 0.01 s
replanning still uses 8 decisions over 1.5 s, rather than 150. Warm starts shift
by the elapsed fraction of a prediction block. This reduces optimization size,
but solve times can still exceed 0.01 s; this is not a demonstrated real-time
100 Hz controller.

Focused tests (set PYTHONPATH to CODE/SIMULATION from the repository root):

    python -m pytest CODE/tests/test_lift_mpc.py CODE/tests/test_models.py
