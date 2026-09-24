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

## Results and diagnostics

The script retains `simulation_history`, `simulation_target` and `controller` in
its namespace. Force histories, lift/drag plans, and references are all in N.
The plots show the trajectory and requested versus delivered lift and drag.
The equivalent angle is inferred from the polar, not a simulated wing motion.

Solver iteration count, projected-gradient error and line-search failure are
recorded at every MPC update. A finite solution is applied even if it reaches
the iteration cap; numerical finiteness does not mean solver convergence.

Validation with the current calibrated polar and current gusts:

- Lift MPC reaches the finish: x approximately 15.01 m, height 8.70 m.
- The original pitch controller still reaches the finish: x approximately
  15.02 m, height 8.73 m. Its model and loop were moved without changing their
  behavior to the importable module.
- The synthetic lift case reaches a vertical-speed limit at x approximately
  5.63 m; completion is not guaranteed by the soft safety costs.
- Some calibrated solves reach the iteration cap or report line-search failure.
  These remain visible in the logs; reaching the finish is not evidence that
  every intermediate solve reached its convergence tolerance.

Focused tests (set PYTHONPATH to CODE/SIMULATION from the repository root):

    python -m pytest CODE/tests/test_lift_mpc.py CODE/tests/test_models.py
