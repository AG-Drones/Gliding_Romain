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

# MPC lift reference with the existing force-PI / mechanical-LQR

Run `run_gliding_mpc_lift_lqr.py`, or execute its `# %%` cells. Settings are at
its top. `run_gliding_mpc_lift.py` remains the ideal-force baseline.

The new launcher uses the same shared simulation with `inner_loop='lqr'`:

1. MPC computes a lift reference in newtons every 0.05 s.
2. `LQRForceTracker.step()` in `lift_lqr.py` reads lift from the polar at the
   current simulated wing angle, then converts reference and measurement to
   gram-force for the existing controller.
3. `CascadedForceController.command()` from `run_gust_rejection.py` computes
   inverse-polar feedforward, force-PI correction and mechanical-LQR feedback.
4. At each 0.005 s model step, at most one integer motor pulse is applied using
   the existing `wing_step()` flexible-wing dynamics.
5. Lift and drag are recomputed from the new wing angle. These achieved forces,
   not the references, advance the virtual drone. Achieved lift also feeds the
   next MPC solve's previous-lift input.

The wing starts trimmed to support the virtual weight. MPC's angle domain is
restricted to the existing controller's 12 degree motor limit; its planning
buffers are retained. The motor-angle estimate is initialized to the actual
trim and advances by exactly the applied pulses.

The existing gust script gained optional arguments for model dt, force-loop
update period and pulse budget and LQR pulse-effort weight. Its original defaults are unchanged. The new
simulation redesigns its LQR gain for one-model-step updates and uses
`PULSE_EFFORT_WEIGHT = 0.25` in `lift_lqr.py`. A nonzero effort weight avoids
aggressive quantized oscillations with the synthetic polar. The original gust
script retains its own default weight. No globals are changed at runtime, and
there is no second implementation of the control law.

## Debugging

Put breakpoints in `LQRForceTracker.step()` or in the reused controller's
`command()`. `DISABLE_JIT=True` enables stepping inside JAX model computations.
The new launcher retains `simulation_history`, `simulation_target` and
`controller`. History includes force references, actual forces, wing angle,
wing rate, motor angle, applied pulses, corrected trim, saturation and force
tracking RMSE. Force histories are in N; the force plots display gram-force.

## Model limits

MPC still predicts an ideal force-tracking inner loop. The plant simulation
now contains the actual LQR and actuator, so differences are real tracking
errors rather than copied references. Prediction buffers help with the tested
case but do not guarantee feasibility for arbitrary inner-loop delay or gusts.
No LQR dynamics have been embedded into the outer optimizer.

The existing interpretation of wing angle as effective AoA is retained. Wing
angle and rate are directly available from the simulated state. Bench deployment
will require the corresponding measurements/estimates and consistent force axes.
The shared polar's current wind-magnitude behavior is also preserved; its
pressure-ratio scaling is currently disabled in the working tree.

## Validation

With the calibrated polar, fixed 35% fan, the existing wind field, 0.05 s MPC
updates, 0.2 s prediction blocks and the 1.2 m/s vertical-speed limit:

- Finishes at x=15.012 m and h=8.698 m in 3.265 s simulated time.
- Lift tracking RMSE is 0.02229 N, approximately 2.27 gram-force.
- All 66 MPC updates converge; maximum vertical-speed magnitude is 1.0065 m/s.
- Original gust-script defaults produce identical histories before and after
  the optional-argument changes in a one-second synthetic regression run.

Run the focused tests with PYTHONPATH set to CODE/SIMULATION:

    python -m pytest CODE/tests/test_mpc_lqr.py CODE/tests/test_lift_mpc.py CODE/tests/test_models.py
