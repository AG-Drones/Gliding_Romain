# Offline full-course nominal lift plan

Run `run_gliding_nominal_lift.py`, or execute its cells. Settings at the top
include initial state, course, polar selection, and candidate arrival times.
The existing MPC and LQR launchers retain their current behavior. This new
script does not run the LQR or automatically replace its MPC reference.

The planner reuses the existing lift MPC polar branch, fixed fan, zero-wind
point-mass dynamics, 0.005 s integration, and hard safety constraints including
their existing buffers. Lift is constant within each 0.2 s planning block.
It adds positive forward speed and a terminal finish-line constraint. As in
the simulation, success means reaching x >= finish_x; final altitude and
vertical speed are cost preferences. Intermediate waypoints are not tracked.
The cost rewards terminal forward speed and penalizes terminal altitude error,
vertical speed and lift changes. No wind preview or wing dynamics are added.

For each fixed duration it uses the existing SLSQP solver and fallback seeds.
It selects the feasible candidate with the highest terminal forward speed.
This is a local optimization over a small set of durations, not a global
reachability proof. Infeasible results are explicitly labelled and saved as
`nominal_lift_candidate.npz`, never as a newly generated feasible reference.
A prior successful `nominal_lift_plan.npz` is not deleted on a failed run;
use the output path printed by the current run.

`nominal_lift_plan.npz` contains time_s and states (including the initial state),
plus lift_n, drag_n and alpha_rad for each following integration interval.
It also records feasible, constraint_violation and solver_converged separately.
Controls are rechecked in double precision after the solver returns.

Validation with the current calibrated polar, initial state [0, 10, 6, 0],
35% fan and the LQR launcher's 1.2 m/s vertical-speed limit:

| Duration | Feasible | Final x | Final horizontal speed |
| --- | --- | --- | --- |
| 3 s | No | 14.913 m | 2.780 m/s |
| 4 s | Yes | 16.823 m | 1.342 m/s |
| 5 s | Yes | 17.410 m | 0.001 m/s |

The selected 4 s plan satisfies the nominal constraints. These results apply
to ideal force tracking only; following it with LQR under gusts is a separate
closed-loop validation. A feasible nominal plan does not guarantee robustness.
