"""Offline full-course plan; flat cells for debugging, no closed-loop changes."""
# %% Settings — same nominal plant and limits as run_gliding_mpc_lift_lqr.py
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from gliding_mpc_lib import (AerodynamicModel, DroneDynamics, DroneParameters,
    FanArrayDynamics, FanParameters, SimulationParameters, ObstacleCourse)
from gliding_mpc_lib.mpc_lift import GlidingLiftMPC, LiftMPCParameters
from nominal_lift_plan import plan_full_course, plot_nominal_plan

REPOSITORY = Path(__file__).resolve().parent
COURSE = ObstacleCourse(vertical_speed_weight=0, maximum_vertical_speed_m_s=1.2)
SIMULATION = SimulationParameters(control_interval_s=0.05)
MPC_PARAMETERS = LiftMPCParameters(planning_interval_s=0.2)
USE_SYNTHETIC_POLAR = False
ARRIVAL_TIMES_S = (3., 4., 5.)
SHOW_PLOTS = True
INITIAL_STATE = jnp.array([0., COURSE.initial_height_m, COURSE.initial_speed_m_s, 0.])
TARGET_STATE = jnp.array([COURSE.finish_x_m,
    COURSE.initial_height_m+COURSE.reference_points[-1][1], 0., 0.])

# %% Build and plan: wind is zero throughout this offline optimization
polar = (AerodynamicModel.synthetic() if USE_SYNTHETIC_POLAR else
         AerodynamicModel.from_repository(REPOSITORY))
controller = GlidingLiftMPC(DroneDynamics(DroneParameters(), SIMULATION),
    FanArrayDynamics(FanParameters(), SIMULATION), polar, SIMULATION,
    course=COURSE, parameters=MPC_PARAMETERS, maximum_alpha_rad=np.deg2rad(12.),
    fixed_fan_duty_percent=35.)
nominal_plan = plan_full_course(controller, INITIAL_STATE, TARGET_STATE, ARRIVAL_TIMES_S)
output = REPOSITORY / ('nominal_lift_plan.npz' if nominal_plan.feasible else
                       'nominal_lift_candidate.npz')
nominal_plan.save(output)
print(f'Saved {output}')
if not nominal_plan.feasible:
    print('No feasible full-course plan found. This is not proof of unreachability.')

# %% Inspect
if SHOW_PLOTS:
    import matplotlib.pyplot as plt
    figure = plot_nominal_plan(nominal_plan, COURSE)
    plt.show()
