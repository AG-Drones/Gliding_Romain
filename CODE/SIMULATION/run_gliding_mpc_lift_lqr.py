"""MPC lift reference -> force-PI / mechanical-LQR -> wing -> measured forces.

Edit settings and run the cells. The ideal-lift launcher remains available as
run_gliding_mpc_lift.py. No hardware is accessed by this script.
"""
# %% Settings
from pathlib import Path
import jax
from gliding_mpc_lib import ObstacleCourse, SimulationParameters
from gliding_mpc_lib.mpc_lift import LiftMPCParameters
from gliding_mpc_lift_simulation import run_simulation, plot_lift_history

REPOSITORY = Path(__file__).resolve().parent
USE_SYNTHETIC_POLAR = False
COURSE = ObstacleCourse(vertical_speed_weight=0, maximum_vertical_speed_m_s=1.2)
SIMULATION = SimulationParameters(control_interval_s=0.05)
MPC_PARAMETERS = LiftMPCParameters(planning_interval_s=0.2)
FIXED_FAN_DUTY_PERCENT = 40.0
SHOW_PLOTS = True
VERBOSE = True
DISABLE_JIT = False

# %% Run
jax.config.update('jax_disable_jit',DISABLE_JIT)
simulation_history, simulation_target, controller = run_simulation(
    REPOSITORY, USE_SYNTHETIC_POLAR, course=COURSE, simulation=SIMULATION,
    parameters=MPC_PARAMETERS, fixed_fan_duty_percent=FIXED_FAN_DUTY_PERCENT,
    inner_loop='lqr', verbose=VERBOSE)

# %% Plot
if SHOW_PLOTS:
    trajectory_figure, force_figure = plot_lift_history(simulation_history,simulation_target)
