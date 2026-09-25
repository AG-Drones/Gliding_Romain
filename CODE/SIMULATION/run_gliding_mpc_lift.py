"""Lift-input MPC experiment. Edit settings and run this file or its cells.

The inner force controller is ideal for now; no RL policy or wing actuator is
simulated. All lift/drag references and logged forces are in newtons.
"""
# %% Settings
from pathlib import Path
import jax
from gliding_mpc_lib import ObstacleCourse, SimulationParameters
from gliding_mpc_lib.mpc_lift import LiftMPCParameters
from gliding_mpc_lift_simulation import run_simulation, plot_lift_history

REPOSITORY = Path(__file__).resolve().parent
USE_SYNTHETIC_POLAR = False
SCENARIO = "obstacles"
COURSE = ObstacleCourse()#height_weight=0,vertical_speed_weight=0)
FIXED_FAN_DUTY_PERCENT = 35.0
SIMULATION = SimulationParameters(control_interval_s=0.01)#control_interval_s=0.01)
MPC_PARAMETERS = LiftMPCParameters(planning_interval_s=0.2)  # Prediction controls remain coarse.
VERBOSE = True
SHOW_PLOTS = True
DISABLE_JIT = False  # True lets the debugger step through model calculations (slow).

# %% Run (controller, histories and target remain visible in the debugger)
jax.config.update("jax_disable_jit", DISABLE_JIT)
simulation_history, simulation_target, controller = run_simulation(
    REPOSITORY, USE_SYNTHETIC_POLAR, scenario=SCENARIO,
    course=COURSE if SCENARIO == "obstacles" else None,
    fixed_fan_duty_percent=FIXED_FAN_DUTY_PERCENT,
    simulation=SIMULATION, parameters=MPC_PARAMETERS, verbose=VERBOSE,
)

# %% Plot
if SHOW_PLOTS:
    trajectory_figure, force_figure = plot_lift_history(simulation_history, simulation_target)
