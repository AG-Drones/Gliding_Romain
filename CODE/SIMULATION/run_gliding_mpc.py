"""Pitch/pulse MPC experiment. Edit the settings, then run this file or its cells."""
# %% Settings
from pathlib import Path
import jax
from gliding_mpc_lib import ObstacleCourse
from gliding_mpc_simulation import run_simulation, plot_history

REPOSITORY = Path(__file__).resolve().parent
USE_SYNTHETIC_POLAR = False
SCENARIO = "obstacles"
COURSE = ObstacleCourse()  # Edit initial speed, route and obstacles here.
FIXED_FAN_DUTY_PERCENT = 35.0
VERBOSE = True
SHOW_PLOTS = True
DISABLE_JIT = False  # True lets the debugger step through model calculations (slow).

# %% Run (results remain available in the debugger/interactive namespace)
jax.config.update("jax_disable_jit", DISABLE_JIT)
simulation_history, simulation_target = run_simulation(
    REPOSITORY, USE_SYNTHETIC_POLAR, scenario=SCENARIO,
    course=COURSE if SCENARIO == "obstacles" else None,
    fixed_fan_duty_percent=FIXED_FAN_DUTY_PERCENT, verbose=VERBOSE,
)

# %% Plot
if SHOW_PLOTS:
    figure = plot_history(simulation_history, simulation_target)
