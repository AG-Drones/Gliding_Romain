"""Lift-tracking LQR/LQI controller for simulation and the physical rig."""

from .config import (
    LQRControlConfig,
    LQRExperimentConfig,
    LQRModelConfig,
    LQRWeights,
    RigConfig,
)
from .controller import LiftLQIController, LQRCommand
from .model import AerodynamicTrimMap, LQRDesign, design_lqi
from .simulation import (
    LQRSimulationResult,
    plot_simulation,
    run_simulation,
    save_simulation,
)

__all__ = [
    "AerodynamicTrimMap",
    "LiftLQIController",
    "LQRCommand",
    "LQRControlConfig",
    "LQRDesign",
    "LQRExperimentConfig",
    "LQRModelConfig",
    "LQRSimulationResult",
    "LQRWeights",
    "RigConfig",
    "design_lqi",
    "plot_simulation",
    "run_simulation",
    "save_simulation",
]
