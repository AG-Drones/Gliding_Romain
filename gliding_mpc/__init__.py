"""Small hardware-in-the-loop MPC package for the gliding experiment."""

from .actuators import FanArrayDynamics, WingActuatorDynamics
from .aerodynamics import AerodynamicModel
from .config import (
    DroneParameters,
    FanParameters,
    MPCParameters,
    MPCWeights,
    SimulationParameters,
    TargetState,
    WingParameters,
)
from .drone_dynamics import DroneDynamics
from .mpc import GlidingMPC
from .scenarios import Obstacle, ObstacleCourse

__all__ = [
    "AerodynamicModel",
    "DroneDynamics",
    "DroneParameters",
    "FanArrayDynamics",
    "FanParameters",
    "GlidingMPC",
    "MPCParameters",
    "MPCWeights",
    "Obstacle",
    "ObstacleCourse",
    "SimulationParameters",
    "TargetState",
    "WingActuatorDynamics",
    "WingParameters",
]
