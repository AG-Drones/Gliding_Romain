"""Construct the LQR from the models shared with ``gliding_mpc``."""

from dataclasses import replace
from math import isclose, tau
from pathlib import Path
import os
import sys

from .config import LQRExperimentConfig
from .controller import FanStateEstimator, LiftLQIController
from .model import AerodynamicTrimMap, design_lqi


def add_testbench_import_paths(repository_root):
    """Expose either the packaged or original flat rig-driver layout."""
    root = Path(repository_root).resolve()
    for candidate in (root, root / "gliding_rl", root / "MPC"):
        if candidate.exists() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    return root


def resolve_rig_config(config, repository_root):
    """Make calibration paths independent of the process working directory."""
    root = Path(repository_root).resolve()
    zero_candidates = (
        root / "gliding_rl" / "ZERO_ENCODER" / "zeroEncoder.npy",
        root / "ZERO_ENCODER" / "zeroEncoder.npy",
    )
    zero_encoder = next(
        (candidate for candidate in zero_candidates if candidate.exists()),
        zero_candidates[0],
    )
    return replace(
        config,
        weight_folder=str(
            root / "calibration_data" / "weight_output" / "CALIBRATION_{calibration}"
        ),
        # Rig.start() passes this value to legacy code that concatenates the
        # filename directly, so retain an explicit trailing separator.
        polar_folder=(
            str(root / "calibration_data" / "polar_{calibration}") + os.sep
        ),
        zero_encoder_path=str(zero_encoder),
    )


def build_lqr(repository_root, config: LQRExperimentConfig, *, synthetic_polar=False):
    """Return controller, fan estimator and shared MPC model objects."""
    root = add_testbench_import_paths(repository_root)
    # Import lazily so configuration and controller tests need only NumPy.
    from gliding_mpc import (
        AerodynamicModel,
        FanArrayDynamics,
        FanParameters,
        SimulationParameters,
        WingActuatorDynamics,
        WingParameters,
    )

    simulation = SimulationParameters(
        final_time_s=config.duration_s,
        model_dt_s=config.model.model_dt_s,
        control_interval_s=config.decision_period,
        horizon_s=config.decision_period,
    )
    wing = WingActuatorDynamics(WingParameters(), simulation)
    rig_step_rad = tau / config.rig.motor_resolution
    if not isclose(
        wing.parameters.motor_step_rad, rig_step_rad, rel_tol=0.0, abs_tol=1.0e-12
    ):
        raise ValueError(
            "Wing model motor step does not match RigConfig.motor_resolution"
        )
    fan = FanArrayDynamics(FanParameters(), simulation)
    aerodynamics = (
        AerodynamicModel.synthetic()
        if synthetic_polar
        else AerodynamicModel.from_repository(
            root,
            weight_calibration=config.model.weight_calibration,
            polar_calibration=config.model.polar_calibration,
            repeats=config.model.polar_repeats,
        )
    )
    trim_map = AerodynamicTrimMap(aerodynamics)
    design = design_lqi(wing, trim_map, config)
    controller = LiftLQIController(
        trim_map,
        design,
        config,
        motor_step_rad=wing.parameters.motor_step_rad,
    )
    return controller, FanStateEstimator(fan), wing, fan, aerodynamics
