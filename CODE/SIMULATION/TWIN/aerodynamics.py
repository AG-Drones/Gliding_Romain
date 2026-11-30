"""Experimental lift fitting and JAX-compatible polar interpolation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
import os
import sys

import numpy as np

if TYPE_CHECKING:
    import jax.numpy as jnp


GRAM_FORCE_TO_NEWTON = 9.80665e-3


def _lift_basis(pitch, duty):
    pitch, duty = np.broadcast_arrays(
        np.asarray(pitch, dtype=float), np.asarray(duty, dtype=float)
    )
    return np.stack((np.ones_like(pitch), pitch, duty, duty * pitch), axis=-1)


def fit_lift_coeffs(duty_cycles, pitch, lift_mat, alpha=0.01):
    """Fit ridge coefficients to a table with duty rows and pitch columns."""
    duty_grid, pitch_grid = np.meshgrid(duty_cycles, pitch, indexing="ij")
    basis = _lift_basis(pitch_grid.ravel(), duty_grid.ravel())
    target = np.asarray(lift_mat).ravel()
    penalty = alpha * np.eye(basis.shape[1])
    penalty[0, 0] = 0.0  # Leave the intercept unpenalized.
    coeffs = np.linalg.solve(basis.T @ basis + penalty, basis.T @ target)
    return coeffs


def lift(pitch, duty, coeffs):
    """Evaluate lift at scalar or broadcast-compatible pitch and duty values."""
    return _lift_basis(pitch, duty) @ coeffs


@dataclass(frozen=True)
class AerodynamicModel:
    duty_grid: jnp.ndarray
    alpha_grid_rad: jnp.ndarray
    lift_table_n: jnp.ndarray
    drag_table_n: jnp.ndarray

    def forces(self, fan_duty_percent, alpha_rad):
        import jax.numpy as jnp

        lift = self._interpolate(fan_duty_percent, alpha_rad, self.lift_table_n)
        drag = self._interpolate(fan_duty_percent, alpha_rad, self.drag_table_n)
        # Negative drag is non-physical and can appear from calibration noise.
        return lift, jnp.maximum(drag, 0.0)

    def equivalent_fan_duty(self, fan_duty_percent, fan_speed_m_s,
                            relative_speed_m_s, fan_parameters=None):
        """Polar lookup duty for disturbed airflow; does not command the fan.

        Uses the same linear speed/duty calibration as FanArrayDynamics.
        Clip to measured polar coverage instead of extrapolating force data.
        """
        import jax.numpy as jnp

        p = fan_parameters
        if not p:
            from .config import FanParameters

            p = FanParameters()
        duty_per_speed = ((p.maximum_duty_percent-p.minimum_duty_percent)
                          /(p.maximum_speed_m_s-p.minimum_speed_m_s))
        effective_duty = fan_duty_percent + duty_per_speed*(relative_speed_m_s-fan_speed_m_s)
        return jnp.clip(effective_duty,self.duty_grid[0],self.duty_grid[-1])

    def forces_in_wind(self, fan_duty_percent, alpha_rad, fan_speed_m_s,
                       relative_speed_m_s, fan_parameters=None):
        """Look up gust-disturbed lift/drag using an equivalent fan duty.

        Wing angle is still effective AoA. The disturbance changes only the
        polar lookup; nominal fan command and fan dynamics are not modified.
        """
        effective_duty = self.equivalent_fan_duty(
            fan_duty_percent,fan_speed_m_s,relative_speed_m_s,fan_parameters)
        return self.forces(effective_duty,alpha_rad)

    def _interpolate(self, duty, alpha, values):
        """Bilinear interpolation retained from the original MPC script."""
        import jax.numpy as jnp

        duty_grid = self.duty_grid
        alpha_grid = self.alpha_grid_rad
        duty_clipped = jnp.clip(duty, duty_grid[0], duty_grid[-1])
        alpha_clipped = jnp.clip(alpha, alpha_grid[0], alpha_grid[-1])

        i = jnp.clip(
            jnp.searchsorted(duty_grid, duty_clipped, side="right") - 1,
            0,
            duty_grid.shape[0] - 2,
        )
        j = jnp.clip(
            jnp.searchsorted(alpha_grid, alpha_clipped, side="right") - 1,
            0,
            alpha_grid.shape[0] - 2,
        )

        duty_1, duty_2 = duty_grid[i], duty_grid[i + 1]
        alpha_1, alpha_2 = alpha_grid[j], alpha_grid[j + 1]
        q11 = values[i, j]
        q12 = values[i, j + 1]
        q21 = values[i + 1, j]
        q22 = values[i + 1, j + 1]
        denominator = (duty_2 - duty_1) * (alpha_2 - alpha_1)

        return (
            q11 * (duty_2 - duty_clipped) * (alpha_2 - alpha_clipped)
            + q21 * (duty_clipped - duty_1) * (alpha_2 - alpha_clipped)
            + q12 * (duty_2 - duty_clipped) * (alpha_clipped - alpha_1)
            + q22 * (duty_clipped - duty_1) * (alpha_clipped - alpha_1)
        ) / denominator

    @classmethod
    def from_repository(
        cls,
        repository_root,
        weight_calibration=37,
        polar_calibration=37,
        repeats=2,
    ):
        """Load the same calibrated experimental polar as the original script."""
        import jax.numpy as jnp
        import joblib

        repository_root = Path(repository_root).resolve()
        # The original testbench has ``UTILS`` at repository level; some MPC
        # snapshots keep a private copy under ``MPC``. Prefer the shared root.
        utility_parent = (
            repository_root
            if (repository_root / "UTILS").is_dir()
            else repository_root / "MPC"
        )
        if str(utility_parent) not in sys.path:
            sys.path.insert(0, str(utility_parent))

        from UTILS.utils import loadPolarData

        weight_candidates = (
            repository_root / "../calibration_data" / "weight_output"
            / f"CALIBRATION_{weight_calibration}",
            repository_root / "Post processing" / "weight_output"
            / f"CALIBRATION_{weight_calibration}",
        )
        polar_candidates = (
            repository_root / "../calibration_data" / f"polar_{polar_calibration}",
            repository_root / "DIOGENIS" / f"polar_{polar_calibration}",
        )
        weight_directory = next(
            (candidate for candidate in weight_candidates if candidate.is_dir()),
            None,
        )
        polar_directory = next(
            (candidate for candidate in polar_candidates if candidate.is_dir()),
            None,
        )
        if weight_directory is None:
            checked = ", ".join(str(path) for path in weight_candidates)
            raise FileNotFoundError(f"Calibration weights not found; checked: {checked}")
        if polar_directory is None:
            checked = ", ".join(str(path) for path in polar_candidates)
            raise FileNotFoundError(f"Polar calibration not found; checked: {checked}")

        ridge_model = joblib.load(weight_directory / "ridge_model.joblib")
        scaler = joblib.load(weight_directory / "x_scaler.joblib")
        ridge_dictionary = {
            "model": ridge_model,
            "scaler": scaler,
            "basis_type": "lc",
        }
        duty_with_zero = [0, 30, 35, 40, 45, 50]
        duty_grid = np.asarray(duty_with_zero[1:], dtype=np.float64)

        pitch_list, _, force_list, lift_zero, drag_zero = loadPolarData(
            duty_with_zero,
            repeats,
            ridge_dictionary,
            removeOulier=True,
            folder_polar=str(polar_directory) + os.sep,
        )
        alpha_deg = np.asarray(pitch_list[0], dtype=np.float64)
        lift_table = np.asarray(
            [
                force[0, :] - lift_zero(pitch)
                for force, pitch in zip(force_list, pitch_list)
            ],
            dtype=np.float64,
        )
        drag_table = np.asarray(
            [
                force[1, :] - drag_zero(pitch)
                for force, pitch in zip(force_list, pitch_list)
            ],
            dtype=np.float64,
        )

        return cls(
            duty_grid=jnp.asarray(duty_grid, dtype=jnp.float32),
            alpha_grid_rad=jnp.asarray(np.deg2rad(alpha_deg), dtype=jnp.float32),
            lift_table_n=jnp.asarray(
                GRAM_FORCE_TO_NEWTON * lift_table, dtype=jnp.float32
            ),
            drag_table_n=jnp.asarray(
                GRAM_FORCE_TO_NEWTON * drag_table, dtype=jnp.float32
            ),
        )
