"""Rig acquisition adapter for the original flat hardware-driver layout.

External drivers are imported only by :meth:`Rig.start`, after ``--repository``
has been resolved and added to ``sys.path`` by the runner.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import time

import numpy as np


@dataclass(frozen=True)
class Measurement:
    lift: float
    pitch: float
    pitch_rate: float
    timestamp: float


class LoadCellFilter:
    """Rolling outlier replacement, including the signed fourth channel."""

    def __init__(self, channel_count=8, history_length=10):
        self.history_length = history_length
        self.history = np.empty((0, channel_count))
        self.threshold = np.full(channel_count, 1.8)
        self.threshold[3] = 50.0

    def apply(self, samples):
        samples = np.asarray(samples, dtype=float).copy()
        reference = self.history if len(self.history) else samples
        median = np.median(reference, axis=0)
        lower = np.minimum(median * self.threshold, median / self.threshold)
        upper = np.maximum(median * self.threshold, median / self.threshold)
        typical_abs = max(
            np.median(np.abs(reference[:, 3])), np.finfo(float).eps
        )
        half_width = typical_abs * self.threshold[3] / 2.0
        lower[3], upper[3] = -half_width, half_width
        valid = (samples >= lower[None, :]) & (samples <= upper[None, :])
        for channel in range(samples.shape[1]):
            mask = valid[:, channel]
            replacement = (
                np.median(samples[mask, channel])
                if np.any(mask)
                else median[channel]
            )
            samples[~mask, channel] = replacement
        self.history = np.vstack((self.history, samples))[-self.history_length:]
        return samples


class Rig:
    """Load cells, encoder, fan array, and stepper used by the LQI runner."""

    def __init__(self, config):
        self.config = config
        self.encoder_serial = self.fan_serial = self.pool = None
        self.balance = self.fans = None
        self.current_fan_duty = 0
        self.raw_samples, self.filtered_samples = [], []
        self.labels = [str(index) for index in range(config.load_cell_count)]
        self.raw_filter = LoadCellFilter(config.load_cell_count)
        self._reset_measurement_state()

    def start(self):
        import joblib
        import serial

        self.encoder = import_module("ENCODER.encoder")
        self.motor = import_module("FUNCTIONS.functionBank")
        self.balance = import_module("LOAD_CELLS.calibration")
        self.fans = import_module("FAN_ARRAY.fan")
        self.utils = import_module("UTILS.utils")
        config = self.config
        weights = (
            Path(config.weight_folder.format(
                calibration=config.calibration_number
            ))
            / config.basis_type
        )
        polar = config.polar_folder.format(
            calibration=config.calibration_number
        )
        self.ridge = joblib.load(weights / "ridge_model.joblib")
        self.scaler = joblib.load(weights / "x_scaler.joblib")
        self.zero_pitch = float(np.asarray(
            np.load(config.zero_encoder_path, allow_pickle=True)
        ).item())
        ridge_dictionary = {
            "model": self.ridge,
            "scaler": self.scaler,
            "basis_type": config.basis_type,
        }
        _, _, _, self.lift_no_flow, _ = self.utils.loadPolarData(
            [0, 30, 40, 50],
            2,
            ridge_dictionary,
            removeOulier=True,
            folder_polar=polar,
        )
        self.encoder_serial = serial.Serial(
            config.encoder_port, 115200, timeout=1
        )
        self.fan_serial = serial.Serial(config.fan_port, 115200, timeout=1)
        self.cells = self.balance.setup_and_reset_balance(
            channel=config.channel, gain=config.gain
        )
        self.labels = self.balance.hx_labels
        self.pool = ThreadPoolExecutor(max_workers=len(self.cells))
        self.encoder.get_positionDegree(self.encoder_serial)
        self.encoder.get_positionDegree(self.encoder_serial)
        tolerance = config.motor_tolerance_steps * 360.0 / config.motor_resolution
        self.motor.setToleranceMotor_arduino(self.encoder_serial, tolerance)
        self._home()
        self.fans.set_allfans(
            self.fan_serial, config.initial_fan_duty, sleepTime=0.1
        )
        self.current_fan_duty = config.initial_fan_duty
        time.sleep(config.settling_time_s)

    def _home(self):
        self.motor.setDelayMotor_arduino(self.encoder_serial, 10000)
        self.motor.gotoPitchAngle_arduino(self.encoder_serial, self.zero_pitch)
        self.motor.setDelayMotor_arduino(
            self.encoder_serial, self.config.motor_delay_us
        )

    def _reset_measurement_state(self):
        self.previous_pitch = self.previous_pitch_time = None
        self.filtered_lift = None
        self.filtered_pitch_rate = 0.0

    def prepare_episode(self, fan_duty):
        self.fans.set_allfans_noSleep(self.fan_serial, fan_duty)
        self.current_fan_duty = fan_duty
        self._home()
        time.sleep(self.config.settling_time_s)
        self._reset_measurement_state()

    def set_fan(self, duty):
        if duty != self.current_fan_duty:
            self.fans.set_allfans_fast(self.fan_serial, duty)
            self.current_fan_duty = duty

    def move_pitch(self, direction, pulse_count):
        for _ in range(pulse_count):
            # Preserve the Arduino sign convention used by the original rig.
            self.motor.moveOneStepWait_arduino(self.encoder_serial, -direction)

    def read_pitch(self):
        angle = self.encoder.get_positionDegree(self.encoder_serial)
        relative_angle = self.motor.substract_zeroPitch(angle, self.zero_pitch)
        return float(np.deg2rad(relative_angle))

    def _read_cell(self, cell):
        return cell.get_raw_data(times=self.config.samples_per_read)

    def measure(self):
        samples = np.column_stack(list(self.pool.map(self._read_cell, self.cells)))
        self.raw_samples.append(samples.copy())
        pitch = self.read_pitch()
        timestamp = time.perf_counter()
        if self.previous_pitch_time is not None:
            interval = timestamp - self.previous_pitch_time
            if interval > 0.0:
                rate = (pitch - self.previous_pitch) / interval
                alpha = self.config.pitch_rate_filter_alpha
                self.filtered_pitch_rate += alpha * (
                    rate - self.filtered_pitch_rate
                )
        self.previous_pitch, self.previous_pitch_time = pitch, timestamp
        if self.config.filter_raw_outliers:
            samples = self.raw_filter.apply(samples)
        self.filtered_samples.append(samples.copy())
        forces = self.utils.rawToForce(
            samples.T,
            self.ridge,
            basis_type=self.config.basis_type,
            scaler=self.scaler,
        )
        lift_samples = forces[0] - self.lift_no_flow(np.rad2deg(pitch))
        lift = float(
            np.median(lift_samples)
            if self.config.median_lift
            else np.mean(lift_samples)
        )
        if self.filtered_lift is None:
            self.filtered_lift = lift
        else:
            alpha = self.config.lift_filter_alpha
            self.filtered_lift += alpha * (lift - self.filtered_lift)
        return Measurement(
            self.filtered_lift, pitch, self.filtered_pitch_rate, timestamp
        )

    def close(self):
        """Attempt every cleanup step, including after partial startup."""
        operations = []
        if self.fan_serial is not None:
            operations.extend((
                lambda: self.fans.stop_smoothfan(
                    self.fan_serial, self.current_fan_duty
                ),
                lambda: self.fans.stop_fan(self.fan_serial),
            ))
        if self.pool is not None:
            operations.append(lambda: self.pool.shutdown(wait=True))
        for port in (self.encoder_serial, self.fan_serial):
            if port is not None:
                operations.append(port.close)
        if self.balance is not None:
            operations.append(self.balance.GPIO.cleanup)
        for operation in operations:
            try:
                operation()
            except Exception as error:
                print(f"Rig cleanup failed: {error}")
