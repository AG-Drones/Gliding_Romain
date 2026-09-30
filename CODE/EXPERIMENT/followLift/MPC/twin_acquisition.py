"""Timestamped encoder acquisition sharing the motor's serial lock."""

import threading
import time

import numpy as np


class EncoderRecorder:
    """Record individual encoder reads; the supplied reader must time out."""

    def __init__(self, read_angle_rad, serial_lock, period=0.005):
        if not np.isfinite(period) or period <= 0:
            raise ValueError("Encoder period must be positive and finite")
        self.read_angle_rad = read_angle_rad
        self.serial_lock = serial_lock
        self.period = float(period)
        self._data_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._error = None
        self._samples = []

    def start(self, t0):
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("Encoder recorder is already running")
        if not np.isfinite(t0):
            raise ValueError("t0 must be a finite perf_counter timestamp")
        self._t0 = float(t0)
        with self._data_lock:
            self._samples = []
            self._error = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        next_read = time.perf_counter()
        try:
            while not self._stop.is_set():
                if not self.serial_lock.acquire(timeout=self.period):
                    continue
                try:
                    if self._stop.is_set():
                        break
                    before = time.perf_counter()
                    angle = float(self.read_angle_rad())
                    after = time.perf_counter()
                finally:
                    self.serial_lock.release()
                if not np.isfinite(angle):
                    raise ValueError("Encoder returned a nonfinite angle")
                with self._data_lock:
                    self._samples.append(
                        (0.5 * (before + after) - self._t0, angle, after - before)
                    )
                next_read = max(next_read + self.period, after)
                self._stop.wait(max(0.0, next_read - time.perf_counter()))
        except Exception as exc:
            with self._data_lock:
                self._error = exc
            self._stop.set()

    def check(self):
        with self._data_lock:
            error = self._error
        if error is not None:
            raise RuntimeError("Encoder acquisition failed") from error

    def stop(self, timeout=2.0):
        """Stop and join; a blocked reader is an explicit shutdown failure."""
        if not np.isfinite(timeout) or timeout < 0:
            raise ValueError("Join timeout must be finite and nonnegative")
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=float(timeout))
            if self._thread.is_alive():
                raise RuntimeError("Encoder reader did not stop within timeout")
        self.check()

    def snapshot(self, check=True):
        """Return copies of times [s], angles [rad], and query durations [s]."""
        if check:
            self.check()
        with self._data_lock:
            samples = np.asarray(self._samples, dtype=float).reshape(-1, 3)
        return {
            "encoder_t": samples[:, 0].copy(),
            "encoder_theta": samples[:, 1].copy(),
            "query_duration": samples[:, 2].copy(),
        }

    def latest(self):
        self.check()
        with self._data_lock:
            if not self._samples:
                raise RuntimeError("No encoder sample is available yet")
            return self._samples[-1][:2]

    def mean_angle(self, t_start, t_end):
        """Average over a fully bracketed interval relative to t0; else NaN."""
        if not np.isfinite(t_start + t_end) or t_end < t_start:
            raise ValueError("Invalid averaging interval")
        data = self.snapshot()
        times, angles = data["encoder_t"], data["encoder_theta"]
        if times.size < 2 or t_start < times[0] or t_end > times[-1]:
            return float("nan")
        if t_start == t_end:
            return float(np.interp(t_start, times, angles))
        inner = times[(times > t_start) & (times < t_end)]
        knots = np.concatenate(([t_start], inner, [t_end]))
        values = np.interp(knots, times, angles)
        integral = np.sum(np.diff(knots) * (values[:-1] + values[1:]) * 0.5)
        return float(integral / (t_end - t_start))


def effective_duty_at(times, command_t, command_duty, tau=1.6, dead_time=0.0):
    """Exact ZOH first-order lag; initial command is steady at command_t[0]."""
    query = np.asarray(times, dtype=float)
    events = np.asarray(command_t, dtype=float)
    commands = np.asarray(command_duty, dtype=float)
    if events.ndim != 1 or events.size == 0 or commands.shape != events.shape:
        raise ValueError("Command times and duties must be matching nonempty vectors")
    if not all(np.all(np.isfinite(v)) for v in (query, events, commands, tau, dead_time)):
        raise ValueError("Fan inputs must be finite")
    if tau <= 0 or dead_time < 0 or np.any(np.diff(events) < 0) or np.any(query < events[0]):
        raise ValueError("Invalid fan time constant, delay, or event/query times")
    # Superpose exact responses to duty steps; delay does not affect initial state.
    elapsed = np.maximum(query[..., None] - (events[1:] + dead_time), 0.0)
    return commands[0] + np.sum(-np.expm1(-elapsed / tau) * np.diff(commands), axis=-1)
