"""Capture causal camera frames and pair arm pose with the same wrench reading."""

import threading
import time
from collections import deque
from contextlib import closing
from dataclasses import dataclass

import numpy as np

from lerobot.datasets.sagevla_d0.interpolation import interpolate_stream

from .protocol import history_times
from .runtime import readonly


class HistoryUnavailableError(ValueError):
    """The causal observations cannot form the requested window."""


@dataclass(frozen=True)
class ArmSample:
    available_ns: int
    pose: np.ndarray
    wrench: np.ndarray


class StateHistory:
    def __init__(self):
        self._samples = deque(maxlen=600)
        self._lock = threading.Lock()

    def append(self, stamp, pose, wrench):
        pose = readonly(pose, (7,))
        if not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-3):
            raise ValueError("Expected a unit wxyz TCP quaternion")
        sample = ArmSample(stamp, pose, readonly(wrench, (6,)))
        with self._lock:
            if self._samples and stamp <= self._samples[-1].available_ns:
                raise ValueError("Arm samples must increase in time")
            self._samples.append(sample)

    def at(self, stamp):
        with self._lock:
            for sample in reversed(self._samples):
                if sample.available_ns <= stamp:
                    return sample
        raise HistoryUnavailableError("No causal arm state is available")

    def window(self, stamp):
        with self._lock:
            samples = [sample for sample in self._samples if sample.available_ns <= stamp]
        if not samples:
            raise HistoryUnavailableError("No causal arm samples")
        times = (np.asarray([sample.available_ns for sample in samples], np.int64) - stamp) / 1e9
        target_ns = history_times(stamp)
        queries = (target_ns - stamp) / 1e9
        limits = {"max_gap": 0.025, "cutoff": 0, "max_hold": 0.025}
        try:
            poses = interpolate_stream(
                times, np.stack([sample.pose for sample in samples]), queries, pose=True, **limits
            )
            wrench = interpolate_stream(
                times, np.stack([sample.wrench for sample in samples]), queries, **limits
            )
        except ValueError as exc:
            raise HistoryUnavailableError(str(exc)) from exc
        return poses.astype(np.float32), wrench.astype(np.float32), target_ns


class Sampler:
    def __init__(self, name):
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self, timeout=15):
        self._thread.start()
        if not self._ready.wait(timeout):
            self._stop.set()
            raise TimeoutError(f"{self._thread.name} did not produce an observation")
        self.check()

    def check(self):
        if self._error is not None:
            raise RuntimeError(f"{self._thread.name} failed") from self._error

    def close(self):
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                raise TimeoutError(f"{self._thread.name} did not stop")
        self.check()

    def _run(self):
        try:
            self.sample()
        except BaseException as error:
            self._error = error
        finally:
            self._ready.set()


class PairedStateSampler(Sampler):
    def __init__(self, arm, history, *, sample_hz=300):
        super().__init__("sagevla-d0-arm-state")
        self.arm = arm
        self.history = history
        self.period_ns = round(1e9 / sample_hz)

    def sample(self):
        deadline = time.monotonic_ns()
        while not self._stop.wait(max(0, deadline - time.monotonic_ns()) / 1e9):
            _, pose, wrench = self.arm.read_joint_tcp_pose_and_wrench()
            now = time.monotonic_ns()
            self.history.append(now, pose, wrench)
            self._ready.set()
            deadline += self.period_ns
            if deadline < now:
                deadline = now + self.period_ns


@dataclass(frozen=True)
class ImageSnapshot:
    available_ns: int
    images: dict[str, np.ndarray]


class CameraSampler(Sampler):
    def __init__(self, factory):
        super().__init__("sagevla-d0-cameras")
        self.factory = factory
        self._frames = deque(maxlen=8)
        self._lock = threading.Lock()

    def at(self, cutoff_ns):
        self.check()
        with self._lock:
            for frame in reversed(self._frames):
                if frame.available_ns <= cutoff_ns:
                    return frame
        raise HistoryUnavailableError("No causal camera snapshot is available")

    def sample(self):
        with closing(self.factory()) as cameras:
            while not self._stop.is_set():
                images = cameras.read()
                frame = ImageSnapshot(time.monotonic_ns(), images)
                with self._lock:
                    self._frames.append(frame)
                self._ready.set()
