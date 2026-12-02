"""Own robot command I/O and apply only the currently valid plan."""

import threading
import time
from collections import deque

from .hardware.geometry import clamp_ee_delta
from .observations import HistoryUnavailableError
from .protocol import ARM_HZ, HAND_HZ, HORIZON

MAX_STATE_AGE_NS = 25_000_000
MAX_HAND_AGE_NS = 25_000_000
MAX_PLAN_AGE_NS = 416_000_000


class ExecutionWorker:
    def __init__(self, mailbox, *, hz, name, command_stride=1, max_age_ns=MAX_PLAN_AGE_NS):
        self.mailbox, self.hz = mailbox, hz
        self.command_stride = command_stride
        self.max_age_ns = max_age_ns
        self._origin_ns = None
        self._stop = threading.Event()
        self._enabled = threading.Event()
        self._ready = threading.Event()
        self._error = None
        self._close_error = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self, timeout=15):
        self._thread.start()
        if not self._ready.wait(timeout):
            self._stop.set()
            raise TimeoutError(f"{self._thread.name} did not initialize")
        self.check()

    def enable(self, origin_ns):
        if self._origin_ns is not None:
            raise RuntimeError("Execution clock is already enabled")
        self._origin_ns = int(origin_ns)
        self._enabled.set()

    def check(self):
        if self._error is not None:
            raise RuntimeError(f"{self._thread.name} failed") from self._error

    def close(self):
        self._stop.set()
        self._enabled.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                raise TimeoutError(f"{self._thread.name} did not stop")
        if self._close_error is not None:
            raise RuntimeError("Execution device failed to close") from self._close_error

    def _run(self):
        try:
            self.open()
            self._ready.set()
            self._enabled.wait()
            tick = 0
            last_command = -1
            while not self._stop.is_set():
                deadline = self._origin_ns + round(tick * 1e9 / self.hz)
                if self._stop.wait(max(0, deadline - time.monotonic_ns()) / 1e9):
                    break
                self.sample()
                now = time.monotonic_ns()
                # Overrunning the device clock never queues catch-up commands.
                elapsed_ticks = (now - self._origin_ns) * self.hz // 1_000_000_000
                tick = max(tick, elapsed_ticks)
                command_tick = tick // self.command_stride
                tick += 1
                if command_tick <= last_command:
                    continue
                last_command = command_tick
                plan = self.plan_at(now)
                if plan is not None:
                    if now - plan.observation_ns > self.max_age_ns:
                        raise TimeoutError(f"The current plan expired on {self._thread.name}")
                    self.command(plan, now)
        except BaseException as error:
            self._error = error
            self.mailbox.fail(error)
        finally:
            self._ready.set()
            try:
                self.shutdown()
            except BaseException as error:
                self._error = self._close_error = error
                self.mailbox.fail(error)

    def plan_at(self, now_ns):
        return self.mailbox.snapshot()

    def sample(self):
        pass

    def shutdown(self):
        pass


class ArmExecutor(ExecutionWorker):
    def __init__(self, arm, history, mailbox):
        super().__init__(mailbox, hz=ARM_HZ, name="sagevla-d0-arm")
        self.arm, self.history = arm, history
        self.last_target = None

    def open(self):
        _, self.last_target, _ = self.arm.read_joint_tcp_pose_and_wrench()
        self.arm.prepare_cartesian_motion()

    def command(self, plan, now_ns):
        state = self.history.at(now_ns)
        if now_ns - state.available_ns > MAX_STATE_AGE_NS:
            raise TimeoutError("Robot state is too old for execution")
        target = clamp_ee_delta(self.last_target, plan.arm_target(now_ns))
        self.arm.send_cartesian_motion_target(target, max_linear_velocity=0.05, max_angular_velocity=0.25)
        self.last_target = target


class MeasuredHand(ExecutionWorker):
    """Read and command the hand from its SDK-owning thread."""

    def __init__(self, factory, mailbox):
        super().__init__(
            mailbox,
            hz=2 * HAND_HZ,
            name="sagevla-d0-hand",
            command_stride=2,
            max_age_ns=round(HORIZON * 1e9 / HAND_HZ),
        )
        self.factory = factory
        self.hand = None
        self._readings = deque(maxlen=16)
        self._lock = threading.Lock()

    def open(self):
        self.hand = self.factory()
        self.sample()

    def sample(self):
        measurement = self.hand.read_qpos()
        with self._lock:
            self._readings.append((time.monotonic_ns(), measurement.copy()))

    def plan_at(self, now_ns):
        return self.mailbox.hand_at(now_ns)

    def command(self, plan, now_ns):
        self.hand.command(plan.hand_target(now_ns))

    def shutdown(self):
        if self.hand is not None:
            self.hand.close()

    def at(self, cutoff_ns):
        self.check()
        with self._lock:
            for stamp, measurement in reversed(self._readings):
                if stamp <= cutoff_ns:
                    if cutoff_ns - stamp <= MAX_HAND_AGE_NS:
                        return measurement
                    break
        raise HistoryUnavailableError("No fresh causal hand measurement")
