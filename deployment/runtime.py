"""Client inference workers, fixed-slot scheduling and trajectory handoff."""

import queue
import threading
from dataclasses import dataclass

import numpy as np

from .protocol import ARM_HZ, HAND_HZ, HORIZON, PHASES, SLOT_NS, array, target_times


def readonly(value, shape, dtype=np.float32):
    result = array(value, shape).astype(dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class Slot:
    index: int
    deadline_ns: int

    @property
    def group(self):
        return self.index // PHASES


class FixedSlots:
    """Discard missed opportunities and return only the current slot."""

    def __init__(self, origin_ns, *, max_lateness_ns):
        if not 0 <= max_lateness_ns < SLOT_NS:
            raise ValueError("Dispatch tolerance must be within one slot")
        self.origin_ns = origin_ns
        self.max_lateness_ns = max_lateness_ns
        self.last_index = -1
        self.skipped = 0

    def take(self, now_ns):
        index = (now_ns - self.origin_ns) // SLOT_NS
        if index <= self.last_index:
            return None
        self.skipped += index - self.last_index - 1
        self.last_index = index
        deadline = self.origin_ns + index * SLOT_NS
        if now_ns - deadline > self.max_lateness_ns:
            self.skipped += 1
            return None
        return Slot(index, deadline)

    @property
    def next_deadline_ns(self):
        return self.origin_ns + (self.last_index + 1) * SLOT_NS


@dataclass(frozen=True)
class HandPlan:
    group: int
    observation_ns: int
    ready_ns: int
    actions: np.ndarray
    times_ns: np.ndarray

    @classmethod
    def from_response(cls, response, hand_dim):
        observed = response["observation_ns"]
        times = readonly(response["hand_times_ns"], (HORIZON,), dtype=np.int64)
        ready = response["ready_ns"]
        if not 0 <= observed <= ready or not np.array_equal(times, target_times(observed, HAND_HZ)):
            raise ValueError("Sys1 hand action clock differs from the observation clock")
        return cls(
            response["group"], observed, ready, readonly(response["hand_actions"], (HORIZON, hand_dim)), times
        )

    def hand_target(self, now_ns):
        return self.actions[_future_index(self.times_ns, now_ns)]


@dataclass(frozen=True)
class ArmPlan:
    observation_ns: int
    actions: np.ndarray
    times_ns: np.ndarray

    @classmethod
    def from_response(cls, response, slot, hand):
        if response["slot"] != slot.index or response["group"] != hand.group or hand.group != slot.group - 1:
            raise ValueError("Sys0 response does not match its slot and Sys1 cache")
        observed = response["observation_ns"]
        times = readonly(response["arm_times_ns"], (HORIZON,), dtype=np.int64)
        if not max(slot.deadline_ns, hand.ready_ns) <= observed <= response["ready_ns"] or not np.array_equal(
            times, target_times(observed, ARM_HZ)
        ):
            raise ValueError("Sys0 arm action clock differs from the decision clock")
        actions = readonly(response["arm_actions"], (HORIZON, 7))
        if not np.allclose(np.linalg.norm(actions[:, 3:], axis=1), 1, atol=1e-3):
            raise ValueError("Arm targets require unit wxyz quaternions")
        array(response["predicted_wrench"], (HORIZON, 6))
        return cls(observed, actions, times)

    def arm_target(self, now_ns):
        return self.actions[_future_index(self.times_ns, now_ns)]


def _future_index(times, now_ns):
    index = np.searchsorted(times, now_ns)
    if index == len(times):
        raise TimeoutError("The action plan expired")
    return index


class CacheCoordinator:
    """Publish ready Sys1 caches after all decisions in their group resolve."""

    def __init__(self):
        self.active = None
        self.inflight = None
        self._ready = {}
        self._resolved = -1

    def complete_slow(self, plan):
        if plan.group in self._ready or (self.active and plan.group <= self.active.group):
            raise ValueError("Duplicate or out-of-order Sys1 completion")
        self._ready[plan.group] = plan
        self._publish()

    def before_slot(self, slot):
        if slot.index <= self._resolved:
            raise ValueError("Slots must be processed once, in order")
        self._resolved = slot.index - 1
        self._publish()

    def begin_fast(self, slot):
        if self.inflight is not None or self.active is None or self.active.group != slot.group - 1:
            return False
        self.inflight = (slot, self.active)
        return True

    def after_slot(self, slot):
        self._resolved = slot.index
        self._publish()

    def complete_fast(self, slot):
        if self.inflight is None or self.inflight[0] != slot:
            raise ValueError("Sys0 completion does not match the in-flight request")
        self.inflight = None
        self._publish()

    def _publish(self):
        eligible = [
            group
            for group in self._ready
            if (group + 1) * PHASES - 1 <= self._resolved
            and (self.inflight is None or self.inflight[0].group > group)
        ]
        if eligible:
            group = max(eligible)
            self.active = self._ready[group]
            self._ready = {key: value for key, value in self._ready.items() if key > group}


class PlanMailbox:
    """Share latest lane plans and stop both execution threads on a failure."""

    def __init__(self):
        self._lock = threading.Lock()
        self._plan = None
        self._hand = None
        self._origin = None
        self._error = None

    def offer(self, plan, now_ns):
        with self._lock:
            self._check()
            if self._plan is not None and plan.observation_ns <= self._plan.observation_ns:
                return False
            if now_ns > plan.times_ns[-1]:
                return False
            self._plan = plan
            return True

    def snapshot(self):
        with self._lock:
            self._check()
            return self._plan

    def start_hand(self, origin_ns):
        with self._lock:
            self._origin = origin_ns

    def offer_hand(self, plan, now_ns):
        with self._lock:
            self._check()
            if not plan.ready_ns <= now_ns <= plan.times_ns[-1]:
                return
            if self._hand is None or plan.observation_ns > self._hand.observation_ns:
                self._hand = plan

    def hand_at(self, now_ns):
        with self._lock:
            self._check()
            if self._origin is not None and now_ns >= self._origin:
                return self._hand
            return None

    def fail(self, error):
        with self._lock:
            self._error = self._error or error

    def _check(self):
        if self._error is not None:
            raise RuntimeError("An execution lane failed") from self._error


@dataclass(frozen=True)
class WorkerResult:
    response: dict | None
    error: BaseException | None = None


class InferenceWorker:
    """Create/use/close a blocking connection on its owning thread.

    There is deliberately no inference backlog: busy remains true until the
    scheduler consumes the completed result and resolves its cache references.
    """

    def __init__(self, factory, *, name):
        self._factory = factory
        self._requests = queue.Queue(maxsize=1)
        self._results = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._busy = False
        self._error = None
        self._close_error = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    @property
    def busy(self):
        with self._lock:
            return self._busy

    def start(self, timeout=15):
        self._thread.start()
        if not self._ready.wait(timeout):
            self._stop.set()
            raise TimeoutError("Inference connection did not initialize")
        self.check()

    def check(self):
        if self._error is not None:
            raise RuntimeError("Inference worker failed") from self._error

    def submit(self, request):
        self.check()
        with self._lock:
            if self._busy or self._stop.is_set():
                return False
            self._busy = True
            self._requests.put_nowait(request)
            return True

    def poll(self):
        self.check()
        try:
            result = self._results.get_nowait()
        except queue.Empty:
            return None
        with self._lock:
            self._busy = False
        return result

    def close(self):
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=15)
            if self._thread.is_alive():
                raise TimeoutError("Inference worker did not finish/close within 15 seconds")
        if self._close_error is not None:
            raise RuntimeError("Inference connection failed to close") from self._close_error

    def _run(self):
        resource = None
        try:
            resource = self._factory()
            self._ready.set()
            while not self._stop.is_set():
                try:
                    request = self._requests.get(timeout=0.05)
                except queue.Empty:
                    continue
                try:
                    result = WorkerResult(resource.infer(request))
                except Exception as error:
                    result = WorkerResult(None, error)
                self._results.put_nowait(result)
        except BaseException as error:
            self._error = error
        finally:
            self._ready.set()
            if resource is not None:
                try:
                    resource.close()
                except BaseException as error:
                    self._error = error
                    self._close_error = error
