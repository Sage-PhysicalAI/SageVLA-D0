"""Graph lifecycle helpers; cache semantics belong to the model adapter.

``reset`` runs before each warmup and capture. The adapter owns replay resets.
It must restore exactly the state required by the unchanged callable. Persistent
state updates that belong in the computation must remain inside ``compute``.
"""

from dataclasses import dataclass
from collections.abc import MutableMapping
from threading import Lock
import time


@dataclass(frozen=True)
class GraphRevision:
    model: str
    execution: str

    def __post_init__(self):
        if not self.model or not self.execution:
            raise ValueError("model and execution revisions are required")


class GraphPool(MutableMapping):
    """Bounded adapter-owned entries with explicit revision invalidation."""

    def __init__(self, revision, capacity):
        if not isinstance(revision, GraphRevision) or type(capacity) is not int or capacity < 1:
            raise ValueError("a GraphRevision and positive capacity are required")
        self._entries = {}
        self.revision = revision
        self.capacity = capacity
        self.fallbacks = {}

    def __setitem__(self, key, value):
        if key not in self and len(self) >= self.capacity:
            raise ValueError("graph capacity exceeded; use the explicit native fallback")
        self._entries[key] = value

    def __getitem__(self, key):
        return self._entries[key]

    def __delitem__(self, key):
        del self._entries[key]

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def clear(self):
        self._entries.clear()

    def fallback(self, reason):
        self.fallbacks[reason] = self.fallbacks.get(reason, 0) + 1

    def invalidate(self, revision):
        if not isinstance(revision, GraphRevision):
            raise TypeError("a GraphRevision is required")
        self.clear()
        self.revision = revision


class SerialGraphLease:
    """Reject concurrent/reentrant requests that share captured mutable state."""

    def __init__(self):
        self._lock = Lock()

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("shared CUDA graphs require serial non-reentrant inference")
        return self

    def __exit__(self, *exc):
        self._lock.release()


def capture_callable(compute, *, device=None, reset=None, warmups=3):
    """Capture an adapter-prepared callable, returning graph, outputs and costs.

    Inputs/state/scratch must be allocated by the adapter. No cache reuse,
    mathematical substitutions or output cloning are inferred here. Torch stays
    lazily imported so CPU-only tooling can inspect the runtime.
    """
    import torch

    if type(warmups) is not int or warmups < 1:
        raise ValueError("positive warmups are required")
    reset = reset or (lambda: None)
    with torch.cuda.device(device), torch.inference_mode(False), torch.no_grad():
        started = time.perf_counter()
        main = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            for _ in range(warmups):
                reset()
                compute()
        main.wait_stream(side)
        reset()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = compute()
        return graph, outputs, {"warmup_and_capture_seconds": time.perf_counter() - started,
                                "warmups": warmups}
