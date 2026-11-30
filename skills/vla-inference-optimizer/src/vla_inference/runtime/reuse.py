"""Explicit scopes for stage-c invariants. No inferred tensor-content cache keys."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ConditioningKey:
    weights_revision: str
    schedule: tuple
    dtype: str
    device: str
    variant: str


class ConditioningTable:
    """Precompute time/style outputs only when every dependency is in the key.

    Rowwise RTC/state/prompt conditioning must stay dynamic or have a distinct
    complete key. Build outside capture; reading a table never runs a model.
    """

    def __init__(self, key, compute):
        if not isinstance(key, ConditioningKey) or not key.schedule or not key.weights_revision:
            raise ValueError("a complete conditioning key and nonempty schedule are required")
        self.key = key
        with torch.inference_mode():
            self._values = tuple(compute(t).detach().clone() for t in key.schedule)

    def get(self, step, *, key):
        if key != self.key:
            raise ValueError("conditioning changed; rebuild the table and recapture dependent graphs")
        if type(step) is not int or not 0 <= step < len(self._values):
            raise ValueError("invalid conditioning step")
        return self._values[step]


class RequestKVCache:
    """Reuse frozen prefix/cross-attention K/V within ONE explicit request scope.

    Cache identity includes layer, model revision, positions and mask semantics
    supplied by the adapter. Suffix K/V and changing state are never stored here.
    Call begin for every new observation, even if tensor addresses are reused.
    Returned buffers are read-only by contract; keep cache lifetime outside capture.
    """

    def __init__(self):
        self._request = None
        self._values = {}

    def begin(self, request_id):
        if request_id is None:
            raise ValueError("request_id is required")
        self._request = request_id
        self._values.clear()

    def get_or_compute(self, key, compute, *, request_id):
        if self._request is None or request_id != self._request:
            raise ValueError("begin the matching request before accessing prefix KV")
        if key not in self._values:
            with torch.inference_mode():
                k, v = compute()
                self._values[key] = (k.detach().clone(), v.detach().clone())
        return self._values[key]

    def clear(self):
        self._values.clear()
        self._request = None
