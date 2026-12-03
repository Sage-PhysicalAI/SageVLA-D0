"""Detached bounded per-rank source metrics; caller publishes only at CURRENT."""

import math
from collections import deque

from source_service import NAMES, REPLICAS

PHASES = (
    "dispatch_to_accept_seconds",
    "accept_to_parse_seconds",
    "server_serialize_seconds",
    "server_send_seconds",
    "client_load_seconds",
)


class SourceMetrics:
    def __init__(self):
        self.rows = {}

    def observe(self, audits):
        for a in audits:
            if a.get("adapter") != "trajectory_adapter":
                continue
            name = a["source"]["source"]
            timing = a["source_service_timing"]
            replica = timing["replica"]
            if name not in NAMES or type(replica) is not int or not 0 <= replica < REPLICAS[name]:
                raise ValueError("source metric identity")
            values = [float(timing[k]) for k in ("read_process_seconds", "request_seconds")]
            if not all(math.isfinite(x) and x >= 0 for x in values) or values[1] < values[0]:
                raise ValueError("source metric duration")
            key = name + ":r" + str(replica)
            row = self.rows.setdefault(
                key,
                {
                    "count": 0,
                    "read_seconds": 0.0,
                    "request_seconds": 0.0,
                    "recent": deque(maxlen=32),
                    "phase_seconds": dict.fromkeys(PHASES, 0.0),
                    "recent_phases": deque(maxlen=8),
                    "last_cache": None,
                    "cache_call": -1,
                },
            )
            row["count"] += 1
            row["read_seconds"] += values[0]
            row["request_seconds"] += values[1]
            row["recent"].append(values)
            phases = {k: float(timing[k]) for k in PHASES}
            if not all(math.isfinite(v) and v >= 0 for v in phases.values()):
                raise ValueError("source phase duration")
            for k, v in phases.items():
                row["phase_seconds"][k] += v
            row["recent_phases"].append([phases[k] for k in PHASES])
            # Per replica cumulative cache counters: last value, never summed across ranks.
            cache = a.get("source_cache")
            if cache is not None:
                if not all(type(v) is int and v >= 0 for v in cache.values()):
                    raise ValueError("cache counter")
                call = timing["calls"]
                if type(call) is not int or call < 1:
                    raise ValueError("cache call identity")
                if call > row["cache_call"]:
                    row["last_cache"] = dict(cache)
                    row["cache_call"] = call

    def snapshot(self):
        # No fsync/file writes, no sample/tensor/RNG, <=36 rows and 32 pairs each.
        return {
            k: dict(
                v,
                recent=[list(pair) for pair in v["recent"]],
                phase_seconds=dict(v["phase_seconds"]),
                phase_order=list(PHASES),
                recent_phases=[list(p) for p in v["recent_phases"]],
                last_cache=None if v["last_cache"] is None else dict(v["last_cache"]),
            )
            for k, v in self.rows.items()
        }
