"""Global 64x4 routing candidate; injected original trajectory RNG, no data I/O.

M1 is uniform over the concatenation of catalog rows (no equal-manifest weight
or rank%40 sharding). Production integration/64 CUDA admission are separate.
"""
from lerobot.datasets.pretraining_layout import identifier

from bisect import bisect_right
from collections import deque
import copy, random


def tuples(v):
    return tuple(tuples(x) for x in v) if isinstance(v, (list, tuple)) else v


class ProductionSampler:
    VERSION = identifier("mixed-64x4")

    def __init__(
        self,
        catalog,
        trajectory,
        *,
        route_seed,
        m1_seed,
        trajectory_end,
        global_step=39105,
        route_origin=39105,
    ):
        self.route_origin = route_origin
        self.catalog = tuple((x["key"], x["rows"]) for x in catalog)
        if not self.catalog or len({k for k, n in self.catalog}) != len(self.catalog):
            raise ValueError("catalog")
        if any(type(n) is not int or n <= 0 for _, n in self.catalog):
            raise ValueError("row count")
        self.cdf = []
        n = 0
        for _, length in self.catalog:
            n += length
            self.cdf.append(n)
        self.trajectory = trajectory
        self.end = trajectory_end
        self.pending = deque()
        self.route = random.Random(route_seed)
        self.m1 = random.Random(m1_seed)
        self.step = global_step
        self.m1_count = 0
        self.consumed = self._state()

    def _state(self):
        return copy.deepcopy(
            dict(
                version=self.VERSION,
                catalog=self.catalog,
                world_size=64,
                microbatch=4,
                accum=1,
                gbs=256,
                vqa_fraction=[15, 100],
                total_steps=600000,
                step=self.step,
                m1_count=self.m1_count,
                route_origin=self.route_origin,
                route_rng=self.route.getstate(),
                m1_rng=self.m1.getstate(),
                trajectory=self.trajectory.snapshot(),
                trajectory_end=self.end,
            )
        )

    def issue(self):
        if len(self.pending) >= 9:
            raise ValueError("nine-batch prefetch bound")
        if self.step >= self.route_origin + 600000:
            raise ValueError("total optimizer updates exhausted")
        # Safe worst-case reservation before advancing either RNG; no partial issue.
        if self.trajectory.snapshot()["origin"] + 256 > self.end:
            raise ValueError("trajectory range not admitted")
        rows = []
        for position in range(256):
            if self.route.randrange(100) < 15:
                i = self.m1.randrange(self.cdf[-1])
                j = bisect_right(self.cdf, i)
                rows.append(
                    dict(
                        kind="m1",
                        manifest=self.catalog[j][0],
                        row=i - (self.cdf[j - 1] if j else 0),
                        ordinal=self.m1_count,
                    )
                )
                self.m1_count += 1
            else:
                rows.append(dict(kind="trajectory", draw=self.trajectory.next()))
        self.step += 1
        state = self._state()
        self.pending.append((self.step, state))
        # Each rank gets four original global positions, not duplicated deltas.
        return self.step, tuple(
            tuple(rows[i] for i in range(rank, 256, 64)) for rank in range(64)
        )

    def commit(self, step):
        if not self.pending or self.pending[0][0] != step:
            raise ValueError("non-atomic or out-of-order commit")
        self.consumed = self.pending.popleft()[1]

    def checkpoint(self):
        return copy.deepcopy(self.consumed)

    def issued_endpoint(self):
        return self._state()

    @classmethod
    def restore(cls, state, trajectory):
        s = copy.deepcopy(state)
        if (
            s.get("version"),
            s.get("world_size"),
            s.get("microbatch"),
            s.get("accum"),
            s.get("gbs"),
            s.get("vqa_fraction"),
            s.get("total_steps"),
        ) != (cls.VERSION, 64, 4, 1, 256, [15, 100], 600000):
            raise ValueError("foreign sampler checkpoint")
        if type(s["route_origin"]) is not int or s["route_origin"] != 39105:
            raise ValueError("authentic route origin")
        if (
            type(s["step"]) is not int
            or not s["route_origin"] <= s["step"] <= s["route_origin"] + 600000
        ):
            raise ValueError("step")
        trajectory.restore(s["trajectory"])
        obj = cls(
            [dict(key=k, rows=n) for k, n in s["catalog"]],
            trajectory,
            route_seed=0,
            m1_seed=0,
            trajectory_end=s["trajectory_end"],
            global_step=s["step"],
            route_origin=s["route_origin"],
        )
        obj.route.setstate(tuples(s["route_rng"]))
        obj.m1.setstate(tuples(s["m1_rng"]))
        obj.m1_count = s["m1_count"]
        obj.consumed = obj._state()
        return obj
